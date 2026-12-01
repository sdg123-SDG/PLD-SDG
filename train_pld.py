#!/usr/bin/env python3
"""PLD 第一阶段训练入口（单任务残差专家）。

流程（PLD Algorithm 1 + 技术流程 Step 1–9）：
  1. 冻结 π_b，建 Critic / target Critic / 残差 Actor
  2. π_b 收集 offline_success_episodes 条成功轨迹 → 离线 buffer（附 MC 回报）
  3. Cal-QL 预训练 Critic（calql_steps 步）
  4. 残差 Actor 随机初始化；前 warmup_episodes 个回合只用 π_b 采集 → 在线 buffer
  5–9. 在线循环：probing 前缀 + 残差交互；每个环境步做 updates_per_env_step 次 learner 迭代
       （每次：Critic×2（各取一个 128 离线 + 128 在线的 batch）→ Actor + 温度 ×1，Critic 每次更新后 Polyak）

各阶段产物落盘，可从中间阶段续跑：offline_buffer.npz、critic_calql.pt、ckpt_XXXXXXX.pt、metrics.jsonl。
用法见 README.md。--fake 用假环境和假 π_b 做 CPU smoke。
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pld.agent import PLDAgent  # noqa: E402
from pld.buffer import ReplayBuffer, mixed_batch  # noqa: E402
from pld.config import PLDConfig  # noqa: E402
from pld.rollout import run_episode  # noqa: E402
from pld import runcheck  # noqa: E402

NUM_VIEWS, STATE_DIM = 2, 8


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", type=Path)
    selected, _ = config_parser.parse_known_args(argv)
    defaults = {}
    fields = {f.name for f in dataclasses.fields(PLDConfig) if f.name != "extra"}
    if selected.config:
        with selected.config.open(encoding="utf-8") as stream:
            defaults = json.load(stream)
        if not isinstance(defaults, dict) or defaults.keys() - fields - {"extra"} or defaults.get("extra"):
            p.error("--config must contain PLDConfig fields")
    p.add_argument("--config", type=Path)
    p.add_argument("--offline-buffer", type=Path, help="Read an existing offline buffer for Cal-QL only")
    for f in dataclasses.fields(PLDConfig):
        if f.name == "extra":
            continue
        t = f.type if isinstance(f.type, type) else str(f.type)
        default = defaults.get(f.name, f.default)
        if t in (bool, "bool"):
            p.add_argument(f"--{f.name.replace('_', '-')}", type=lambda s: s.lower() in ("1", "true", "yes"), default=default)
        elif "int" in str(t) and "float" not in str(t):
            p.add_argument(f"--{f.name.replace('_', '-')}", type=lambda s: None if s == "None" else int(s), default=default)
        elif "float" in str(t):
            p.add_argument(f"--{f.name.replace('_', '-')}", type=lambda s: None if s == "None" else float(s), default=default)
        else:
            p.add_argument(f"--{f.name.replace('_', '-')}", type=lambda s: None if s == "None" else s, default=default)
    p.add_argument("--fake", action="store_true", help="假环境 + 假 π_b（CPU smoke）")
    p.add_argument("--libero-config", default="/root/host/sdg/SDG-VLA/config/libero")
    p.add_argument("--render-gpu", type=int, default=-1)
    p.add_argument("--base-device", default=None, help="π_b 的设备，默认同 --device")
    p.add_argument("--stop-after", choices=["offline", "calql", "warmup", "none"], default="none",
                   help="跑到某阶段结束就退出（smoke 用）")
    p.add_argument("--torch-threads", type=int, default=0)
    a = p.parse_args(argv)
    if a.offline_buffer and (a.stop_after != "calql" or a.fake or not a.offline_buffer.is_file()):
        p.error("--offline-buffer requires an existing file and --stop-after calql without --fake")
    cfg = PLDConfig(**{f.name: getattr(a, f.name) for f in dataclasses.fields(PLDConfig) if f.name != "extra"})
    return cfg, a


class Logger:
    def __init__(self, out: Path):
        self.f = (out / "metrics.jsonl").open("a", encoding="utf-8", buffering=1)

    def log(self, **kw):
        kw["time"] = time.time()
        self.f.write(json.dumps(kw, ensure_ascii=False) + "\n")
        print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in kw.items() if k != "time"},
                         ensure_ascii=False), flush=True)


def build_env_and_base(cfg, a):
    if a.fake:
        from pld.envs import FakeBase, FakeEnv
        env = FakeEnv(cfg.camera_size, cfg.max_episode_steps, cfg.seed)
        return env, FakeBase(seed=cfg.seed)
    from pld.envs import LiberoTaskEnv, Pi0Base
    env = LiberoTaskEnv(cfg.suite, cfg.task_id, cfg.camera_size, cfg.max_episode_steps, cfg.num_steps_wait,
                        a.libero_config, a.render_gpu)
    base = Pi0Base(cfg.base_checkpoint, a.base_device or cfg.device, env.language, cfg.base_n_action_steps,
                   lora_base=cfg.base_lora_base)
    return env, base


def main():
    cfg, a = parse_args()
    if a.torch_threads:
        torch.set_num_threads(a.torch_threads)
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg.to_dict() | {"fake": a.fake}, indent=2, ensure_ascii=False))
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    log = Logger(out)
    dev = torch.device(cfg.device)

    if a.offline_buffer is None:
        env, base = build_env_and_base(cfg, a)
        log.log(event="task", suite=cfg.suite, task_id=cfg.task_id, task=getattr(env, "task_name", ""), language=env.language)
    else:
        log.log(event="task", suite=cfg.suite, task_id=cfg.task_id, offline_buffer=str(a.offline_buffer))
    agent = PLDAgent(cfg, NUM_VIEWS, STATE_DIM).to(dev)
    log.log(event="model", trainable_params={n: sum(p.numel() for p in m.parameters() if p.requires_grad)
                                             for n, m in [("critic", agent.critic), ("actor", agent.actor),
                                                          ("pre_actor", agent.pre_actor), ("vision", agent.vision)]})
    bounds = (agent.act_lo.cpu().numpy(), agent.act_hi.cpu().numpy())
    log.log(event="action_bounds", q01=bounds[0].tolist(), q99=bounds[1].tolist(), action_norm=cfg.action_norm)
    mk_buf = lambda: ReplayBuffer(cfg.buffer_capacity, NUM_VIEWS, cfg.rl_image_size, STATE_DIM, cfg.action_dim,
                                  act_bounds=bounds)
    episode_counter = 0

    # ------------------------------------------------------------ Step 2：离线成功轨迹
    # 必须正好有 offline_success_episodes 条成功轨迹：已有文件先全部用上，不够就现场补采，补不够就报错（不静默进入 Cal-QL）。
    N = cfg.offline_success_episodes
    keys = ("images", "states", "a_base", "action", "a_base_next", "reward", "done")
    off_path = a.offline_buffer if a.offline_buffer is not None else out / "offline_buffer.npz"
    pre_dir = Path(cfg.offline_dir) / f"task_{cfg.task_id:02d}" if (cfg.offline_dir and not a.fake) else None
    pre_files = sorted(pre_dir.glob("ep_*.npz"), key=lambda f: int(np.load(f)["attempt"])) if not a.offline_buffer and pre_dir and pre_dir.is_dir() else []
    if a.offline_buffer or off_path.exists():
        with np.load(off_path) as saved_buffer:
            d = dict(saved_buffer)
        st = runcheck.check_offline_npz(d, cfg.to_dict())
        offline = ReplayBuffer(max(int(d["meta"][1]), 1), NUM_VIEWS, cfg.rl_image_size, STATE_DIM, cfg.action_dim,
                               act_bounds=bounds)
        offline.load_state_dict(d)
        if offline.episodes < N:
            raise RuntimeError(f"{off_path} 只有 {offline.episodes} 条轨迹，少于 {N} 条")
        log.log(event="offline_loaded", episodes=offline.episodes, transitions=offline.size, fingerprint=st)
    else:
        use = pre_files[:N]
        cap = sum(len(np.load(f)["reward"]) for f in use) if len(use) == N else cfg.buffer_capacity
        offline = ReplayBuffer(max(cap, 1), NUM_VIEWS, cfg.rl_image_size, STATE_DIM, cfg.action_dim, act_bounds=bounds)
        for f in use:                                  # 读已采集好的成功轨迹（只取需要的字段）
            z = np.load(f)
            assert bool(z["success"]) and float(z["reward"][-1]) == 1.0, f
            offline.add_episode({k: z[k] for k in keys}, cfg.discount)
        if use:
            log.log(event="offline_from_files", dir=str(pre_dir), episodes=offline.episodes, transitions=offline.size)
        attempts, succ = 0, 0
        while offline.episodes < N and attempts < cfg.offline_max_attempts:   # 不够的现场补采
            ep, st = run_episode(env, base, cfg, episode_counter, "base", seed=cfg.seed + episode_counter)
            episode_counter += 1
            attempts += 1
            if st["success"]:
                offline.add_episode(ep, cfg.discount)
                succ += 1
            log.log(event="offline_episode", attempt=attempts, success=st["success"], steps=st["steps"],
                    collected=offline.episodes, base_success_rate=succ / attempts)
        if offline.episodes < N:
            raise RuntimeError(f"只凑到 {offline.episodes} 条成功轨迹（目标 {N} 条，已尝试 {attempts} 次），不进入 Cal-QL")
        np.savez(off_path, **offline.state_dict(cfg.to_dict()))
        log.log(event="offline_done", episodes=offline.episodes, transitions=offline.size, attempts=attempts)
    if a.stop_after == "offline":
        return

    # ------------------------------------------------------------ Step 3：Cal-QL 预训练
    cq_path = out / "critic_calql.pt"
    if cq_path.exists():
        import torch as _t
        saved = _t.load(str(cq_path), map_location="cpu", weights_only=False).get("cfg", {})
        runcheck.check_or_raise(saved, cfg.to_dict(), runcheck.CALQL_KEYS, f"已有的 {cq_path}")
        agent.load(str(cq_path))
        log.log(event="calql_loaded")
    else:
        agent.train()
        save_at = {int(s) for s in cfg.calql_save_steps.split(",")} if cfg.calql_save_steps else set()
        for i in range(1, cfg.calql_steps + 1):
            diag = i % cfg.log_every == 0 or i == cfg.calql_steps
            info = agent.calql_step(offline.sample(cfg.batch_size, rng, dev), diag=diag)
            if diag:
                log.log(event="calql", step=i, **info)
            if i in save_at:
                p = out / f"critic_calql_{f'{i // 1000}k' if i % 1000 == 0 else i}.pt"
                agent.save(str(p), {"calql_step": i})
                log.log(event="calql_saved", step=i, path=str(p))
        # Cal-QL 期间只训练临时残差 Actor（pre_actor）；在线残差 Actor 保持随机初始化进入在线阶段（PLD Algorithm 1）
        agent.save(str(cq_path))
        log.log(event="calql_done")
    if a.stop_after == "calql":
        return

    # ------------------------------------------------------------ Step 4–9：warmup + 在线 RL
    online = mk_buf()
    sample_fn = lambda: mixed_batch(offline, online, cfg.batch_size, cfg.offline_ratio, rng, dev)
    window = deque(maxlen=cfg.success_window)
    env_steps, learner_iters, last_log, last_save = 0, 0, 0, 0
    info: dict = {}

    def on_step():
        nonlocal env_steps, learner_iters, info, last_log
        env_steps += 1
        if online.size >= cfg.learner_start and (cfg.learner_during_warmup or online_episode >= cfg.warmup_episodes):
            for _ in range(cfg.updates_per_env_step):
                info = agent.learner_iteration(sample_fn)
                learner_iters += 1
        if env_steps - last_log >= cfg.log_every:
            last_log = env_steps
            log.log(event="learner", env_steps=env_steps, learner_iters=learner_iters, **info)

    online_episode = 0
    agent.train()
    while env_steps < cfg.total_env_steps:
        warm = online_episode < cfg.warmup_episodes
        probe_cap = int(cfg.probe_max_frac * cfg.max_episode_steps)
        probe = int(rng.integers(0, probe_cap + 1)) if (probe_cap > 0 and (not warm or cfg.probe_during_warmup)) else 0
        ep, st = run_episode(env, base, cfg, episode_counter, "base" if warm else "residual", agent=agent,
                             probe_steps=probe, on_step=on_step, seed=cfg.seed + episode_counter)
        episode_counter += 1
        online_episode += 1
        online.add_episode(ep, cfg.discount, with_mc=cfg.online_mc_calibration)
        window.append(float(st["success"]))
        log.log(event="episode", phase="warmup" if warm else "rl", episode=online_episode, env_steps=env_steps,
                success=st["success"], steps=st["steps"], probe_steps=st["probe_steps"],
                success_rate_window=float(np.mean(window)), online_size=online.size)
        if env_steps - last_save >= cfg.save_every or env_steps >= cfg.total_env_steps:
            last_save = env_steps
            agent.save(str(out / f"ckpt_{env_steps:07d}.pt"), {"env_steps": env_steps, "online_episode": online_episode})
        if a.stop_after == "warmup" and not warm:   # smoke：warmup 之后再跑一个残差回合就退出
            break
    env.close()
    log.log(event="done", env_steps=env_steps, learner_iters=learner_iters)


if __name__ == "__main__":
    main()
