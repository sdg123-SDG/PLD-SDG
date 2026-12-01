#!/usr/bin/env python3
"""PLD 第一阶段在线 RL：异步 Actor–Learner 版本（PLD 附录 B.2 的 SERL 式异步采集与学习）。

两个进程：
  Actor（子进程）  ：持有环境、冻结 π0、一份残差 Actor 副本；一直与环境交互（warmup / probing / 残差），
                    每产生一条转移就立刻发给 Learner；每个环境步检查版本号，版本变了就换上最新参数。
  Learner（本进程）：持有离线 / 在线 buffer、Critic、Target Critic、残差 Actor、温度。循环：
                    ① 把 Actor 已送来的转移全部写进在线 buffer（learner_wait_new_data=True 时，
                       若自上次迭代以来没有新转移就等，保证每次迭代都在更新过的 buffer 上抽样）
                    ② 一次 learner 迭代：Critic×2 → Actor+温度×1（每次各自重新抽 128 离线 + 128 在线），
                       每次 Critic 更新后 Polyak
                    ③ 每完成 sync_every 次迭代（默认 4），把残差 Actor 参数写进共享内存、版本号 +1
其余设置（Cal-QL 初始化、warmup 100 回合、probing、Table 5 超参数）与串行版 train_pld.py 相同。
Cal-QL 不在这里训练：用 --calql-init 指定 train_pld.py 保存的 Cal-QL 检查点。
"""
from __future__ import annotations

import json
import queue as queue_mod
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.multiprocessing as mp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pld.agent import PLDAgent  # noqa: E402
from pld.buffer import ReplayBuffer, mixed_batch  # noqa: E402
from pld.config import PLDConfig  # noqa: E402
from pld.rollout import run_episode  # noqa: E402
from train_pld import NUM_VIEWS, STATE_DIM, Logger, build_env_and_base, parse_args  # noqa: E402
from pld import runcheck  # noqa: E402


# ----------------------------------------------------------------------------- Actor 进程
def actor_main(cfg_dict, args_dict, shared, version, lock, env_steps_shared, q, stop_event):
    class A:
        pass
    a = A()
    for k, v in args_dict.items():
        setattr(a, k, v)
    cfg = PLDConfig(**cfg_dict)
    if a.torch_threads:
        torch.set_num_threads(a.torch_threads)
    torch.manual_seed(cfg.seed + 1)
    dev = torch.device(cfg.device)
    try:
        env, base = build_env_and_base(cfg, a)
        agent = PLDAgent(cfg, NUM_VIEWS, STATE_DIM).to(dev)
        agent.train()
        local_version = -1

        def sync():
            nonlocal local_version
            if version.value != local_version:
                with lock:
                    agent.actor.load_state_dict(shared)
                    local_version = version.value

        rng = np.random.default_rng(cfg.seed)
        env_steps, episode_counter, online_episode = 0, 0, 0   # env_steps = 入库（计入训练预算）的环境步
        env_steps_all = 0                                     # 真实环境交互步数（含 probing 前缀）

        def on_transition(tr):
            q.put(("step", tr))

        def on_step():
            nonlocal env_steps
            env_steps += 1
            env_steps_shared.value = env_steps
            sync()

        sync()
        while env_steps < cfg.total_env_steps and not stop_event.is_set():
            warm = online_episode < cfg.warmup_episodes
            probe_cap = int(cfg.probe_max_frac * cfg.max_episode_steps)
            probe = int(rng.integers(0, probe_cap + 1)) if (probe_cap > 0 and (not warm or cfg.probe_during_warmup)) else 0
            _, st = run_episode(env, base, cfg, episode_counter, "base" if warm else "residual", agent=agent,
                                probe_steps=probe, on_step=on_step, seed=cfg.seed + episode_counter,
                                on_transition=on_transition)
            episode_counter += 1
            online_episode += 1
            env_steps_all += st["steps"]
            q.put(("episode", {"success": bool(st["success"]), "steps": st["steps"], "probe_steps": st["probe_steps"],
                               "probe_success": bool(st["probe_success"]), "env_steps_all": env_steps_all,
                               "env_steps": env_steps, "episode": online_episode, "warm": warm,
                               "policy_version": local_version}))
        env.close()
        q.put(("done", {"env_steps": env_steps}))
    except BaseException as e:
        import traceback
        q.put(("error", f"{type(e).__name__}: {e}\n{traceback.format_exc()}"))
        raise


# ----------------------------------------------------------------------------- Learner（主进程）
def load_offline(cfg, out: Path, log, bounds) -> ReplayBuffer:
    off_path = out / "offline_buffer.npz"
    if off_path.exists():
        d = dict(np.load(off_path))
        st = runcheck.check_offline_npz(d, cfg.to_dict())
        offline = ReplayBuffer(max(int(d["meta"][1]), 1), NUM_VIEWS, cfg.rl_image_size, STATE_DIM, cfg.action_dim,
                               act_bounds=bounds)
        offline.load_state_dict(d)
        if offline.episodes < cfg.offline_success_episodes:
            raise RuntimeError(f"{off_path} 只有 {offline.episodes} 条轨迹，少于 {cfg.offline_success_episodes} 条")
        log.log(event="offline_loaded", episodes=offline.episodes, transitions=offline.size, fingerprint=st)
        return offline
    pre_dir = Path(cfg.offline_dir) / f"task_{cfg.task_id:02d}"
    files = sorted(pre_dir.glob("ep_*.npz"), key=lambda f: int(np.load(f)["attempt"]))
    if len(files) < cfg.offline_success_episodes:
        raise RuntimeError(f"{pre_dir} 里只有 {len(files)} 条成功轨迹，不够 {cfg.offline_success_episodes} 条")
    keys = ("images", "states", "a_base", "action", "a_base_next", "reward", "done")
    use = files[: cfg.offline_success_episodes]
    cap = sum(len(np.load(f)["reward"]) for f in use)
    offline = ReplayBuffer(cap, NUM_VIEWS, cfg.rl_image_size, STATE_DIM, cfg.action_dim, act_bounds=bounds)
    for f in use:
        z = np.load(f)
        assert bool(z["success"]) and float(z["reward"][-1]) == 1.0, f
        runcheck.check_episode_file(z, cfg, f)
        offline.add_episode({k: z[k] for k in keys}, cfg.discount)
    np.savez(off_path, **offline.state_dict(cfg.to_dict()))
    log.log(event="offline_from_files", dir=str(pre_dir), episodes=offline.episodes, transitions=offline.size)
    return offline


def main():
    cfg, a = parse_args()
    if not cfg.calql_init:
        raise SystemExit("异步版需要 --calql-init 指定 Cal-QL 检查点")
    if a.torch_threads:
        torch.set_num_threads(a.torch_threads)
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg.to_dict() | {"fake": a.fake, "async": True}, indent=2, ensure_ascii=False))
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    log = Logger(out)
    dev = torch.device(cfg.device)

    agent = PLDAgent(cfg, NUM_VIEWS, STATE_DIM).to(dev)
    saved_cfg = torch.load(cfg.calql_init, map_location="cpu", weights_only=False).get("cfg", {})
    runcheck.check_or_raise(saved_cfg, cfg.to_dict(), runcheck.DATA_KEYS + runcheck.MODEL_KEYS,
                            f"Cal-QL 检查点 {cfg.calql_init}")
    extra = agent.load(cfg.calql_init)
    log.log(event="calql_init_loaded", path=cfg.calql_init, extra=extra)
    bounds = (agent.act_lo.cpu().numpy(), agent.act_hi.cpu().numpy())
    log.log(event="action_bounds", q01=bounds[0].tolist(), q99=bounds[1].tolist(), action_norm=cfg.action_norm)
    if a.fake:  # smoke：用假环境现场收集几条 π_b 轨迹当离线数据
        from pld.envs import FakeBase, FakeEnv
        offline = ReplayBuffer(cfg.buffer_capacity, NUM_VIEWS, cfg.rl_image_size, STATE_DIM, cfg.action_dim,
                               act_bounds=bounds)
        env, base = FakeEnv(cfg.camera_size, cfg.max_episode_steps, cfg.seed), FakeBase(seed=cfg.seed)
        for i in range(4):
            ep, _ = run_episode(env, base, cfg, 10_000 + i, "base", seed=10_000 + i)
            offline.add_episode(ep, cfg.discount)
    else:
        offline = load_offline(cfg, out, log, bounds)
    online = ReplayBuffer(cfg.buffer_capacity, NUM_VIEWS, cfg.rl_image_size, STATE_DIM, cfg.action_dim, act_bounds=bounds)
    sample_fn = lambda: mixed_batch(offline, online, cfg.batch_size, cfg.offline_ratio, rng, dev,
                                    fill_from_offline=cfg.online_fill_from_offline)

    ctx = mp.get_context("spawn")
    shared = {k: v.detach().to("cpu").clone().share_memory_() for k, v in agent.actor.state_dict().items()}
    version = ctx.Value("l", 0)
    lock = ctx.Lock()
    env_steps_shared = ctx.Value("l", 0)
    q = ctx.Queue(maxsize=cfg.queue_maxsize)   # 有界队列：满了 Actor 等待（背压）
    stop_event = ctx.Event()

    def publish():
        with lock:
            for k, v in agent.actor.state_dict().items():
                shared[k].copy_(v)
            version.value += 1

    args_dict = {"fake": a.fake, "libero_config": a.libero_config, "render_gpu": a.render_gpu,
                 "base_device": a.base_device, "torch_threads": a.torch_threads}
    proc = ctx.Process(target=actor_main, args=(cfg.to_dict(), args_dict, shared, version, lock, env_steps_shared, q, stop_event),
                       name="pld_actor", daemon=False)
    proc.start()
    log.log(event="actor_started", pid=proc.pid, sync_every=cfg.sync_every, wait_new_data=cfg.learner_wait_new_data)

    agent.train()
    window = deque(maxlen=cfg.success_window)
    window_rl = deque(maxlen=cfg.success_window)   # 只算有残差参与的成功（probing 前缀里就成功的回合记为失败）
    window_takeover = deque(maxlen=cfg.success_window)  # 只统计残差实际接管过的回合（RL 阶段、probing 前缀里没成功）
    learner_iters, last_save, env_steps = 0, 0, 0
    transitions_in = 0          # 在线 buffer 累计收到的转移数
    ep_idx: list[int] = []      # 当前回合已写入在线 buffer 的转移位置（回合结束时回填 G）
    warm_done = cfg.warmup_episodes <= 0
    warm_end_steps = 0          # Warmup 结束时的环境步数
    warm_end_learner_iters = 0  # Warmup 结束时的更新次数
    seen_at_last_iter = -1      # 上一次迭代时的 transitions_in
    wait_time = 0.0
    info: dict = {}
    acc_sum: dict = {}          # 日志区间内各指标的累加（learner 日志记区间平均，而不是最后一次迭代的值）
    acc_n: dict = {}
    t_log = time.time()
    done = False

    def handle(msg):
        nonlocal done, env_steps, last_save, transitions_in, ep_idx
        nonlocal warm_done, warm_end_steps, warm_end_learner_iters
        kind, body = msg
        if kind == "error":
            raise RuntimeError("Actor 进程出错：\n" + body)
        if kind == "done":
            done = True
            env_steps = body["env_steps"]
        elif kind == "step":
            if body["first"] is not None:
                online.begin_episode(*body["first"])
                ep_idx = []
            ep_idx.append(online.ptr)
            online.add_step(*body["next"], body["a_base"], body["action"], body["a_base_next"], body["reward"], body["done"])
            transitions_in += 1
        elif kind == "episode":
            online.end_episode()
            if cfg.online_mc_calibration:
                online.set_mc_returns(ep_idx, cfg.discount)   # 回溯：成功回合 G_t = γ^(T−1−t)，失败回合全 0
            ep_idx = []
            env_steps = body["env_steps"]
            if not warm_done and body["episode"] >= cfg.warmup_episodes:
                warm_done = True
                warm_end_steps = env_steps
                warm_end_learner_iters = learner_iters
                log.log(event="warmup_done", env_steps=env_steps, episodes=body["episode"], online_size=online.size)
            window.append(float(body["success"]))
            window_rl.append(float(body["success"] and not body["probe_success"]))
            if not body["warm"] and not body["probe_success"]:
                window_takeover.append(float(body["success"]))
            log.log(event="episode", phase="warmup" if body["warm"] else "rl", episode=body["episode"], env_steps=env_steps,
                    env_steps_all=body["env_steps_all"], success=body["success"], probe_success=body["probe_success"],
                    steps=body["steps"], probe_steps=body["probe_steps"],
                    success_rate_window=float(np.mean(window)),
                    success_rate_window_excl_probe=float(np.mean(window_rl)),
                    success_rate_takeover=float(np.mean(window_takeover)) if window_takeover else None,
                    online_size=online.size,
                    learner_iters=learner_iters, policy_version=body["policy_version"])
            if env_steps - last_save >= cfg.save_every:
                last_save = env_steps
                agent.save(str(out / f"ckpt_{env_steps:07d}.pt"), {"env_steps": env_steps, "learner_iters": learner_iters,
                                                                  "online_episode": body["episode"]})

    while not done:
        # ① 收下已送到的全部转移；还不能训练、或（wait_new_data 时）自上次迭代以来没有新转移，就阻塞等待
        n_msgs = 0
        while True:
            # Warmup 结束时同时切换环境步数和更新次数的计数基准。
            steps_since_boundary = env_steps_shared.value - warm_end_steps
            iters_since_boundary = learner_iters - warm_end_learner_iters
            cap_ok = (cfg.max_updates_per_env_step <= 0 or
                      iters_since_boundary < cfg.max_updates_per_env_step * steps_since_boundary)
            need_wait = (online.size < cfg.learner_start or not (warm_done or cfg.learner_during_warmup) or not cap_ok
                         or (cfg.learner_wait_new_data and transitions_in == seen_at_last_iter))
            if not need_wait and n_msgs >= cfg.max_msgs_per_iter:
                break
            try:
                t0 = time.time()
                msg = q.get(timeout=1.0) if need_wait else q.get_nowait()
                wait_time += time.time() - t0 if need_wait else 0.0
            except queue_mod.Empty:
                if not proc.is_alive() and q.empty():
                    raise RuntimeError(f"Actor 进程意外退出（exitcode={proc.exitcode}）")
                if need_wait:
                    continue
                break
            handle(msg)
            n_msgs += 1
            if done:
                break
        if done:
            break
        # ② 一次 learner 迭代（Critic×2 + Actor×1，每次重新抽样）
        seen_at_last_iter = transitions_in
        info = agent.learner_iteration(sample_fn)
        learner_iters += 1
        for k, v in info.items():
            if isinstance(v, (int, float)) and np.isfinite(v):
                acc_sum[k] = acc_sum.get(k, 0.0) + float(v)
                acc_n[k] = acc_n.get(k, 0) + 1
        # ③ 每 sync_every 次迭代发布一次残差 Actor 参数
        if learner_iters % cfg.sync_every == 0:
            publish()
        if learner_iters % cfg.log_every == 0:
            now = time.time()
            avg = {k: acc_sum[k] / acc_n[k] for k in acc_sum}
            log.log(event="learner", env_steps=int(env_steps_shared.value), learner_iters=learner_iters,
                    online_transitions=transitions_in, policy_version=int(version.value), warm_done=warm_done,
                    iters_per_sec=cfg.log_every / max(now - t_log, 1e-6), wait_frac=wait_time / max(now - t_log, 1e-6),
                    avg_over_iters=cfg.log_every, **avg)
            t_log, wait_time = now, 0.0
            acc_sum, acc_n = {}, {}

    proc.join(timeout=600)
    agent.save(str(out / f"ckpt_{env_steps:07d}.pt"), {"env_steps": env_steps, "learner_iters": learner_iters})
    log.log(event="done", env_steps=env_steps, learner_iters=learner_iters, online_transitions=transitions_in)


if __name__ == "__main__":
    main()
