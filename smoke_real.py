#!/usr/bin/env python3
"""真实接口 smoke：π0（LeRobot 检查点）+ LIBERO，只跑几十步，不训练。

检查：任务语言、π0 观测处理链、基础动作形状和范围、RL 观测（图像/状态）、
base 回合与 residual 回合（随机初始化 Actor + probing）的数据整理、buffer 写入与采样、一次 learner 迭代。
默认可以全程在 CPU 上跑（CUDA_VISIBLE_DEVICES= ），不占 GPU。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pld.agent import PLDAgent  # noqa: E402
from pld.buffer import ReplayBuffer, mixed_batch  # noqa: E402
from pld.config import PLDConfig  # noqa: E402
from pld.envs import LiberoTaskEnv, Pi0Base, rl_view  # noqa: E402
from pld.rollout import run_episode  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", default="libero_90")
    p.add_argument("--task-ids", type=int, nargs="+", default=[1])
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--probe", type=int, default=10)
    p.add_argument("--n-action-steps", type=int, default=10)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--libero-config", default="/root/host/sdg/SDG-VLA/config/libero")
    p.add_argument("--list-tasks", action="store_true", help="只列出该 suite 的任务语言")
    a = p.parse_args()
    torch.set_num_threads(a.threads)

    if a.list_tasks:
        import os
        os.environ.setdefault("LIBERO_CONFIG_PATH", a.libero_config)
        from libero.libero import benchmark
        s = benchmark.get_benchmark(a.suite)(task_order_index=0)
        for i in range(s.n_tasks):
            print(i, s.get_task(i).language)
        return

    cfg = PLDConfig(suite=a.suite, task_id=a.task_ids[0], device=a.device, max_episode_steps=a.steps,
                    batch_size=8, calql_n_actions=2)
    t0 = time.time()
    env = LiberoTaskEnv(cfg.suite, cfg.task_id, cfg.camera_size, cfg.max_episode_steps, cfg.num_steps_wait, a.libero_config)
    print(json.dumps({"task_id": cfg.task_id, "task": env.task_name, "language": env.language,
                      "init_states": len(env.init_states), "env_build_s": round(time.time() - t0, 1)}, ensure_ascii=False))
    t0 = time.time()
    base = Pi0Base(cfg.base_checkpoint, a.device, env.language, a.n_action_steps, lora_base=cfg.base_lora_base)
    print(json.dumps({"pi0_load_s": round(time.time() - t0, 1), "n_action_steps": base.policy.config.n_action_steps}))

    # ---- 单步检查
    obs = env.reset(0, seed=0)
    base.reset()
    t0 = time.time()
    a_b = base.act(obs)
    im, st = rl_view(obs, cfg.rl_image_size)
    print(json.dumps({"first_infer_s": round(time.time() - t0, 1), "a_b": np.round(a_b, 4).tolist(),
                      "rl_images": list(im.shape), "rl_state": np.round(st, 4).tolist()}))
    assert a_b.shape == (7,) and np.all(np.isfinite(a_b))

    # ---- base 回合
    t0 = time.time()
    ep_b, st_b = run_episode(env, base, cfg, 0, "base", seed=0)
    acts = ep_b["action"]
    print(json.dumps({"base_episode": st_b, "s": round(time.time() - t0, 1), "T": len(ep_b["reward"]),
                      "action_min": np.round(acts.min(0), 3).tolist(), "action_max": np.round(acts.max(0), 3).tolist()}))
    assert ep_b["images"].shape[0] == len(ep_b["reward"]) + 1

    # ---- residual 回合（随机初始化 Actor + probing）
    agent = PLDAgent(cfg, 2, 8).to(a.device)
    t0 = time.time()
    ep_r, st_r = run_episode(env, base, cfg, 1, "residual", agent=agent, probe_steps=a.probe, seed=1)
    d = ep_r["action"] - np.clip(ep_r["a_base"], -1, 1)
    print(json.dumps({"residual_episode": st_r, "s": round(time.time() - t0, 1), "T": len(ep_r["reward"]),
                      "max_abs_residual": float(np.abs(d).max())}))
    assert len(ep_r["reward"]) == st_r["steps"] - st_r["probe_steps"]
    assert np.abs(d).max() <= cfg.action_scale + 1e-4

    # ---- buffer + 一次 learner 迭代
    bounds = (agent.act_lo.cpu().numpy(), agent.act_hi.cpu().numpy())   # 与正式训练相同的 q01/q99 归一化空间
    off, on = (ReplayBuffer(1000, 2, cfg.rl_image_size, 8, 7, act_bounds=bounds) for _ in range(2))
    off.add_episode(ep_b, cfg.discount)
    on.add_episode(ep_r, cfg.discount)
    rng = np.random.default_rng(0)
    info = agent.calql_step(off.sample(8, rng, a.device))
    info.update(agent.learner_iteration(lambda: mixed_batch(off, on, 8, 0.5, rng, a.device)))
    assert all(np.isfinite(v) for v in info.values())
    print(json.dumps({"learner_ok": True, **{k: round(v, 4) for k, v in info.items()}}))
    env.close()
    print("SMOKE_REAL_OK")


if __name__ == "__main__":
    main()
