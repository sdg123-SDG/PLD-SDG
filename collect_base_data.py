#!/usr/bin/env python3
"""用冻结的 π0 在论文 §4.1 的 8 个 LIBERO-90 任务上采集成功轨迹（PLD 离线 buffer / 示范数据的原料）。

每个任务：反复用 π_b 跑回合（reset 到第 k%50 个初始状态，k 为尝试序号），只保存成功的回合，
直到凑够 --per-task 条成功或达到 --max-attempts（防死循环）。失败回合不保存、不记录。
每条成功回合存（对应论文的 o_t, g, a_t, r_t）：
  rgb_agentview / rgb_wrist   (T+1,H,W,3) 环境原始 RGB（未旋转，分辨率=环境相机分辨率）
  proprio_*                   (T+1,·) 关节角、关节速度、末端位置/四元数、夹爪
  language                    任务指令 g
  action (T,7)                实际执行的动作 a_t；a_base / a_base_next 为 π_b 动作
  reward (T,)、done (T,)      稀疏 0/1 奖励与终止
  images (T+1,2,128,128,3)、states (T+1,8)   RL/π0 用的观测
  attempt / init_state / seed 元数据
可续跑：从已存成功回合里读最大尝试序号接着试。输出：<out>/task_XX/ep_NNN.npz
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
from pld.config import PLDConfig  # noqa: E402
from pld.envs import LiberoTaskEnv, Pi0Base  # noqa: E402
from pld.rollout import run_episode  # noqa: E402

PAPER_TASKS = [1, 2, 17, 21, 33, 34, 46, 47]   # 论文表 4 / §4.1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task-ids", type=int, nargs="+", default=PAPER_TASKS)
    p.add_argument("--per-task", type=int, default=50, help="每个任务要收集的成功回合数")
    p.add_argument("--max-attempts", type=int, default=1000, help="每个任务的尝试上限（只是防死循环；目标是凑够 --per-task 条成功）")
    p.add_argument("--checkpoint", default=None,
                   help="默认用 PLDConfig.base_checkpoint（LoRA adapter 目录，此时 --lora-base 默认取 PLDConfig.base_lora_base）")
    p.add_argument("--lora-base", default=None,
                   help="给了则 --checkpoint 视为 PEFT adapter 目录，此为未改动的 π0 基础权重目录；传 none 表示 --checkpoint 是完整 π0")
    p.add_argument("--camera-size", type=int, default=None, help="环境渲染分辨率；LoRA 微调数据是 128×128")
    p.add_argument("--max-episode-steps", type=int, default=400)
    p.add_argument("--out", default=None, help="默认 PLDConfig.offline_dir（训练读取的目录）")
    p.add_argument("--device", default="cuda")
    p.add_argument("--render-gpu", type=int, default=-1)
    p.add_argument("--libero-config", default="/root/host/sdg/SDG-VLA/config/libero")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--shard-index", type=int, default=0, help="多进程协作：本进程只试 attempt %% shard-count == shard-index 的序号")
    p.add_argument("--shard-count", type=int, default=1)
    p.add_argument("--n-action-steps", type=int, default=None, help="π0 每次推理后执行的步数（默认沿用检查点，50）；v8 用 20")
    p.add_argument("--gripper-residual", type=lambda s: s.lower() in ("1", "true", "yes"), default=False,
                   help="v8：执行时夹爪按 0 阈值转成 ±1（与夹爪混合残差训练一致）")
    a = p.parse_args()
    torch.set_num_threads(a.threads)

    cfg = PLDConfig(max_episode_steps=a.max_episode_steps, base_n_action_steps=a.n_action_steps,
                    gripper_residual=a.gripper_residual)
    if a.camera_size:
        cfg.camera_size = a.camera_size
    ckpt = a.checkpoint or cfg.base_checkpoint
    if a.lora_base is None:            # 默认与训练一致：用 config 里的 LoRA 设置
        lora_base = cfg.base_lora_base if a.checkpoint is None else None
    else:
        lora_base = None if a.lora_base.lower() == "none" else a.lora_base
    out = Path(a.out or cfg.offline_dir)
    print(json.dumps({"checkpoint": ckpt, "lora_base": lora_base, "out": str(out)}, ensure_ascii=False), flush=True)
    short = {}
    base = None
    for tid in a.task_ids:
        d = out / f"task_{tid:02d}"
        d.mkdir(parents=True, exist_ok=True)
        saved = sorted(d.glob("ep_*.npz"))
        n_ok = len(saved)
        base_att = (max(int(np.load(f)["attempt"]) for f in saved) + 1) if saved else 0   # 只存成功回合；从已有最大尝试序号之后接着试
        K, k = a.shard_count, a.shard_index
        n_att = base_att + ((k - base_att) % K)       # 本分片的第一个尝试序号（各分片的序号互不重叠）
        if n_ok >= a.per_task:
            print(f"[task {tid}] 已有 {n_ok} 条，跳过", flush=True)
            continue
        env = LiberoTaskEnv(cfg.suite, tid, cfg.camera_size, a.max_episode_steps, cfg.num_steps_wait,
                            a.libero_config, a.render_gpu)
        if base is None:
            t0 = time.time()
            base = Pi0Base(ckpt, a.device, env.language, cfg.base_n_action_steps, lora_base=lora_base)
            print(f"π0 加载 {time.time() - t0:.0f}s", flush=True)
        base.task_text = env.language
        print(f"[task {tid}] {env.language!r}  已有 {n_ok} 条，从尝试序号 {n_att} 继续", flush=True)
        tries = 0
        while len(list(d.glob("ep_*.npz"))) < a.per_task and tries < a.max_attempts:   # 各进程共用同一目录，按目录里的总数判断是否够 50
            t0 = time.time()
            cfg.task_id = tid
            torch.manual_seed(n_att)
            ep, st = run_episode(env, base, cfg, n_att, "base", seed=n_att, record_raw=True)
            if st["success"]:   # 失败回合不保存、不记录
                np.savez(d / f"ep_a{n_att:05d}.npz", language=env.language, task_id=tid, attempt=n_att,
                         init_state=n_att % len(env.init_states), seed=n_att, success=True,
                         n_action_steps=-1 if cfg.base_n_action_steps is None else cfg.base_n_action_steps,
                         gripper_residual=cfg.gripper_residual, base_checkpoint=ckpt, **ep)
                n_ok += 1
                print(json.dumps({"task_id": tid, "saved": n_ok, "attempt": n_att, "steps": st["steps"],
                                  "sec": round(time.time() - t0, 1)}), flush=True)
            else:   # 失败回合不保存，只记一行日志（用于统计基础策略成功率）
                print(json.dumps({"task_id": tid, "failed_attempt": n_att, "steps": st["steps"],
                                  "sec": round(time.time() - t0, 1)}), flush=True)
            n_att += K
            tries += 1
        env.close()
        print(f"[task {tid}] 结束：{n_ok} 条", flush=True)
        if n_ok < a.per_task:
            short[tid] = n_ok
    if short:   # 有任务没凑够：明确报错（训练端也会拒绝少于 offline_success_episodes 条的数据）
        print(json.dumps({"not_enough": short, "need": a.per_task}), flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
