#!/usr/bin/env python3
"""用某个在线检查点按训练时同样的方式跑回合（随机残差 + base-policy probing），逐步记录诊断数据。不训练、不写 buffer。

每个回合存一个 npz：
  逐步：x 的 RL 图像/状态、π0 原始动作 a_b、执行动作 ā、残差 u、是否在 probing、
        末端位置、夹爪开口、碗的位置、抽屉关节角、两个子目标（抽屉关上 / 碗在柜顶）是否满足
  失败回合另存 agentview 原始 RGB（用于人工核对失败类型）
用法：python diag_rollout.py --ckpt runs/pld_v6/task1_seed0/ckpt_0100413.pt --episodes 50 --start 0 --out runs/diag_v6
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pld.agent import PLDAgent  # noqa: E402
from pld.config import PLDConfig  # noqa: E402
from pld.envs import LiberoTaskEnv, Pi0Base, rl_view  # noqa: E402

NUM_VIEWS, STATE_DIM = 2, 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--start", type=int, default=0, help="回合编号起点（初始状态 = 编号 % 50，种子 = 900000 + 编号）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--libero-config", default="/root/host/sdg/SDG-VLA/config/libero")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfgd = dict(ck["cfg"]); cfgd["device"] = a.device
    cfg = PLDConfig(**cfgd)
    agent = PLDAgent(cfg, NUM_VIEWS, STATE_DIM).to(a.device)
    agent.load_state_dict(ck["model"]); agent.eval()
    env = LiberoTaskEnv(cfg.suite, cfg.task_id, cfg.camera_size, cfg.max_episode_steps, cfg.num_steps_wait, a.libero_config, -1)
    base = Pi0Base(cfg.base_checkpoint, a.device, env.language, cfg.base_n_action_steps, lora_base=cfg.base_lora_base)
    inner = env.env.env
    goals = inner.parsed_problem["goal_state"]
    rng = np.random.default_rng(12345 + a.start)
    probe_cap = int(cfg.probe_max_frac * cfg.max_episode_steps)
    k = cfg.residual_dims

    for i in range(a.start, a.start + a.episodes):
        t0 = time.time()
        p = int(rng.integers(0, probe_cap + 1))
        torch.manual_seed(900000 + i)
        obs = env.reset(i, seed=900000 + i)
        base.reset()
        rec = {key: [] for key in ("images", "states", "a_base", "action", "u", "probe", "eef", "grip", "bowl",
                                   "drawer", "goal0", "goal1", "raw_rgb")}
        a_b = base.act(obs)
        success, steps = False, 0
        while True:
            im, st = rl_view(obs, cfg.rl_image_size)
            if steps >= p:
                with torch.no_grad():
                    dev = a.device
                    ab = torch.as_tensor(a_b, device=dev, dtype=torch.float32).unsqueeze(0)
                    ab_s = torch.cat([agent.to_norm(ab[..., :k]), ab[..., k:]], -1)
                    a_s, u, _ = agent.residual(agent.feats(torch.as_tensor(im, device=dev).unsqueeze(0)),
                                               torch.as_tensor(st, device=dev).unsqueeze(0), ab_s)
                    act = torch.cat([agent.to_raw(a_s[..., :k]), a_s[..., k:]], -1)[0].cpu().numpy()
                    u = u[0].cpu().numpy()
            else:
                act, u = np.clip(a_b, -1, 1), np.zeros(k, np.float32)
            raw = inner._get_observations()
            rec["images"].append(im); rec["states"].append(st)
            rec["a_base"].append(a_b.astype(np.float32)); rec["action"].append(np.asarray(act, np.float32))
            rec["u"].append(u.astype(np.float32)); rec["probe"].append(steps < p)
            rec["eef"].append(raw["robot0_eef_pos"]); rec["grip"].append(raw["robot0_gripper_qpos"])
            rec["bowl"].append(raw["akita_black_bowl_1_pos"])
            rec["drawer"].append(float(inner.sim.data.get_joint_qpos("wooden_cabinet_1_top_level")))
            rec["goal0"].append(bool(inner._eval_predicate(goals[0]))); rec["goal1"].append(bool(inner._eval_predicate(goals[1])))
            rec["raw_rgb"].append(np.asarray(obs["pixels"]["image"], np.uint8))
            obs, r, term, trunc, info = env.step(act)
            steps += 1
            success = success or bool(info["is_success"])
            if term or trunc:
                break
            a_b = base.act(obs)
        arrs = {key: np.asarray(v) for key, v in rec.items() if key != "raw_rgb"}
        if not success:
            arrs["raw_rgb"] = np.asarray(rec["raw_rgb"], np.uint8)
        np.savez_compressed(out / f"ep_{i:04d}.npz", success=success, steps=steps, probe_len=p, goals=json.dumps(goals), **arrs)
        print(json.dumps({"ep": i, "success": success, "steps": steps, "probe": p, "sec": round(time.time() - t0, 1)}), flush=True)
    env.close()


if __name__ == "__main__":
    main()
