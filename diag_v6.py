#!/usr/bin/env python3
"""v6 平台期诊断：Critic 与残差 Actor（CPU，不训练）。

两组各 256 个状态：
  offline：离线成功轨迹里的状态（π0 成功时会经过的状态）
  rollout：diag_rollout.py 用同一检查点跑出来的回合里、残差接管后的状态（当前策略实际访问的状态，含失败回合）
Critic：Q(s,a_b)、Q(s,a_b+δ)（δ 取均值 / 采样）、ΔQ、‖∇_a Q‖、|Q1−Q2|；离线组另算 TD 损失与保守项
Actor：残差 u 的均值 / 标准差、σ、各维原始残差幅度、‖δ‖/‖a_b‖（原始空间前 6 维）、熵、α、截断比例
"""
import argparse, glob, json, sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pld.agent import PLDAgent, td_target  # noqa: E402
from pld.buffer import ReplayBuffer  # noqa: E402
from pld.config import PLDConfig  # noqa: E402

NUM_VIEWS, STATE_DIM = 2, 8
r3 = lambda v: [round(float(x), 3) for x in v]


def critic_actor(ag, f, s, ab_s, a_data=None):
    cfg, k = ag.cfg, ag.cfg.residual_dims
    o = {}
    with torch.no_grad():
        q_b = ag.critic(f, s, ab_s)
        a_mean, u_mean, _ = ag.residual(f, s, ab_s, deterministic=True)
        a_samp, u_samp, logp = ag.residual(f, s, ab_s)
        mu, log_std = ag.actor(f, s, ab_s)
        q_m = ag.critic(f, s, a_mean).min(0).values
        q_s = ag.critic(f, s, a_samp).min(0).values
    qb = q_b.min(0).values
    o["Q(s,a_b)"] = (float(qb.mean()), float(qb.std()))
    o["Q(s,a_b+δ_mean)"] = float(q_m.mean()); o["Q(s,a_b+δ_sample)"] = float(q_s.mean())
    o["ΔQ mean / sample"] = (float((q_m - qb).mean()), float((q_s - qb).mean()))
    o["P(ΔQ_mean>0)"] = float((q_m > qb).float().mean())
    o["|Q1-Q2| at a_b"] = float((q_b[0] - q_b[1]).abs().mean())
    o["|dQ/da| at a_b"] = ag.action_grad_norm(f, s, ab_s)
    o["|dQ/da| at a_b+δ_mean"] = ag.action_grad_norm(f, s, a_mean)
    # Actor
    half = (ag.act_hi - ag.act_lo) / 2 * cfg.action_scale
    raw_samp = u_samp * half; raw_mean = u_mean * half
    ab_raw = ag.to_raw(ab_s[..., :k])
    o["u_mean(det) per dim"] = r3(u_mean.mean(0)); o["u sample std per dim"] = r3(u_samp.std(0))
    o["sigma per dim"] = r3(log_std.exp().mean(0))
    o["|δ_raw| det per dim"] = r3(raw_mean.abs().mean(0)); o["|δ_raw| sample per dim"] = r3(raw_samp.abs().mean(0))
    o["|a_b_raw| per dim"] = r3(ab_raw.abs().mean(0))
    o["‖δ‖/‖a_b‖ det / sample"] = (float((raw_mean.norm(dim=-1) / (ab_raw.norm(dim=-1) + 1e-6)).mean()),
                                    float((raw_samp.norm(dim=-1) / (ab_raw.norm(dim=-1) + 1e-6)).mean()))
    o["entropy (-log pi)"] = float(-logp.mean())
    o["clip_frac sample"] = ag.clip_frac(ab_s, u_samp)
    o["|u|>0.9 frac sample"] = float((u_samp.abs() > 0.9).float().mean())
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--rollouts", default=None)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads); torch.manual_seed(0)
    run = Path(a.run)
    ck = torch.load(run / a.ckpt, map_location="cpu", weights_only=False)
    cfgd = dict(ck["cfg"]); cfgd["device"] = "cpu"
    cfg = PLDConfig(**cfgd)
    ag = PLDAgent(cfg, NUM_VIEWS, STATE_DIM); ag.load_state_dict(ck["model"]); ag.eval()
    k = cfg.residual_dims
    res = {"ckpt": a.ckpt, "extra": ck.get("extra"), "alpha": float(ag.log_alpha.exp())}

    # ---- offline 组
    d = dict(np.load(run / "offline_buffer.npz"))
    buf = ReplayBuffer(max(int(d["meta"][1]), 1), NUM_VIEWS, cfg.rl_image_size, STATE_DIM, cfg.action_dim,
                       act_bounds=(ag.act_lo.numpy(), ag.act_hi.numpy()))
    buf.load_state_dict(d)
    b = buf.sample(a.n, np.random.default_rng(0), "cpu")
    with torch.no_grad():
        f, fn = ag.feats(b["images"]), ag.feats(b["next_images"])
    o = critic_actor(ag, f, b["state"], b["a_base"])
    with torch.no_grad():
        a_n, _, _ = ag.residual(fn, b["next_state"], b["a_base_next"])
        y = td_target(b["reward"], b["done"], ag.target_critic(fn, b["next_state"], a_n).min(0).values, cfg.discount)
        q = ag.critic(f, b["state"], b["action"])
        o["TD loss (offline batch)"] = float(((q - y.unsqueeze(0)) ** 2).mean())
        reg, st = ag.conservative_reg(f, fn, b, q)
        o["Cal-QL reg R"] = float(reg.mean()); o["Q_rand"] = st["q_rand"]; o["Q_policy"] = st["q_policy"]
        o["MC return G"] = float(b["mc_return"].mean()); o["y mean"] = float(y.mean())
    res["offline"] = o

    # ---- rollout 组（残差接管后的状态）
    if a.rollouts:
        ims, sts, abs_, succ = [], [], [], []
        for p in sorted(glob.glob(str(Path(a.rollouts) / "ep_*.npz"))):
            z = np.load(p)
            m = ~z["probe"]
            ims.append(z["images"][m]); sts.append(z["states"][m]); abs_.append(z["a_base"][m])
            succ.append(np.full(m.sum(), bool(z["success"])))
        ims, sts, abs_, succ = (np.concatenate(x) for x in (ims, sts, abs_, succ))
        for tag, mask in (("rollout_all", np.ones(len(succ), bool)), ("rollout_success_eps", succ),
                          ("rollout_failure_eps", ~succ)):
            idx = np.flatnonzero(mask)
            if len(idx) == 0:
                continue
            idx = np.random.default_rng(1).choice(idx, min(a.n, len(idx)), replace=False)
            ab = torch.as_tensor(abs_[idx])
            ab_s = torch.cat([ag.to_norm(ab[:, :k]), ab[:, k:]], -1)
            with torch.no_grad():
                f = ag.feats(torch.as_tensor(ims[idx]))
            res[tag] = critic_actor(ag, f, torch.as_tensor(sts[idx]), ab_s)
            res[tag]["n_states"] = len(idx)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
