#!/usr/bin/env python3
"""v7（calql_impl=official）Cal-QL 发散诊断：不更新任何参数，同一批 256 条离线转移，拆开三个环节。

一、TD 目标：下一状态用临时残差 Actor 采 10 个候选，q_m = min_i Q'_i(x⁺, a'_m)
    单候选 q_1、均值、最大值、最大值 − 均值、q_m > 1 的比例、两个 Target Critic 的差
    y_single = r + γ(1−d)·q_1，y_max = r + γ(1−d)·max_m q_m，与 Q(data) 比较
二、保守项：三组校正后的 Z（随机 Q+6ln2；策略 max(Q,G) − log p，截断候选为 −∞）、LogSumExp、Q(data)、R；
    各组在 softmax 里的权重；TD 与 λR 对 Critic 参数的梯度范数和夹角；两项对"所有 Q 整体 +c"的方向导数
三、支持域：每维 [a_b − c, a_b + c] ∩ [−1, 1] 占整个 [−1, 1] 的比例（6 维乘积 = 策略候选能覆盖的体积比例）；
    策略候选与随机候选的 log 重要性权重量级
"""
import argparse, json, math, sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pld import calql_restore_6d as off  # noqa: E402
from pld.agent import PLDAgent  # noqa: E402
from pld.buffer import ReplayBuffer  # noqa: E402
from pld.config import PLDConfig  # noqa: E402

NUM_VIEWS, STATE_DIM = 2, 8
f3 = lambda v: round(float(v), 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    torch.set_num_threads(a.threads); torch.manual_seed(0)
    run = Path(a.run)
    ck = torch.load(run / a.ckpt, map_location="cpu", weights_only=False)
    cfg = PLDConfig(**(dict(ck["cfg"]) | {"device": "cpu"}))
    assert cfg.calql_impl == "official", cfg.calql_impl
    ag = PLDAgent(cfg, NUM_VIEWS, STATE_DIM); ag.load_state_dict(ck["model"]); ag.train()
    k, K, B = cfg.residual_dims, cfg.calql_n_actions, a.n
    d = dict(np.load(run / "offline_buffer.npz"))
    buf = ReplayBuffer(max(int(d["meta"][1]), 1), NUM_VIEWS, cfg.rl_image_size, STATE_DIM, cfg.action_dim,
                       act_bounds=(ag.act_lo.numpy(), ag.act_hi.numpy()))
    buf.load_state_dict(d)
    b = buf.sample(B, np.random.default_rng(0), "cpu")
    rep = lambda t: t.repeat_interleave(K, 0)
    out = {"ckpt": a.ckpt}
    with torch.no_grad():
        f, fn = ag.feats(b["images"]), ag.feats(b["next_images"])
        s, sn = b["state"], b["next_state"]
        q_data = ag.critic(f, s, b["action"])                     # (2, B)

        # ---------- 一、TD 目标
        an, _, _ = ag.residual(rep(fn), rep(sn), rep(b["a_base_next"]), net=ag.pre_actor)
        qt = ag.target_critic(rep(fn), rep(sn), an).view(2, B, K)
        qm = qt.min(0).values                                       # (B, K)
        nd = (1 - b["done"])
        y_single = b["reward"] + cfg.discount * nd * qm[:, 0]
        y_mean = b["reward"] + cfg.discount * nd * qm.mean(-1)
        y_max = b["reward"] + cfg.discount * nd * qm.max(-1).values
        m = nd > 0
        out["TD"] = {
            "Q(data) mean": f3(q_data.mean()), "MC return G": f3(b["mc_return"].mean()),
            "q_1 (single cand.)": f3(qm[m, 0].mean()), "q mean over 10": f3(qm[m].mean()),
            "max_m q_m": f3(qm[m].max(-1).values.mean()), "max - mean": f3((qm[m].max(-1).values - qm[m].mean(-1)).mean()),
            "std over 10 cand.": f3(qm[m].std(-1).mean()), "P(q_m > 1)": f3((qm[m] > 1).float().mean()),
            "|Q1'-Q2'| at cand.": f3((qt[0] - qt[1])[m].abs().mean()),
            "y_single": f3(y_single.mean()), "y_mean10": f3(y_mean.mean()), "y_max (used)": f3(y_max.mean()),
            "Q(data) - y_max": f3((q_data.mean(0) - y_max).mean()), "Q(data) - y_single": f3((q_data.mean(0) - y_single).mean()),
            "terminal frac in batch": f3(b["done"].mean()),
        }

    # ---------- 二、保守项（与训练完全相同的候选生成与权重）
    with torch.no_grad():
        ab, abn = rep(b["a_base"]), rep(b["a_base_next"])
        a_cur, wc, _, ic = off.policy_candidates(ag, ag.pre_actor, rep(f), rep(s), ab)
        a_nxt, wn, _, inx = off.policy_candidates(ag, ag.pre_actor, rep(fn), rep(sn), abn)
        a_nxt = torch.cat((a_nxt[..., :k], ab[..., k:].clamp(-1, 1)), -1)
        raw_r = 2 * torch.rand_like(ab[..., :k]) - 1
        a_rand = torch.cat((ag.to_norm(raw_r), ab[..., k:].clamp(-1, 1)), -1)
    fK, sK = rep(f), rep(s)
    q_data_g = ag.critic(f, s, b["action"])
    qr = ag.critic(fK, sK, a_rand).view(2, B, K)
    qc = ag.critic(fK, sK, a_cur).view(2, B, K)
    qn = ag.critic(fK, sK, a_nxt).view(2, B, K)
    G = b["mc_return"].view(1, -1, 1)
    wr = torch.full((B, K), k * math.log(2))
    zr = qr + wr.unsqueeze(0)
    zc = torch.maximum(qc, G) + wc.view(B, K).float().unsqueeze(0)
    zn = torch.maximum(qn, G) + wn.view(B, K).float().unsqueeze(0)
    Z = torch.cat([zr, zc, zn], -1)
    lse = torch.logsumexp(Z, -1)
    R = (lse - q_data_g).mean(-1)
    with torch.no_grad():
        sm = torch.softmax(Z, -1)
        shift = torch.cat([torch.ones_like(qr), (qc > G).float(), (qn > G).float()], -1)
        fin = lambda t: t[torch.isfinite(t)]
        out["conservative"] = {
            "Q_rand": f3(qr.mean()), "Z_rand (Q+6ln2)": f3(zr.mean()),
            "Q_cur": f3(qc.mean()), "Z_cur finite mean": f3(fin(zc).mean()), "logw_cur finite mean": f3(fin(wc.float()).mean()),
            "Q_next": f3(qn.mean()), "Z_next finite mean": f3(fin(zn).mean()), "logw_next finite mean": f3(fin(wn.float()).mean()),
            "cur boundary (w=0) frac": f3((~ic).float().mean()), "next boundary frac": f3((~inx).float().mean()),
            "LSE": f3(lse.mean()), "Q(data)": f3(q_data_g.mean()), "R": f3(R.mean()),
            "softmax share random / cur / next": [f3(sm[..., :K].sum(-1).mean()), f3(sm[..., K:2 * K].sum(-1).mean()),
                                                  f3(sm[..., 2 * K:].sum(-1).mean())],
            "floor bind frac (Q<G)": f3(torch.cat([qc < G, qn < G], -1).float().mean()),
            "dR/dc (all Q +c)": f3(((sm * shift).sum(-1) - 1).mean()),
        }
    # 梯度：TD（y_max 固定）与 λR
    params = [p for p in ag.critic.parameters() if p.requires_grad]
    l_td = ((ag.critic(f, s, b["action"]) - y_max.unsqueeze(0)) ** 2).mean(-1).sum()
    g_td = torch.autograd.grad(l_td, params)
    l_r = cfg.calql_alpha * R.sum()
    g_r = torch.autograd.grad(l_r, params)
    v1 = torch.cat([x.flatten() for x in g_td]); v2 = torch.cat([x.flatten() for x in g_r])
    out["gradients"] = {"|grad TD|": f3(v1.norm()), "|grad lambda*R|": f3(v2.norm()),
                        "cos(TD, lambda*R)": f3(torch.dot(v1, v2) / (v1.norm() * v2.norm() + 1e-12)),
                        "dL_TD/dc": f3((2 * (q_data.detach() - y_max.unsqueeze(0))).mean() * 2),
                        "d(lambda R)/dc": f3(cfg.calql_alpha * 2 * out["conservative"]["dR/dc (all Q +c)"])}

    # ---------- 三、支持域
    with torch.no_grad():
        c = cfg.action_scale * (ag.act_hi - ag.act_lo) / 2                      # 原始空间每维残差半宽
        braw = ag.to_raw(b["a_base"][:, :k])
        lo = torch.maximum(braw - c, torch.tensor(-1.0)); hi = torch.minimum(braw + c, torch.tensor(1.0))
        frac = ((hi - lo).clamp(min=0) / 2.0)
        out["support"] = {"residual half-width c (raw)": [f3(x) for x in c],
                          "per-dim coverage of [-1,1] (mean)": [f3(x) for x in frac.mean(0)],
                          "6D volume fraction (mean)": float(frac.prod(-1).mean()),
                          "log volume fraction (mean)": f3(frac.prod(-1).log().mean()),
                          "random cand. inside policy support": f3(((raw_r >= rep(lo)) & (raw_r <= rep(hi))).all(-1).float().mean())}
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
