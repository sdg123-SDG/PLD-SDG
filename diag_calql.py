#!/usr/bin/env python3
"""诊断 Cal-QL 预训练中 Q 整体下移的来源（CPU，不训练、不改任何参数）。

用某个 Cal-QL 检查点，在一批离线转移上分别计算：
  1. TD 目标的分解：y_policy = r + γ(1−d)·min Q'(x⁺, ã⁺)（训练实际用的，ã⁺ 来自冻结的残差 Actor）
                    y_base   = r + γ(1−d)·min Q'(x⁺, a_b⁺)（下一步换成 π_b 实际的基础动作，残差为 0）
  2. 两项损失对"所有 Q 整体加一个常数 c"的方向导数：
        ∂L_TD/∂c = mean_i,j 2(Q_ij − y_j)          > 0 表示 TD 在把 Q 往下拉
        ∂(λR)/∂c = λ·mean_i,j (w_rand,ij − 1)      < 0 表示保守项在把 Q 往上推
     （下界生效的策略候选对 c 的导数为 0；w_rand 是随机候选在 LogMeanExp 里的 softmax 权重之和）
  3. 两项损失对 Critic 参数的梯度范数和夹角。
"""
import argparse, json, math, sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pld.agent import PLDAgent, td_target
from pld.buffer import ReplayBuffer
from pld.config import PLDConfig

NUM_VIEWS, STATE_DIM = 2, 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--net", choices=["pre", "online"], default="pre",
                    help="生成 TD 下一步动作和保守项候选的残差网络：pre = Cal-QL 临时残差 Actor（v6），online = 在线残差 Actor（v5）")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    run = Path(a.run)
    ck = torch.load(run / a.ckpt, map_location="cpu", weights_only=False)
    cfgd = dict(ck["cfg"]); cfgd["device"] = "cpu"
    cfg = PLDConfig(**cfgd)
    ag = PLDAgent(cfg, NUM_VIEWS, STATE_DIM)
    ag.load_state_dict(ck["model"], strict=(a.net == "pre")); ag.train()   # v5 检查点没有 pre_actor
    net = ag.pre_actor if a.net == "pre" else ag.actor
    bounds = (ag.act_lo.numpy(), ag.act_hi.numpy())
    buf = ReplayBuffer(cfg.buffer_capacity, NUM_VIEWS, cfg.rl_image_size, STATE_DIM, cfg.action_dim, act_bounds=bounds)
    buf.load_state_dict(dict(np.load(run / "offline_buffer.npz")))
    b = buf.sample(a.n, np.random.default_rng(0), "cpu")
    out = {"ckpt": a.ckpt, "net": a.net}

    with torch.no_grad():
        f, fn = ag.feats(b["images"]), ag.feats(b["next_images"])
        s, sn = b["state"], b["next_state"]
        a_pol, _, _ = ag.residual(fn, sn, b["a_base_next"], net=net)
        a_base_next = ag.constrain(b["a_base_next"][:, :cfg.residual_dims], b["a_base_next"][:, cfg.residual_dims:])
        qn_pol = ag.target_critic(fn, sn, a_pol).min(0).values
        qn_base = ag.target_critic(fn, sn, a_base_next).min(0).values
        y_pol = td_target(b["reward"], b["done"], qn_pol, cfg.discount)
        y_base = td_target(b["reward"], b["done"], qn_base, cfg.discount)
        q_data = ag.critic(f, s, b["action"])
    nd = b["done"] < 0.5
    out["Q_data"] = float(q_data.mean())
    out["y_policy(训练用)"] = float(y_pol.mean())
    out["y_base(下一步用 a_b)"] = float(y_base.mean())
    out["Q'(x+,a_pol) - Q'(x+,a_b) 非终止均值"] = float((qn_pol - qn_base)[nd].mean())
    out["MC 回报 G 均值"] = float(b["mc_return"].mean())

    # 方向导数：所有 Q 加常数 c
    out["dL_TD/dc"] = float((2 * (q_data - y_pol.unsqueeze(0))).mean())
    # 保守项：重算 Z 拿 softmax 权重
    K, B, k = cfg.calql_n_actions, a.n, cfg.residual_dims
    rep = lambda t: t.repeat_interleave(K, 0)
    with torch.no_grad():
        ab = rep(b["a_base"])
        a_cur, _, _ = ag.residual(rep(f), rep(s), ab, net=net)
        a_nxt, _, _ = ag.residual(rep(fn), rep(sn), rep(b["a_base_next"]), net=net)
        a_nxt = torch.cat([a_nxt[..., :k], ab[..., k:].clamp(-1, 1)], -1)
        a_rand = ag.constrain(torch.rand(B * K, k) * 2 - 1, ab[..., k:])
        fK, sK = rep(f), rep(s)
        qr = ag.critic(fK, sK, a_rand).view(-1, B, K)
        qc = ag.critic(fK, sK, a_cur).view(-1, B, K)
        qn = ag.critic(fK, sK, a_nxt).view(-1, B, K)
        g = b["mc_return"].view(1, -1, 1)
        z = torch.cat([qr, torch.maximum(qc, g), torch.maximum(qn, g)], -1)
        w = torch.softmax(z, -1)
        w_rand = w[..., :K].sum(-1)
        # 对 c 的导数：随机组随 c 平移；策略组只有 Q>G 的部分随 c 平移；减去 Q_data 项的 −1
        shift = torch.cat([torch.ones_like(qr), (qc > g).float(), (qn > g).float()], -1)
        dR_dc = (w * shift).sum(-1) - 1.0
    out["随机组 softmax 权重和"] = float(w_rand.mean())
    out["d(λR)/dc"] = float(cfg.calql_alpha * dR_dc.mean())
    out["Q_rand"] = float(qr.mean()); out["Q_policy"] = float(qc.mean())

    # 参数梯度：TD 与 λR 各自的梯度范数与夹角
    params = [p for p in ag.critic.parameters() if p.requires_grad]
    q = ag.critic(f, s, b["action"])
    l_td = ((q - y_pol.unsqueeze(0)) ** 2).mean(-1).mean()
    g_td = torch.autograd.grad(l_td, params, retain_graph=False)
    q = ag.critic(f, s, b["action"])
    reg, _ = ag.conservative_reg(f, fn, b, q, net=net)
    l_r = cfg.calql_alpha * reg.mean()
    g_r = torch.autograd.grad(l_r, params)
    v1 = torch.cat([x.flatten() for x in g_td]); v2 = torch.cat([x.flatten() for x in g_r])
    out["|grad TD|"] = float(v1.norm()); out["|grad λR|"] = float(v2.norm())
    out["cos(grad TD, grad λR)"] = float(torch.dot(v1, v2) / (v1.norm() * v2.norm() + 1e-12))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
