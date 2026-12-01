"""PLD 第一阶段的学习器：Cal-QL 预训练 Critic + 在线 Residual SAC。

记号与《技术流程（修订版）》一致：
  ā   buffer 里实际执行过的完整动作（batch["action"]）
  ã⁺  当前组合策略在下一状态生成的新动作 = clip(a_b⁺ + ξ·tanh(z⁺))
  ã   当前组合策略在当前状态生成的新动作 = clip(a_b + ξ·tanh(z))
  a_b / a_b⁺ 采集时缓存的基础动作（batch["a_base"] / batch["a_base_next"]）
"""
from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .networks import CriticEnsemble, GaussianHead, SharedVision, feat_hw_for, tanh_gaussian_sample


def polyak_update(target: nn.Module, online: nn.Module, tau: float):
    """ψ' ← (1−τ)ψ' + τψ"""
    with torch.no_grad():
        for pt, p in zip(target.parameters(), online.parameters()):
            pt.mul_(1.0 - tau).add_(p, alpha=tau)


def td_target(reward, done, q_next_min, discount: float, reward_bias: float = 0.0):
    """y = (r + bias) + γ(1−d)·min_i Q'_i(x⁺, ã⁺)   （PLD 式 (2)，不含熵项）"""
    return reward + reward_bias + discount * (1.0 - done) * q_next_min


def calql_regularizer(q_rand, q_cur, q_next, q_data, mc_return):
    """Cal-QL 保守正则（v5：有限候选、无重要性采样修正、LogMeanExp）。

    q_rand/q_cur/q_next: (num_q, B, K)  在当前状态 x 上对三组候选动作的 Q
    q_data: (num_q, B)                  历史动作 Q(x, ā)
    mc_return: (B,)                     校准下界 G（离线 = MC 回报，在线 = 0）
    Z = [Q(x,a^R), max(Q(x,ã),G), max(Q(x,ã⁺),G)]，R_i = mean_B[ log( (1/3K)·Σ exp Z ) − Q_i(x, ā) ]
    返回每个 Critic 的正则 (num_q,)。
    """
    bound = mc_return.view(1, -1, 1)
    z = torch.cat([q_rand, torch.maximum(q_cur, bound), torch.maximum(q_next, bound)], dim=-1)
    lme = torch.logsumexp(z, dim=-1) - math.log(z.shape[-1])
    return (lme - q_data).mean(-1)


class PLDAgent(nn.Module):
    def __init__(self, cfg, num_views: int, state_dim: int):
        super().__init__()
        self.cfg = cfg
        D = cfg.action_dim
        hw = feat_hw_for(cfg.rl_image_size)
        self.vision = SharedVision(cfg.resnet_weights, cfg.freeze_encoder)
        self.critic = CriticEnsemble(num_views, hw, state_dim, D, cfg)
        self.target_critic = copy.deepcopy(self.critic).requires_grad_(False)
        # 在线残差 Actor π_δ(·|x, a_b)：输入完整 a_b（D 维），只输出前 residual_dims 维的残差。
        # Cal-QL 期间不参与、不更新；预训练结束后保持随机初始化进入在线阶段（PLD Algorithm 1）。
        # gripper_residual=True 时再多输出 1 维夹爪 z_g（见 pld/gripper.py）
        self.actor = GaussianHead(num_views, hw, state_dim, cfg.policy_dims(), D, cfg)
        self.log_alpha = nn.Parameter(torch.tensor(math.log(cfg.init_temperature)))
        # Cal-QL 用的临时残差 Actor π_pre,δ（与在线残差 Actor 同结构、另一套参数）及其温度；只在 Cal-QL 期间更新和使用
        self.pre_actor = GaussianHead(num_views, hw, state_dim, cfg.policy_dims(), D, cfg)
        self.pre_log_alpha = nn.Parameter(torch.tensor(math.log(cfg.init_temperature)))
        if cfg.gripper_residual:
            if cfg.calql_impl != "official" or cfg.residual_dims != 6 or D != 7:
                raise ValueError("gripper_residual 只支持 calql_impl=official、6 维机械臂 + 1 维夹爪")
            for net in (self.actor, self.pre_actor):   # 夹爪维：μ_g 初值 0、log σ_g 初值 gripper_init_log_std（权重行置 0，仍可训练）
                with torch.no_grad():
                    net.mu.weight[-1].zero_(); net.mu.bias[-1].zero_()
                    net.log_std.weight[-1].zero_(); net.log_std.bias[-1].fill_(cfg.gripper_init_log_std)
            self.log_alpha_g = nn.Parameter(torch.tensor(math.log(cfg.gripper_init_temperature)))
            self.pre_log_alpha_g = nn.Parameter(torch.tensor(math.log(cfg.gripper_init_temperature)))
        # 前 k 维的归一化统计（π_b 训练数据的 q01 / q99），见 pld/action_space.py
        from .action_space import load_action_bounds
        lo, hi = load_action_bounds(cfg)
        self.register_buffer("act_lo", torch.as_tensor(lo))
        self.register_buffer("act_hi", torch.as_tensor(hi))

        vis = [p for p in self.vision.parameters() if p.requires_grad]
        mk = lambda ps: torch.optim.AdamW(ps, lr=cfg.lr, weight_decay=cfg.weight_decay)
        self.critic_opt = mk(list(self.critic.parameters()) + vis)
        self.actor_opt = mk(self.actor.parameters())
        self.alpha_opt = torch.optim.AdamW([self.log_alpha], lr=cfg.lr, weight_decay=0.0)
        self.pre_actor_opt = mk(self.pre_actor.parameters())
        self.pre_alpha_opt = torch.optim.AdamW([self.pre_log_alpha], lr=cfg.lr, weight_decay=0.0)
        if cfg.gripper_residual:
            self.alpha_g_opt = torch.optim.AdamW([self.log_alpha_g], lr=cfg.lr, weight_decay=0.0)
        if cfg.calql_impl == "official":   # 预训练用 Cal-QL 官方通用设置的独立 Adam；在线优化器（AdamW）不受影响
            from .calql_restore_6d import init_pretrain_optimizers
            init_pretrain_optimizers(self)
        elif cfg.calql_impl != "v6":
            raise ValueError(f"未知 calql_impl: {cfg.calql_impl}")

    # ------------------------------------------------------------------ 工具
    @property
    def alpha(self):
        return self.log_alpha.exp()

    def feats(self, images):
        return self.vision(images)

    # 动作空间：存储空间 S = [前 k 维归一化值, 夹爪原始值]
    def to_norm(self, raw_arm):
        return 2.0 * (raw_arm - self.act_lo) / (self.act_hi - self.act_lo) - 1.0

    def to_raw(self, norm_arm):
        return (norm_arm + 1.0) / 2.0 * (self.act_hi - self.act_lo) + self.act_lo

    def constrain(self, arm_norm, grip):
        """与实际执行一致的动作约束：反归一化 → clip 到环境边界 [−1,1] → 再归一化；夹爪 clip 到 [−1,1]。返回 S 空间动作。"""
        raw = self.to_raw(arm_norm).clamp(-1.0, 1.0)
        return torch.cat([self.to_norm(raw), grip.clamp(-1.0, 1.0)], -1)

    @property
    def alpha_g(self):
        return self.log_alpha_g.exp()

    def residual(self, feats, state, a_base, deterministic=False, net=None, return_grip=False):
        """a_base 为 S 空间基础动作。返回 (ã ∈ S, u, log π)：
        ã = constrain(a_b^{1:k} + ξ·tanh(z), a_b^{k+1:})；log π 按 entropy_space 定义（默认 u 空间），只含机械臂 k 维。
        gripper_residual=True 时 ã 的夹爪为按策略采样的执行命令 ±1（pld/gripper.py）；
        return_grip=True 时再返回 (log p_close, log p_open)（对策略参数可微），否则不返回。
        net：用哪个残差网络，默认在线残差 Actor；Cal-QL 里传 self.pre_actor。"""
        from . import gripper as G
        cfg = self.cfg
        mu, log_std = (net or self.actor)(feats, state, a_base)
        log_scale = math.log(cfg.action_scale) if cfg.entropy_space == "residual" else 0.0
        k = cfg.residual_dims
        u, logp = tanh_gaussian_sample(mu[..., :k], log_std[..., :k], deterministic, log_scale)
        if not cfg.gripper_residual:
            a = self.constrain(a_base[..., :k] + cfg.action_scale * u, a_base[..., k:])
            return (a, u, logp, None) if return_grip else (a, u, logp)
        g_b = a_base[..., k]
        g = G.sample_exec(g_b, mu[..., k], log_std[..., k], cfg.gripper_scale, deterministic)
        a = self.constrain(a_base[..., :k] + cfg.action_scale * u, g.unsqueeze(-1))
        if return_grip:
            return a, u, logp, G.log_probs(g_b, mu[..., k], log_std[..., k], cfg.gripper_scale)
        return a, u, logp

    @torch.no_grad()
    def clip_frac(self, a_base, u):
        """前 k 维里被环境边界 [−1,1] 截断的比例（被截断的维对 Actor 没有梯度）。"""
        k = self.cfg.residual_dims
        raw = self.to_raw(a_base[..., :k] + self.cfg.action_scale * u)
        return float((raw.abs() > 1.0).float().mean())

    def _step(self, opt, loss, params):
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, self.cfg.grad_clip_norm)
        opt.step()
        return float(gn)

    @torch.no_grad()
    def act(self, images, state, a_base, deterministic=False):
        """采集时调用：images (V,H,W,3) uint8 numpy；a_base 为 π_b 输出的原始动作；返回实际执行的原始动作（numpy）。"""
        dev = self.log_alpha.device
        k = self.cfg.residual_dims
        im = torch.as_tensor(images, device=dev).unsqueeze(0)
        st = torch.as_tensor(state, device=dev, dtype=torch.float32).unsqueeze(0)
        ab = torch.as_tensor(a_base, device=dev, dtype=torch.float32).unsqueeze(0)
        ab_s = torch.cat([self.to_norm(ab[..., :k]), ab[..., k:]], -1)
        a_s, _, _ = self.residual(self.feats(im), st, ab_s, deterministic)
        a_raw = torch.cat([self.to_raw(a_s[..., :k]), a_s[..., k:]], -1)
        return a_raw[0].cpu().numpy()

    # ------------------------------------------------------------------ 在线：Critic（Step 7）
    def critic_loss(self, batch):
        cfg = self.cfg
        f, f_next = self.feats(batch["images"]), self.feats(batch["next_images"])
        with torch.no_grad():
            # ã⁺：下一状态的基础动作（缓存）+ 当前残差 Actor 的新残差；OTF 时采 M 个取 max
            M = cfg.otf_ratio
            B = batch["reward"].shape[0]
            rep = lambda t: t.repeat_interleave(M, 0)
            a_next, _, logp_next = self.residual(rep(f_next), rep(batch["next_state"]), rep(batch["a_base_next"]))
            q_next = self.target_critic(rep(f_next), rep(batch["next_state"]), a_next)   # (num_q, B·M)
            q_next_min = q_next.min(0).values
            if cfg.backup_entropy:
                q_next_min = q_next_min - self.alpha * logp_next
            q_next_min = q_next_min.view(B, M).max(-1).values                             # max_m min_i
            y = td_target(batch["reward"], batch["done"], q_next_min, cfg.discount, cfg.reward_bias)
        q = self.critic(f, batch["state"], batch["action"])                               # Q_i(x, ā)
        td = ((q - y.unsqueeze(0)) ** 2).mean(-1)                                         # (num_q,) 每个 Critic 的 TD MSE
        info = {"q_mean": float(q.mean()), "y_mean": float(y.mean()), "td_loss": float(td.mean())}
        if "is_online" in batch:   # 离线 / 在线两部分分开统计
            with torch.no_grad():
                qd = q.detach()
                for tag, m in (("off", batch["is_online"] < 0.5), ("on", batch["is_online"] > 0.5)):
                    if bool(m.any()):
                        info.update({f"q_{tag}": float(qd[:, m].mean()), f"y_{tag}": float(y[m].mean()),
                                     f"td_{tag}": float(((qd[:, m] - y[m].unsqueeze(0)) ** 2).mean()),
                                     f"q1q2_{tag}": float((qd[0, m] - qd[-1, m]).abs().mean()),
                                     f"mc_{tag}": float(batch["mc_return"][m].mean()), f"n_{tag}": int(m.sum())})
        if cfg.online_calql_alpha > 0:
            # 在线也保留 Cal-QL 保守项：L_Q = mean_i(L_TD,i + λ·R_i)；在线样本的校准值 G=0（buffer 里在线 mc_return 记 0）
            reg, st = self.conservative_reg(f, f_next, batch, q)
            loss = (td + cfg.online_calql_alpha * reg).mean()
            info["calql_reg"] = float(reg.mean())
            info.update(st)
        else:
            loss = td.mean()
        info["critic_loss"] = float(loss)
        return loss, info

    def update_critic(self, batch):
        loss, info = self.critic_loss(batch)
        info["critic_grad_norm"] = self._step(self.critic_opt, loss, self.critic.parameters())
        polyak_update(self.target_critic, self.critic, self.cfg.tau)
        return info

    # ------------------------------------------------------------------ 在线：Actor + 温度（Step 8）
    def policy_objective(self, f, s, a_base, net, alpha, alpha_g=None):
        """残差 Actor 的 SAC 目标（Critic 参数固定，对动作的梯度保留）。返回 (loss, log π_arm, H_g 或 None, u, info)。
        6 维：L = mean[α·log π − agg_i Q_i(x, ã)]
        夹爪混合残差：L = mean[α·log π_arm − α_g·H(p) − (p_c·Q(x,[ã_arm,+1]) + p_o·Q(x,[ã_arm,−1]))]，
          Q 都先对两个 Critic 取 agg（默认 min），p_c/p_o 为精确越阈概率，H 为 Bernoulli 熵。"""
        from . import gripper as G
        cfg = self.cfg
        agg = (lambda q: q.min(0).values) if cfg.actor_q_agg == "min" else (lambda q: q.mean(0))
        a, u, logp, grip = self.residual(f, s, a_base, net=net, return_grip=True)
        self.critic.requires_grad_(False)
        try:
            if grip is None:
                q = agg(self.critic(f, s, a))
                return (alpha * logp - q).mean(), logp, None, u, {"actor_q": float(q.mean())}
            k = cfg.residual_dims
            arm = a[..., :k]
            q_close = agg(self.critic(f, s, torch.cat([arm, torch.full_like(arm[..., :1], G.CLOSE)], -1)))
            q_open = agg(self.critic(f, s, torch.cat([arm, torch.full_like(arm[..., :1], G.OPEN)], -1)))
        finally:
            self.critic.requires_grad_(True)
        lc, lo = grip
        H = G.bernoulli_entropy(lc, lo)
        q = lc.exp() * q_close + lo.exp() * q_open
        loss = (alpha * logp - alpha_g * H - q).mean()
        with torch.no_grad():
            info = {"actor_q": float(q.mean()), "grip_entropy": float(H.mean()),
                    "grip_p_close": float(lc.exp().mean()),
                    "grip_flip_prob": float(G.flip_prob(a_base[..., k], lc, lo).mean()),
                    "grip_q_close_minus_open": float((q_close - q_open).mean())}
        return loss, logp, H, u, info

    def actor_loss(self, batch):
        with torch.no_grad():
            f = self.feats(batch["images"])
        alpha_g = self.alpha_g.detach() if self.cfg.gripper_residual else None
        loss, logp, H, u, info = self.policy_objective(f, batch["state"], batch["a_base"], None, self.alpha.detach(), alpha_g)
        entropy = -logp.detach().mean()
        info.update({"actor_loss": float(loss), "entropy": float(entropy), "clip_frac": self.clip_frac(batch["a_base"], u)})
        return loss, entropy, (None if H is None else H.detach().mean()), info

    def update_actor(self, batch):
        loss, entropy, grip_entropy, info = self.actor_loss(batch)
        info["actor_grad_norm"] = self._step(self.actor_opt, loss, self.actor.parameters())
        # 温度：L_α = α · sg(Ĥ − H_target)
        alpha_loss = self.alpha * (entropy - self.cfg.resolved_target_entropy())
        self.alpha_opt.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_opt.step()
        info["alpha"] = float(self.alpha)
        if grip_entropy is not None:   # 夹爪温度：L_αg = α_g · sg(H_g − H̄_g)
            ag_loss = self.alpha_g * (grip_entropy - self.cfg.gripper_target_entropy)
            self.alpha_g_opt.zero_grad(set_to_none=True)
            ag_loss.backward()
            self.alpha_g_opt.step()
            info["alpha_g"] = float(self.alpha_g)
        return info

    def learner_iteration(self, sample_fn):
        """一次 learner 迭代：Critic 更新 critic_actor_ratio 次（每次新 batch），Actor+温度 1 次。"""
        crit = [self.update_critic(sample_fn()) for _ in range(self.cfg.critic_actor_ratio)]
        info = {k: sum(c[k] for c in crit if k in c) / sum(k in c for c in crit) for k in set().union(*crit)}  # 各次 Critic 更新取平均
        info.update(self.update_actor(sample_fn()))
        return info

    # ------------------------------------------------------------------ Cal-QL 保守项（预训练与在线共用）
    def conservative_reg(self, f, f_next, batch, q_data, net=None):
        if self.cfg.calql_impl == "official":
            from . import calql_restore_6d
            return calql_restore_6d.conservative_reg(self, f, f_next, batch, q_data, net=net)
        return self._conservative_reg_v6(f, f_next, batch, q_data, net)

    def _conservative_reg_v6(self, f, f_next, batch, q_data, net=None):
        """Cal-QL 保守正则（v5），三组候选各 K 个，都在当前状态 x 上评估，候选生成不回传梯度：
          随机：   前 k 维 ~ U([−1,1]^k)（归一化空间），夹爪 = 当前 a_b
          当前策略：ã  = constrain(a_b^{1:k} + ξ·tanh(z)),   z ~ π(·|x,  a_b)
          下一策略：ã⁺ = constrain(a_b⁺^{1:k} + ξ·tanh(z⁺)), z⁺ ~ π(·|x⁺, a_b⁺)，夹爪固定为当前 a_b
        π = net（Cal-QL 预训练时为临时残差 Actor π_pre,δ；在线阶段为在线残差 Actor π_δ）
        所有候选都经过与实际执行相同的 constrain。返回 (每个 Critic 的正则 (num_q,), 统计量)。"""
        cfg = self.cfg
        k, K, B = cfg.residual_dims, cfg.calql_n_actions, batch["reward"].shape[0]
        s, s_next = batch["state"], batch["next_state"]
        rep = lambda t: t.repeat_interleave(K, 0)
        with torch.no_grad():
            ab = rep(batch["a_base"])
            a_cur, _, _ = self.residual(rep(f), rep(s), ab, net=net)
            a_nxt, _, _ = self.residual(rep(f_next), rep(s_next), rep(batch["a_base_next"]), net=net)
            a_nxt = torch.cat([a_nxt[..., :k], ab[..., k:].clamp(-1.0, 1.0)], -1)
            a_rand = self.constrain(torch.rand(B * K, k, device=f.device) * 2 - 1, ab[..., k:])
        fK, sK = rep(f), rep(s)
        qr = self.critic(fK, sK, a_rand).view(-1, B, K)
        qc = self.critic(fK, sK, a_cur).view(-1, B, K)
        qn = self.critic(fK, sK, a_nxt).view(-1, B, K)
        reg = calql_regularizer(qr, qc, qn, q_data, batch["mc_return"])
        g = batch["mc_return"].view(1, -1, 1)
        st = {"q_rand": float(qr.mean()), "q_policy": float(qc.mean()), "q_policy_next": float(qn.mean()),
              "floor_bind_frac": float(torch.cat([qc < g, qn < g], -1).float().mean())}
        return reg, st

    def action_grad_norm(self, f, s, a):
        """‖∂ min_i Q_i(x, a)/∂a^{1:k}‖ 在给定动作处的平均值（诊断用，不更新任何参数）。"""
        k = self.cfg.residual_dims
        a = a.detach().clone().requires_grad_(True)
        q = self.critic(f.detach(), s, a).min(0).values.sum()
        (g,) = torch.autograd.grad(q, a)
        return float(g[..., :k].norm(dim=-1).mean())

    # ------------------------------------------------------------------ Cal-QL 预训练（Step 3）
    def calql_step(self, batch, diag: bool = False):
        if self.cfg.calql_impl == "official":
            from . import calql_restore_6d
            return calql_restore_6d.calql_step(self, batch, diag)
        return self._calql_step_v6(batch, diag)

    def _calql_step_v6(self, batch, diag: bool = False):
        """标准 Cal-QL（Actor-Critic）：
          ① Critic（+可训练视觉层）：TD + λ·R，TD 的下一步动作和保守项的策略候选都由临时残差 Actor π_pre,δ 生成；Polyak
          ② π_pre,δ：SAC 损失 α_pre·log π − min_i Q_i(x, ã)（Critic 固定）
          ③ 预训练温度 α_pre：α_pre·sg(Ĥ − H̄)
        在线残差 Actor 与在线温度在这里都不参与、不更新。"""
        cfg = self.cfg
        f, f_next = self.feats(batch["images"]), self.feats(batch["next_images"])
        s, s_next = batch["state"], batch["next_state"]
        with torch.no_grad():   # TD：y = r + γ(1−d)·min_i Q'_i(x⁺, ã⁺)
            a_n, _, _ = self.residual(f_next, s_next, batch["a_base_next"], net=self.pre_actor)
            q_n = self.target_critic(f_next, s_next, a_n).min(0).values
            y = td_target(batch["reward"], batch["done"], q_n, cfg.discount, cfg.reward_bias)
        q_data = self.critic(f, s, batch["action"])                                      # (num_q, B)
        td = ((q_data - y.unsqueeze(0)) ** 2).mean(-1)                                    # (num_q,)
        reg, st = self.conservative_reg(f, f_next, batch, q_data, net=self.pre_actor)
        loss = (td + cfg.calql_alpha * reg).mean()                                         # ½Σ_i(...)
        gn = self._step(self.critic_opt, loss, self.critic.parameters())
        polyak_update(self.target_critic, self.critic, cfg.tau)
        info = {"calql_loss": float(loss), "calql_td": float(td.mean()), "calql_reg": float(reg.mean()),
                "calql_q_data": float(q_data.mean()), "y_mean": float(y.mean()),
                "mc_return_mean": float(batch["mc_return"].mean()), "calql_grad_norm": gn, **st}
        # ② 临时残差 Actor 的 SAC 更新（Critic 参数固定，对动作的梯度保留）
        fd = f.detach()
        a_pi, u_pi, logp = self.residual(fd, s, batch["a_base"], net=self.pre_actor)
        self.critic.requires_grad_(False)
        try:
            q_pi = self.critic(fd, s, a_pi).min(0).values
        finally:
            self.critic.requires_grad_(True)
        pa = self.pre_log_alpha.exp()
        pre_loss = (pa.detach() * logp - q_pi).mean()
        info["pre_actor_grad_norm"] = self._step(self.pre_actor_opt, pre_loss, self.pre_actor.parameters())
        # ③ 预训练温度
        ent = -logp.detach().mean()
        pa_loss = pa * (ent - cfg.resolved_target_entropy())
        self.pre_alpha_opt.zero_grad(set_to_none=True)
        pa_loss.backward()
        self.pre_alpha_opt.step()
        info.update({"pre_actor_loss": float(pre_loss), "pre_actor_q": float(q_pi.mean()), "pre_entropy": float(ent),
                     "pre_alpha": float(self.pre_log_alpha.exp()), "pre_clip_frac": self.clip_frac(batch["a_base"], u_pi)})
        if diag:
            info["dq_da_norm"] = self.action_grad_norm(f, s, batch["action"])
        return info

    # ------------------------------------------------------------------ 存取
    def save(self, path: str, extra: dict | None = None):
        torch.save({"model": self.state_dict(), "critic_opt": self.critic_opt.state_dict(),
                    "actor_opt": self.actor_opt.state_dict(), "alpha_opt": self.alpha_opt.state_dict(),
                    "pre_actor_opt": self.pre_actor_opt.state_dict(), "pre_alpha_opt": self.pre_alpha_opt.state_dict(),
                    **{k: getattr(self, k).state_dict() for k in ("pre_critic_opt", "alpha_g_opt", "pre_alpha_g_opt")
                       if hasattr(self, k)},
                    "cfg": self.cfg.to_dict(), "extra": extra or {}}, path)

    def load(self, path: str, strict: bool = True):
        ck = torch.load(path, map_location=self.log_alpha.device, weights_only=False)
        self.load_state_dict(ck["model"], strict=strict)
        for k in ("critic_opt", "actor_opt", "alpha_opt", "pre_actor_opt", "pre_alpha_opt", "pre_critic_opt",
                  "alpha_g_opt", "pre_alpha_g_opt"):
            if k in ck and hasattr(self, k):
                getattr(self, k).load_state_dict(ck[k])
        return ck.get("extra", {})
