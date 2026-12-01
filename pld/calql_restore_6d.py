"""Cal-QL three-proposal importance correction, adapted to PLD 6D residuals.
Raw arm action reference measure: Lebesgue on (-1,1)^6.
Clipped samples have exact boundary mass (diagnostic), but zero importance
weight for this continuous integral. Policy proposal support remains local:
this restores the official per-proposal estimator, NOT full-domain unbiased IS.
Does not edit or run PLD-SDG; import functions into PLDAgent as described.
"""
import math
import torch
import torch.nn.functional as F


def _atanh_extended(t):
    inside = (t > -1) & (t < 1)
    safe = torch.where(inside, t, torch.zeros_like(t))
    a = torch.atanh(safe)
    return torch.where(t <= -1, -torch.inf,
                       torch.where(t >= 1, torch.inf, a))


def raw_action_logprob(mu, log_std, z, base_raw, scale_raw, preclip_raw=None):
    """Returns (log interior density formula, exact mixed logprob, interior mask).
    All inputs broadcast to (...,6). The first result is only valid on interior.
    Mixed measure per dimension: Lebesgue + unit atoms at -1 and +1.
    """
    mu, log_std, z, base_raw, scale_raw = [x.double() for x in
        (mu, log_std, z, base_raw, scale_raw)]
    if torch.any(scale_raw <= 0) or not torch.isfinite(scale_raw).all():
        raise ValueError('Invalid raw residual scale')
    std = log_std.exp()
    log_normal = -0.5*((z-mu)/std).square() - log_std - 0.5*math.log(2*math.pi)
    log_tanh_jac = 2*(math.log(2)-z-F.softplus(-2*z))
    log_density_dim = log_normal - log_tanh_jac - scale_raw.log()
    v = base_raw + scale_raw * z.tanh() if preclip_raw is None else preclip_raw.double()
    lower, upper = v <= -1, v >= 1
    z_lo = _atanh_extended((-1-base_raw)/scale_raw)
    z_hi = _atanh_extended((1-base_raw)/scale_raw)
    log_mass_lo = torch.special.log_ndtr((z_lo-mu)/std)
    log_mass_hi = torch.special.log_ndtr((mu-z_hi)/std)
    mixed = torch.where(lower, log_mass_lo,
                        torch.where(upper, log_mass_hi, log_density_dim))
    interior = ~(lower | upper).any(dim=-1)
    return log_density_dim.sum(-1), mixed.sum(-1), interior


@torch.no_grad()
def policy_candidates(agent, net, f, s, ab):
    """ab is the existing PLD normalized arm + raw gripper representation."""
    k = agent.cfg.residual_dims
    if k != 6 or ab.shape[-1] != 7:
        raise ValueError('Expected six arm dims and one unchanged gripper')
    mu_all, ls_all = net(f, s, ab)
    mu, log_std = mu_all[..., :k], ls_all[..., :k]
    z = mu + log_std.exp()*torch.randn_like(mu)
    u = z.tanh()
    xi = agent.cfg.action_scale
    arm = ab[..., :k] + xi*u
    v = agent.to_raw(arm)
    grip = ab[..., k:]
    if agent.cfg.gripper_residual:
        # v8 混合动作：夹爪按策略采样执行命令 ±1，其概率（对计数测度）乘进动作概率
        from . import gripper as G
        g_b = ab[..., k]
        g = G.sample_exec(g_b, mu_all[..., k], ls_all[..., k], agent.cfg.gripper_scale)
        lc, lo = G.log_probs(g_b, mu_all[..., k], ls_all[..., k], agent.cfg.gripper_scale)
        log_pg = torch.where(g > 0, lc, lo).double()
        grip = g.unsqueeze(-1)
    a = agent.constrain(arm, grip)
    c = xi*(agent.act_hi-agent.act_lo)/2
    b_raw = agent.to_raw(ab[..., :k])
    log_density, log_mixed, interior = raw_action_logprob(
        mu, log_std, z, b_raw, c, preclip_raw=v)
    if agent.cfg.gripper_residual:
        log_density, log_mixed = log_density + log_pg, log_mixed + log_pg
    # dLebesgue/d(mixed measure) = 0 on boundary faces.
    log_weight = torch.where(interior, -log_density, -torch.inf)
    return a, log_weight, log_mixed, interior


def calql_regularizer(q_rand, q_cur, q_next, q_data, mc_return,
                     logw_rand, logw_cur, logw_next, temp=1.0):
    """Q tensors (Nq,B,K), q_data (Nq,B); log weights (B,K)."""
    if temp <= 0:
        raise ValueError('Temperature must be positive')
    G = mc_return.reshape(1,-1,1)
    def corrected(q, w):
        return q + w.detach().to(q.dtype).unsqueeze(0)
    Z = torch.cat((corrected(q_rand, logw_rand),
                   corrected(torch.maximum(q_cur,G), logw_cur),
                   corrected(torch.maximum(q_next,G), logw_next)), -1)
    return (temp*torch.logsumexp(Z/temp, dim=-1)-q_data).mean(-1)


def conservative_reg(self, f, f_next, batch, q_data, net=None):
    """Drop-in PLDAgent.conservative_reg. Same callable in both phases."""
    net = self.actor if net is None else net
    K = self.cfg.calql_n_actions
    B = batch['reward'].shape[0]
    k = self.cfg.residual_dims
    if k != 6:
        raise ValueError('This implementation is for 6D arms')
    rep = lambda t: t.repeat_interleave(K,0)
    s, sn = batch['state'], batch['next_state']
    with torch.no_grad():
        ab = rep(batch['a_base'])
        ab_next = rep(batch['a_base_next'])
        a_cur, wc, _, ic = policy_candidates(self, net, rep(f), rep(s), ab)
        a_next, wn, _, inext = policy_candidates(self, net, rep(f_next), rep(sn), ab_next)
        # All Q evaluations at current state, with current gripper, as in PLD-SDG.
        # Terminal ab_next=0 is the repository's explicit placeholder proposal.
        # v8 夹爪混合残差：夹爪也是策略的一部分，下一策略候选保留它自己采样的夹爪（权重已含其概率）
        if not self.cfg.gripper_residual:
            a_next = torch.cat((a_next[..., :k], ab[..., k:].clamp(-1,1)), -1)
        # Uniform over the entire feasible RAW arm domain, not q01/q99 box.
        raw_r = 2*torch.rand_like(ab[..., :k])-1
        if self.cfg.gripper_residual:   # 夹爪 {−1,+1} 等概率：参考测度 = 6 维 Lebesgue × 计数，均匀密度 2^-6 · 1/2
            g_r = torch.randint(0, 2, ab[..., k:].shape, device=f.device).to(ab.dtype)*2-1
            a_rand = torch.cat((self.to_norm(raw_r), g_r), -1)
            wr = torch.full((B,K), (k+1)*math.log(2), device=f.device, dtype=f.dtype)
        else:
            a_rand = torch.cat((self.to_norm(raw_r), ab[..., k:].clamp(-1,1)), -1)
            wr = torch.full((B,K), k*math.log(2), device=f.device, dtype=f.dtype)
    fK,sK = rep(f),rep(s)
    qr = self.critic(fK,sK,a_rand).reshape(-1,B,K)
    qc = self.critic(fK,sK,a_cur).reshape(-1,B,K)
    qn = self.critic(fK,sK,a_next).reshape(-1,B,K)
    reg = calql_regularizer(qr,qc,qn,q_data,batch['mc_return'],
                            wr,wc.reshape(B,K),wn.reshape(B,K),self.cfg.calql_temp)
    G = batch['mc_return'].reshape(1,-1,1)
    info = {'q_rand': float(qr.detach().mean()),
            'q_policy': float(qc.detach().mean()),
            'q_policy_next': float(qn.detach().mean()),
            'floor_bind_frac': float(torch.cat((qc<G,qn<G),-1).float().mean()),
            'cql_cur_boundary_frac': float((~ic).float().mean()),
            'cql_next_boundary_frac': float((~inext).float().mean())}
    return reg,info


@torch.no_grad()
def pretrain_target(self, f_next, batch):
    """Original Cal-QL default max target backup; PLD online OTF unaffected.
    cfg.calql_max_target_backup=False -> single-candidate backup (our variant, experiment B)."""
    K = self.cfg.calql_n_actions if getattr(self.cfg, "calql_max_target_backup", True) else 1
    B = batch['reward'].shape[0]
    rep = lambda t: t.repeat_interleave(K,0)
    a,_,_ = self.residual(rep(f_next),rep(batch['next_state']),
                         rep(batch['a_base_next']),net=self.pre_actor)
    q = self.target_critic(rep(f_next),rep(batch['next_state']),a)
    q_next = q.min(0).values.reshape(B,K).max(-1).values
    return batch['reward'] + self.cfg.reward_bias + self.cfg.discount*(1-batch['done'])*q_next


def init_pretrain_optimizers(self):
    """Official generic Cal-QL Adam defaults for pretraining only.
    Call at the end of PLDAgent.__init__; leave online optimizers intact.
    """
    if any(p.requires_grad for p in self.vision.parameters()):
        raise ValueError('This pretrain step requires the current frozen vision backbone')
    self.pre_critic_opt = torch.optim.Adam(self.critic.parameters(), lr=3e-4)
    self.pre_actor_opt = torch.optim.Adam(self.pre_actor.parameters(), lr=1e-4)
    self.pre_alpha_opt = torch.optim.Adam([self.pre_log_alpha], lr=1e-4)
    if self.cfg.gripper_residual:
        self.pre_alpha_g_opt = torch.optim.Adam([self.pre_log_alpha_g], lr=1e-4)


def _grad_norm(params):
    vals = [p.grad.detach().norm().square() for p in params if p.grad is not None]
    return float(torch.stack(vals).sum().sqrt()) if vals else 0.0


def calql_step(self, batch, diag=False):
    """Source-style pretraining: compute all gradients at the same parameters,
    separate Adam updates, then Polyak. No extra clipping/weight decay.
    The pre-policy's entropy is in its own tanh output coordinate (u), whereas
    importance correction is in the raw executed arm coordinate.
    """
    cfg = self.cfg
    if cfg.entropy_space != 'u' or cfg.residual_dims != 6:
        raise ValueError('Expected a six-dimensional tanh pre-policy')
    with torch.no_grad():
        f = self.feats(batch['images'])
        fn = self.feats(batch['next_images'])
    s = batch['state']
    y = pretrain_target(self, fn, batch)
    q = self.critic(f,s,batch['action'])
    td = (q-y.unsqueeze(0)).square().mean(-1)
    reg, st = conservative_reg(self,f,fn,batch,q,net=self.pre_actor)
    qloss = td + cfg.calql_alpha*reg
    alpha = self.pre_log_alpha.exp()
    grip = cfg.gripper_residual
    alpha_g = self.pre_log_alpha_g.exp() if grip else None
    # 与在线相同的残差 Actor 目标（夹爪混合残差时为 p_c·Q(关)+p_o·Q(开) 与 Bernoulli 熵）；Critic 固定
    pi_loss, logp_u, H_g, u, pinfo = self.policy_objective(
        f, s, batch['a_base'], self.pre_actor, alpha.detach(), None if alpha_g is None else alpha_g.detach())
    qpi = torch.tensor(pinfo['actor_q'])
    # Generic official main entrypoint sets target entropy to minus action dim.
    target_entropy = -float(cfg.residual_dims)
    alpha_loss = -(self.pre_log_alpha*(logp_u.detach()+target_entropy)).mean()
    opts = (self.pre_critic_opt,self.pre_actor_opt,self.pre_alpha_opt)
    if grip:   # 夹爪温度（与在线同形式）：α_g·sg(H_g − H̄_g)
        alpha_loss = alpha_loss + alpha_g*(H_g.detach().mean()-cfg.gripper_target_entropy)
        opts = opts + (self.pre_alpha_g_opt,)
    for opt in opts:
        opt.zero_grad(set_to_none=True)
    # Original independent Q optimizer gradients: do not divide by num_q.
    (qloss.sum()+pi_loss+alpha_loss).backward()
    qgn = _grad_norm(self.critic.parameters())
    pgn = _grad_norm(self.pre_actor.parameters())
    for opt in opts:
        opt.step()
    with torch.no_grad():
        for pt,p in zip(self.target_critic.parameters(), self.critic.parameters()):
            pt.mul_(1-cfg.tau).add_(p,alpha=cfg.tau)
    info = {'calql_loss':float(qloss.detach().mean()), 'calql_td':float(td.detach().mean()),
            'calql_reg':float(reg.detach().mean()), 'calql_q_data':float(q.detach().mean()),
            'y_mean':float(y.mean()), 'mc_return_mean':float(batch['mc_return'].mean()),
            'calql_grad_norm':qgn, 'pre_actor_grad_norm':pgn,
            'pre_actor_loss':float(pi_loss.detach()), 'pre_actor_q':float(qpi.detach().mean()),
            'pre_entropy':float(-logp_u.detach().mean()), 'pre_alpha':float(self.pre_log_alpha.exp().detach()),
            'pre_clip_frac':self.clip_frac(batch['a_base'],u.detach()), **st,
            **({'pre_alpha_g':float(alpha_g.detach()), 'pre_grip_entropy':pinfo['grip_entropy'],
                'pre_grip_flip_prob':pinfo['grip_flip_prob']} if grip else {})}
    if diag:
        info['dq_da_norm'] = self.action_grad_norm(f,s,batch['action'])
    return info
