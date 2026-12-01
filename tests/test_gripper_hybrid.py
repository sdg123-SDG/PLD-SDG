"""v8 夹爪混合残差测试（CPU）：越阈概率、四种开合情况、Actor / Critic 梯度、Cal-QL 混合概率、Warmup 补齐采样。"""
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pld import gripper as G  # noqa: E402
from pld import calql_restore_6d as off  # noqa: E402
from pld.agent import PLDAgent  # noqa: E402
from pld.buffer import ReplayBuffer, mixed_batch  # noqa: E402
from pld.config import PLDConfig  # noqa: E402

S = 64


def _cfg(**kw):
    return PLDConfig(device="cpu", rl_image_size=S, batch_size=8, calql_n_actions=3, resnet_weights=None,
                     action_norm="none", gripper_residual=True, **kw)


def _episode(T, grip_base, grip_exec, seed=0, success=True):
    rng = np.random.default_rng(seed)
    r = np.zeros(T, np.float32); d = np.zeros(T, np.float32)
    if success:
        r[-1] = d[-1] = 1
    ab = rng.uniform(-0.5, 0.5, (T, 7)).astype(np.float32); ab[:, 6] = grip_base
    ac = ab.copy(); ac[:, 6] = grip_exec
    abn = rng.uniform(-0.5, 0.5, (T, 7)).astype(np.float32); abn[:, 6] = grip_base
    return {"images": rng.integers(0, 255, (T + 1, 2, S, S, 3), dtype=np.uint8),
            "states": rng.normal(size=(T + 1, 8)).astype(np.float32),
            "a_base": ab, "action": ac, "a_base_next": abn, "reward": r, "done": d}


def _set_grip(agent, mu, log_std=-1.0, net=None):
    net = net or agent.actor
    with torch.no_grad():
        net.mu.weight[-1].zero_(); net.mu.bias[-1].fill_(mu)
        net.log_std.weight[-1].zero_(); net.log_std.bias[-1].fill_(log_std)


def _obs(agent, n, g_b):
    torch.manual_seed(0)
    f = agent.feats(torch.randint(0, 255, (n, 2, S, S, 3), dtype=torch.uint8))
    s = torch.randn(n, 8)
    ab = torch.zeros(n, 7); ab[:, 6] = g_b
    return f, s, ab


def test_close_prob_matches_monte_carlo():
    torch.manual_seed(0)
    xi = 1.2
    for g_b, mu, ls in [(1.0, 0.0, 0.0), (1.0, -1.5, -0.5), (-1.0, 1.3, -0.3), (-1.06, 0.2, 0.4), (0.3, -0.1, 0.0)]:
        gb, m, l = torch.tensor(g_b), torch.tensor(mu), torch.tensor(ls)
        lc, lo = G.log_probs(gb, m, l, xi)
        z = m + l.exp() * torch.randn(400_000)
        mc = float((gb + xi * torch.tanh(z) >= 0).float().mean())
        assert abs(float(lc.exp()) - mc) < 3e-3, (g_b, mu, ls, float(lc.exp()), mc)
        assert abs(float(lc.exp() + lo.exp()) - 1) < 1e-6
    lc, lo = G.log_probs(torch.tensor(1.5), torch.tensor(0.0), torch.tensor(0.0), 1.2)   # c ≤ −1：一定关闭
    assert float(lc) == 0.0 and float(lo) == -math.inf
    H = G.bernoulli_entropy(lc, lo)
    assert float(H) == 0.0


def test_four_cases_forward():
    """π0 关→残差打开；π0 开→残差关闭；π0 关→保持关；π0 开→保持开（确定性执行与随机采样都检查）。"""
    agent = PLDAgent(_cfg(), 2, 8)
    cases = [(+1.0, -3.0, G.OPEN), (-1.0, +3.0, G.CLOSE), (+1.0, +1.0, G.CLOSE), (-1.0, -1.0, G.OPEN),
             (+1.0, 0.0, G.CLOSE), (-1.0, 0.0, G.OPEN)]   # 最后两种：随机初始化（μ=0、σ≈0.37）不翻转
    for g_b, mu, want in cases:
        _set_grip(agent, mu)
        f, s, ab = _obs(agent, 64, g_b)
        a, _, _ = agent.residual(f, s, ab, deterministic=True)
        assert torch.all(a[:, 6] == want), (g_b, mu)
        a, _, _, (lc, lo) = agent.residual(f, s, ab, return_grip=True)
        assert float((a[:, 6] == want).float().mean()) > 0.97, (g_b, mu)
        p_want = (lc if want == G.CLOSE else lo).exp()
        assert float(p_want.min()) > 0.97
        raw = agent.act(np.zeros((2, S, S, 3), np.uint8), np.zeros(8, np.float32),
                        np.array([0, 0, 0, 0, 0, 0, g_b], np.float32), deterministic=True)
        assert raw[6] == want and raw.shape == (7,)


class _GripCritic(nn.Module):
    """Q 只依赖夹爪：Q(关) = qc，Q(开) = qo；两个 Critic 相同。"""

    def __init__(self, qc, qo):
        super().__init__()
        self.qc, self.qo = qc, qo
        self.w = nn.Parameter(torch.zeros(()))

    def forward(self, f, s, a):
        q = torch.where(a[:, 6] > 0, torch.full_like(a[:, 6], self.qc), torch.full_like(a[:, 6], self.qo)) + self.w * a[:, 0]
        return torch.stack([q, q], 0)


def test_actor_gradient_moves_toward_better_command():
    """四种情况下 Actor 对夹爪 μ_g 的梯度方向正确，并且优化后确定性执行变成 Q 更高的那个命令。"""
    for g_b, qc, qo in [(+1.0, 0.0, 1.0), (-1.0, 1.0, 0.0), (+1.0, 1.0, 0.0), (-1.0, 0.0, 1.0)]:
        agent = PLDAgent(_cfg(init_temperature=1e-8, gripper_init_temperature=1e-8), 2, 8)
        agent.critic = _GripCritic(qc, qo)
        _set_grip(agent, 0.0, log_std=0.0)
        f, s, ab = _obs(agent, 32, g_b)
        loss, _, H, _, info = agent.policy_objective(f, s, ab, None, agent.alpha.detach(), agent.alpha_g.detach())
        agent.actor.zero_grad()
        loss.backward()
        gmu = float(agent.actor.mu.bias.grad[-1])
        # 关闭更好 → 应增大 μ_g（loss 对 μ 的梯度 < 0）；打开更好 → 梯度 > 0
        assert (gmu < 0) == (qc > qo) and abs(gmu) > 1e-4, (g_b, qc, qo, gmu)
        assert agent.critic.w.grad is None or float(agent.critic.w.grad) == 0.0   # Actor 更新不动 Critic
        opt = torch.optim.Adam(agent.actor.parameters(), lr=3e-2)
        for _ in range(150):
            loss, *_ = agent.policy_objective(f, s, ab, None, agent.alpha.detach(), agent.alpha_g.detach())
            opt.zero_grad(); loss.backward(); opt.step()
        a, _, _ = agent.residual(f, s, ab, deterministic=True)
        want = G.CLOSE if qc > qo else G.OPEN
        assert torch.all(a[:, 6] == want), (g_b, qc, qo)


def test_actor_gradient_matches_finite_difference():
    agent = PLDAgent(_cfg(init_temperature=0.3, gripper_init_temperature=0.2), 2, 8)
    agent.critic = _GripCritic(0.7, 0.2)
    _set_grip(agent, 0.4, log_std=-0.2)
    f, s, ab = _obs(agent, 16, 1.0)

    def loss_at(mu):
        _set_grip(agent, mu, log_std=-0.2)
        torch.manual_seed(5)
        return agent.policy_objective(f, s, ab, None, agent.alpha.detach(), agent.alpha_g.detach())[0]
    l = loss_at(0.4)
    agent.actor.zero_grad(); l.backward()
    g = float(agent.actor.mu.bias.grad[-1])
    with torch.no_grad():
        fd = (float(loss_at(0.4 + 1e-3)) - float(loss_at(0.4 - 1e-3))) / 2e-3
    assert abs(g - fd) < 1e-3 * max(1.0, abs(fd)), (g, fd)


def test_critic_learns_both_gripper_commands_and_td_uses_executed_gripper():
    cfg = _cfg(otf_ratio=1)
    agent = PLDAgent(cfg, 2, 8)
    off_b, on_b = ReplayBuffer(200, 2, S, 8, 7), ReplayBuffer(200, 2, S, 8, 7)
    off_b.add_episode(_episode(20, 1.0, 1.0), 0.99)            # π0 关、执行关
    on_b.add_episode(_episode(20, 1.0, -1.0, seed=1, success=False), 0.99)   # π0 关、残差打开
    rng = np.random.default_rng(0)
    b = mixed_batch(off_b, on_b, 16, 0.5, rng, "cpu")
    loss, info = agent.critic_loss(b)
    agent.critic_opt.zero_grad(); loss.backward()
    grads = [p.grad for p in agent.critic.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads) and sum(float(g.abs().sum()) for g in grads) > 0
    for k in ("q_off", "q_on", "y_off", "y_on", "td_off", "td_on", "q1q2_off", "q1q2_on", "mc_off", "mc_on"):
        assert k in info and np.isfinite(info[k]), k
    assert info["n_off"] == 8 and info["n_on"] == 8
    with torch.no_grad():   # TD 目标里的下一动作夹爪是执行命令 ±1
        f = agent.feats(b["next_images"])
        a, _, _ = agent.residual(f, b["next_state"], b["a_base_next"])
        assert set(a[:, 6].tolist()) <= {-1.0, 1.0}
    # Critic 输入的夹爪确实影响 Q（两个命令可被区分）
    with torch.no_grad():
        f = agent.feats(b["images"])
        a1 = b["action"].clone(); a1[:, 6] = 1; a2 = b["action"].clone(); a2[:, 6] = -1
        assert not torch.allclose(agent.critic(f, b["state"], a1), agent.critic(f, b["state"], a2))


def test_calql_hybrid_weights_and_step():
    cfg = _cfg()
    agent = PLDAgent(cfg, 2, 8)
    _set_grip(agent, 0.3, log_std=0.0, net=agent.pre_actor)
    f, s, ab = _obs(agent, 200, 1.0)
    torch.manual_seed(3)
    a, logw, logmix, inside = off.policy_candidates(agent, agent.pre_actor, f, s, ab)
    assert set(a[:, 6].tolist()) <= {-1.0, 1.0}
    lc, lo = G.log_probs(ab[:, 6], torch.tensor(0.3), torch.tensor(0.0), cfg.gripper_scale)
    log_pg = torch.where(a[:, 6] > 0, lc, lo).double()
    # 重算机械臂部分：logmix − log p_g 应与 6 维连续部分一致（同一 z 无法取回，这里检查夹爪项被正确减掉/加上）
    assert torch.all(torch.isfinite(logmix[inside]))
    torch.manual_seed(3)
    mu_all, ls_all = agent.pre_actor(f, s, ab)
    z = mu_all[:, :6] + ls_all[:, :6].exp() * torch.randn_like(mu_all[:, :6])
    c = cfg.action_scale * (agent.act_hi - agent.act_lo) / 2
    dens, _, ins2 = off.raw_action_logprob(mu_all[:, :6], ls_all[:, :6], z, agent.to_raw(ab[:, :6]), c)
    assert torch.equal(ins2, inside)
    assert torch.allclose(logw[inside], -(dens[inside] + log_pg[inside]), atol=1e-6)
    # Cal-QL 一步：所有量有限，临时夹爪温度更新，在线 Actor 与在线温度不动
    off_b = ReplayBuffer(200, 2, S, 8, 7)
    off_b.add_episode(_episode(30, 1.0, 1.0), 0.99)
    snap = agent.actor.mu.weight.detach().clone(); ag0 = float(agent.log_alpha_g)
    pg0 = float(agent.pre_log_alpha_g)
    info = agent.calql_step(off_b.sample(8, np.random.default_rng(0), "cpu"))
    assert all(np.isfinite(v) for v in info.values() if isinstance(v, float))
    assert float(agent.pre_log_alpha_g) != pg0 and float(agent.log_alpha_g) == ag0
    assert torch.equal(snap, agent.actor.mu.weight)


def test_random_candidates_cover_both_commands_with_7ln2():
    cfg = _cfg()
    agent = PLDAgent(cfg, 2, 8)
    off_b = ReplayBuffer(200, 2, S, 8, 7)
    off_b.add_episode(_episode(30, 1.0, 1.0), 0.99)
    b = off_b.sample(8, np.random.default_rng(0), "cpu")
    f, fn = agent.feats(b["images"]), agent.feats(b["next_images"])
    seen = {}
    orig = agent.critic.forward

    def spy(ff, ss, aa):
        seen.setdefault("a", []).append(aa.detach().clone())
        return orig(ff, ss, aa)
    agent.critic.forward = spy
    q = agent.critic(f, b["state"], b["action"])
    seen.clear()
    off.calql_regularizer_orig = off.calql_regularizer
    got = {}

    def reg_spy(qr, qc, qn, qd, mc, wr, wc, wn, temp=1.0):
        got["wr"] = wr
        return off.calql_regularizer_orig(qr, qc, qn, qd, mc, wr, wc, wn, temp)
    off.calql_regularizer = reg_spy
    try:
        reg, st = off.conservative_reg(agent, f, fn, b, q, net=agent.pre_actor)
    finally:
        off.calql_regularizer = off.calql_regularizer_orig
        agent.critic.forward = orig
    a_rand = seen["a"][0]
    assert set(a_rand[:, 6].tolist()) == {-1.0, 1.0}
    assert torch.allclose(got["wr"], torch.full_like(got["wr"], 7 * math.log(2)))
    assert torch.isfinite(reg).all()


def test_learner_iteration_updates_gripper_temperature():
    cfg = _cfg()
    agent = PLDAgent(cfg, 2, 8)
    off_b, on_b = ReplayBuffer(200, 2, S, 8, 7), ReplayBuffer(200, 2, S, 8, 7)
    off_b.add_episode(_episode(30, 1.0, 1.0), 0.99)
    on_b.add_episode(_episode(30, -1.0, -1.0, seed=2, success=False), 0.99)
    rng = np.random.default_rng(0)
    ag0 = float(agent.log_alpha_g)
    info = agent.learner_iteration(lambda: mixed_batch(off_b, on_b, 8, 0.5, rng, "cpu"))
    assert float(agent.log_alpha_g) != ag0
    for k in ("alpha_g", "grip_entropy", "grip_flip_prob", "grip_p_close", "q_on", "q_off"):
        assert k in info and np.isfinite(info[k]), k
    # 存取：夹爪温度与优化器一起保存、读回
    p = Path(__file__).resolve().parent / "_tmp_grip.pt"
    try:
        agent.save(str(p))
        ag2 = PLDAgent(cfg, 2, 8)
        ag2.load(str(p))
        assert float(ag2.log_alpha_g) == float(agent.log_alpha_g)
    finally:
        p.unlink(missing_ok=True)


def test_mixed_batch_fill_from_offline():
    off_b, on_b = ReplayBuffer(300, 2, 16, 8, 7), ReplayBuffer(300, 2, 16, 8, 7)
    e = _episode(200, 1.0, 1.0)
    e["images"] = e["images"][:, :, :16, :16]
    off_b.add_episode(e, 0.99)
    rng = np.random.default_rng(0)
    b = mixed_batch(off_b, on_b, 256, 0.5, rng, "cpu", fill_from_offline=True)   # 在线为空：全部离线
    assert b["action"].shape[0] == 256 and float(b["is_online"].sum()) == 0
    e2 = _episode(10, -1.0, -1.0, seed=3, success=False)
    e2["images"] = e2["images"][:, :, :16, :16]
    e2["action"][:, 0] = 7.0
    on_b.add_episode(e2, 0.99)
    b = mixed_batch(off_b, on_b, 256, 0.5, rng, "cpu", fill_from_offline=True)
    assert b["action"].shape[0] == 256 and int(b["is_online"].sum()) == 10 and int((b["action"][:, 0] == 7.0).sum()) == 10
    on_states = b["state"][b["is_online"] > 0]
    assert len(torch.unique(on_states[:, 0])) == 10            # 在线部分不放回
    b = mixed_batch(off_b, on_b, 256, 0.5, rng, "cpu")         # 不补齐：在线份额 128 有放回
    assert int(b["is_online"].sum()) == 128


def test_base_exec_threshold():
    a = G.base_exec_np(np.array([0.2, -1.5, 0, 0, 0, 0, 1.04], np.float32))
    assert a[6] == 1.0 and a[1] == -1.0
    assert G.base_exec_np(np.array([0, 0, 0, 0, 0, 0, -0.98], np.float32))[6] == -1.0


def test_v7_path_unchanged_without_gripper_residual():
    cfg = PLDConfig(device="cpu", rl_image_size=S, resnet_weights=None, action_norm="none")
    agent = PLDAgent(cfg, 2, 8)
    assert agent.actor.mu.out_features == 6 and not hasattr(agent, "log_alpha_g")
    f, s, ab = _obs(agent, 8, 0.73)
    a, _, _ = agent.residual(f, s, ab)
    assert torch.allclose(a[:, 6], torch.full((8,), 0.73))
