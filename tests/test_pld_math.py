"""PLD 公式单元测试（CPU，几秒）。数值例子取自《技术流程（修订版）》。"""
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pld.agent import PLDAgent, calql_regularizer, polyak_update, td_target  # noqa: E402
from pld.buffer import ReplayBuffer, mixed_batch, monte_carlo_returns  # noqa: E402
from pld.config import PLDConfig  # noqa: E402
from pld.networks import feat_hw_for, tanh_gaussian_sample  # noqa: E402


def test_mc_returns():  # Step 3.3：[0,0,0,0,1] → G_0 = 0.960596
    g = monte_carlo_returns([0, 0, 0, 0, 1], 0.99)
    assert np.allclose(g, [0.99 ** 4, 0.99 ** 3, 0.99 ** 2, 0.99, 1.0], atol=1e-6)
    assert abs(g[0] - 0.960596) < 1e-6


def test_td_target():  # Step 7.7：r=0,d=0,min(0.90,0.82) → y=0.8118；成功终止 → 1
    y = td_target(torch.tensor([0.0, 1.0]), torch.tensor([0.0, 1.0]), torch.tensor([0.82, 0.5]), 0.99)
    assert torch.allclose(y, torch.tensor([0.8118, 1.0]))


def test_critic_loss_example():  # Step 7.7：Q=(0.65,0.70), y=0.8118 → 0.01934
    q = torch.tensor([[0.65], [0.70]])
    loss = ((q - torch.tensor([0.8118])) ** 2).mean()
    assert abs(float(loss) - 0.01934) < 1e-4


def test_actor_loss_example():  # Step 8.7：α=0.2 → −0.85
    q = torch.tensor([[0.9, 0.7], [0.8, 0.6]])
    logp = torch.tensor([-0.5, -1.0])
    loss = (0.2 * logp - q.min(0).values).mean()
    assert abs(float(loss) + 0.85) < 1e-6


def test_tanh_logprob_matches_torch():
    torch.manual_seed(0)
    mu, log_std = torch.randn(64, 7), torch.randn(64, 7) * 0.3
    torch.manual_seed(1)
    u, logp = tanh_gaussian_sample(mu, log_std)
    d = torch.distributions.TransformedDistribution(
        torch.distributions.Independent(torch.distributions.Normal(mu, log_std.exp()), 1),
        [torch.distributions.TanhTransform(cache_size=1)])
    ref = d.log_prob(u.clamp(-1 + 1e-6, 1 - 1e-6))
    assert torch.allclose(logp, ref, atol=2e-3), (logp - ref).abs().max()


def test_calql_bound_and_lme():
    # v6：只有策略动作被 max(Q, G) 校准，随机动作不校准；无重要性修正；LogMeanExp 沿候选维度
    q_rand = torch.tensor([[[0.1, 0.2]]])
    q_cur = torch.tensor([[[0.3, 1.2]]])
    q_next = torch.tensor([[[0.0, 0.4]]])
    q_data = torch.tensor([[0.7]])
    G = torch.tensor([0.8])
    reg = calql_regularizer(q_rand, q_cur, q_next, q_data, G)
    z = torch.tensor([0.1, 0.2, 0.8, 1.2, 0.8, 0.8])
    assert torch.allclose(reg, (torch.logsumexp(z, 0) - math.log(6)).view(1) - 0.7, atol=1e-6)


def test_polyak():  # Step 7.8：0.995×0.6 + 0.005×0.8 = 0.601
    a, b = torch.nn.Linear(1, 1, bias=False), torch.nn.Linear(1, 1, bias=False)
    a.weight.data.fill_(0.6)
    b.weight.data.fill_(0.8)
    polyak_update(a, b, 0.005)
    assert abs(float(a.weight) - 0.601) < 1e-7


def test_feat_hw():
    assert feat_hw_for(128) == (4, 4) and feat_hw_for(64) == (2, 2)


def _episode(T, D=7, size=16, success=True, seed=0):
    r = np.zeros(T, np.float32)
    d = np.zeros(T, np.float32)
    if success:
        r[-1] = d[-1] = 1
    rng = np.random.default_rng(seed)
    imgs = np.zeros((T + 1, 2, size, size, 3), np.uint8)
    imgs[:, 0, 0, 0, 0] = np.arange(T + 1) % 256       # 用像素值编码帧序号，检查 next 对齐
    return {"images": imgs, "states": np.arange(T + 1, dtype=np.float32)[:, None].repeat(8, 1),
            "a_base": rng.normal(size=(T, D)).astype(np.float32), "action": rng.normal(size=(T, D)).astype(np.float32),
            "a_base_next": rng.normal(size=(T, D)).astype(np.float32), "reward": r, "done": d}


def test_buffer_alignment_and_wrap():
    buf = ReplayBuffer(50, 2, 16, 8, 7)
    for i in range(12):  # 共 12×9=108 条，环形覆盖两遍
        buf.add_episode(_episode(9, seed=i), 0.99)
    rng = np.random.default_rng(0)
    b = buf.sample(200, rng, "cpu")
    assert torch.all(b["next_state"][:, 0] - b["state"][:, 0] == 1)
    assert torch.all((b["next_images"][:, 0, 0, 0, 0].long() - b["images"][:, 0, 0, 0, 0].long()) % 256 == 1)
    last = b["done"] == 1
    assert torch.allclose(b["mc_return"][last], torch.ones(int(last.sum())))
    sd = buf.state_dict()
    buf2 = ReplayBuffer(50, 2, 16, 8, 7)
    buf2.load_state_dict(sd)
    assert buf2.size == buf.size and np.array_equal(buf2.action[: buf.size], buf.action[: buf.size])


def test_mixed_batch_ratio():
    off, on = ReplayBuffer(100, 2, 16, 8, 7), ReplayBuffer(100, 2, 16, 8, 7)
    off.add_episode(_episode(20), 0.99)
    e = _episode(20, success=False)
    e["action"][:] = 5.0
    on.add_episode(e, 0.99)
    b = mixed_batch(off, on, 256, 0.5, np.random.default_rng(0), "cpu")
    assert b["action"].shape[0] == 256 and int((b["action"][:, 0] == 5.0).sum()) == 128


def test_agent_updates_change_only_intended_params():
    cfg = PLDConfig(device="cpu", rl_image_size=64, batch_size=8, calql_n_actions=3, resnet_weights=None)
    agent = PLDAgent(cfg, 2, 8)
    off, on = ReplayBuffer(200, 2, 64, 8, 7), ReplayBuffer(200, 2, 64, 8, 7)
    off.add_episode(_episode(30, size=64), 0.99)
    on.add_episode(_episode(30, size=64, success=False, seed=1), 0.99)
    rng = np.random.default_rng(0)
    snap = lambda m: [p.detach().clone() for p in m.parameters()]
    changed = lambda a, m: any(not torch.equal(x, y) for x, y in zip(a, m.parameters()))
    vis, act, crit = snap(agent.vision), snap(agent.actor), snap(agent.critic)
    info = agent.calql_step(off.sample(8, rng, "cpu"))
    assert all(np.isfinite(v) for v in info.values())
    assert changed(crit, agent.critic) and not changed(act, agent.actor) and not changed(vis, agent.vision)
    crit = snap(agent.critic)
    tgt = snap(agent.target_critic)
    agent.update_actor(mixed_batch(off, on, 8, 0.5, rng, "cpu"))          # Actor 更新不能动 Critic
    assert changed(act, agent.actor) and not changed(crit, agent.critic) and not changed(tgt, agent.target_critic)
    info = agent.learner_iteration(lambda: mixed_batch(off, on, 8, 0.5, rng, "cpu"))
    assert changed(tgt, agent.target_critic) and all(np.isfinite(v) for v in info.values())
    assert not changed(vis, agent.vision)


def test_residual_bounded():
    cfg = PLDConfig(device="cpu", rl_image_size=64, resnet_weights=None)
    agent = PLDAgent(cfg, 2, 8)
    f = agent.feats(torch.zeros(16, 2, 64, 64, 3, dtype=torch.uint8))
    ab = torch.zeros(16, 7)
    a, u, _ = agent.residual(f, torch.zeros(16, 8), ab)
    assert torch.all(a.abs() <= cfg.action_scale + 1e-6)


def test_pretrained_resnet10():
    """严格加载 helper2424/resnet10@b96bcce；冻结；128×128 输入输出 (512,4,4)；与随机初始化输出不同。"""
    from pld.networks import ResNet10Backbone, SharedVision
    w = Path(__file__).resolve().parents[1] / "assets" / "resnet10" / "model.safetensors"
    if not w.is_file():
        print("  (跳过：没有 assets/resnet10)")
        return
    from safetensors.torch import load_file
    sd = load_file(str(w))
    assert sum(v.numel() for v in sd.values()) == 4905792          # 与仓库元数据的参数量一致
    vis = SharedVision("auto", freeze=True)
    assert vis.backbone.pretrained and not any(p.requires_grad for p in vis.parameters())
    torch.manual_seed(0)
    img = torch.randint(0, 256, (3, 2, 128, 128, 3), dtype=torch.uint8)
    f = vis(img)
    assert f.shape == (3, 2, 512, 4, 4) and torch.isfinite(f).all() and float(f.abs().mean()) > 0
    assert torch.equal(f, vis(img))                                  # 确定性
    rnd = ResNet10Backbone(None)
    assert not torch.allclose(rnd(img[:, 0]), f[:, 0])


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", name)
            except Exception as e:  # noqa: BLE001
                fails += 1
                print("FAIL", name, repr(e))
    print("ALL PASS" if fails == 0 else f"{fails} FAILED")
    sys.exit(1 if fails else 0)


def test_online_mc_backfill_matches_offline_mc():
    # 在线按步写入 + 回合结束回填 G，应与整回合写入时算出的 MC 回报完全一致；失败回合全为 0
    rng = np.random.default_rng(0)
    b1, b2 = ReplayBuffer(200, 1, 8, 8, 7), ReplayBuffer(200, 1, 8, 8, 7)
    for T, succ in ((5, True), (4, False), (6, True)):
        ep = {"images": rng.integers(0, 255, (T + 1, 1, 8, 8, 3), dtype=np.uint8), "states": rng.normal(size=(T + 1, 8)).astype(np.float32),
              "a_base": rng.normal(size=(T, 7)).astype(np.float32), "action": rng.normal(size=(T, 7)).astype(np.float32),
              "a_base_next": rng.normal(size=(T, 7)).astype(np.float32),
              "reward": np.array([0.0] * (T - 1) + [1.0 if succ else 0.0], np.float32), "done": np.array([0.0] * (T - 1) + [1.0], np.float32)}
        b1.add_episode(ep, 0.99)
        b2.begin_episode(ep["images"][0], ep["states"][0]); idx = []
        for t in range(T):
            idx.append(b2.ptr)
            b2.add_step(ep["images"][t + 1], ep["states"][t + 1], ep["a_base"][t], ep["action"][t], ep["a_base_next"][t],
                        ep["reward"][t], ep["done"][t])
        b2.end_episode(); b2.set_mc_returns(idx, 0.99)
    assert np.allclose(b1.mc_return[:b1.size], b2.mc_return[:b2.size])
    assert np.allclose(b2.mc_return[5:9], 0.0) and abs(b2.mc_return[4] - 1.0) < 1e-6 and abs(b2.mc_return[0] - 0.99 ** 4) < 1e-6
