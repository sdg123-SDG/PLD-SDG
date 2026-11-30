"""Cal-QL 官方实现恢复版（pld/calql_restore_6d.py）的数学测试：变量变换、上下界截断质量、LogSumExp 与梯度。"""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pld.calql_restore_6d import calql_regularizer, raw_action_logprob  # noqa: E402


def test_change_of_variables_clip_mass_lse_and_grads():
    torch.manual_seed(9)
    d = torch.float64
    mu = torch.zeros(4, 6, dtype=d); ls = torch.zeros_like(mu)
    z = torch.randn_like(mu); b = torch.zeros_like(mu); c = torch.full((6,), 0.4, dtype=d)
    logp, mix, inside = raw_action_logprob(mu, ls, z, b, c)
    dist = torch.distributions.TransformedDistribution(
        torch.distributions.Independent(torch.distributions.Normal(mu, ls.exp()), 1),
        [torch.distributions.TanhTransform(cache_size=1), torch.distributions.AffineTransform(0, c)])
    assert inside.all() and torch.allclose(logp, dist.log_prob(c * z.tanh()), atol=1e-10)
    assert torch.allclose(logp, mix)
    b.fill_(1); z.fill_(1)            # 上界截断概率每维正好 0.5
    _, mix, inside = raw_action_logprob(mu, ls, z, b, c)
    assert (~inside).all() and torch.allclose(mix, torch.full((4,), 6 * math.log(.5), dtype=d))
    b.fill_(-1); z.fill_(-1)          # 下界
    _, mix, inside = raw_action_logprob(mu, ls, z, b, c)
    assert (~inside).all() and torch.allclose(mix, torch.full((4,), 6 * math.log(.5), dtype=d))
    b.fill_(2); z.zero_()             # 必然截断：概率 1
    _, mix, inside = raw_action_logprob(mu, ls, z, b, c)
    assert (~inside).all() and torch.equal(mix, torch.zeros_like(mix))
    qr = torch.tensor([[[.1, .2]]], requires_grad=True)
    qc = torch.tensor([[[.3, 1.2]]], requires_grad=True)
    qn = torch.tensor([[[0., .4]]], requires_grad=True)
    qd = torch.tensor([[.7]], requires_grad=True)
    G = torch.tensor([.8]); wr = torch.full((1, 2), 6 * math.log(2)); wc = torch.tensor([[0., -torch.inf]]); wn = torch.tensor([[0., 0.]])
    r = calql_regularizer(qr, qc, qn, qd, G, wr, wc, wn)
    expected = torch.logsumexp(torch.tensor([.1 + 6 * math.log(2), .2 + 6 * math.log(2), .8, -torch.inf, .8, .8]), 0) - .7
    assert torch.allclose(r.squeeze(), expected)
    r.sum().backward()
    assert all(torch.isfinite(t.grad).all() for t in (qr, qc, qn, qd))
    assert torch.equal(qc.grad, torch.zeros_like(qc))
