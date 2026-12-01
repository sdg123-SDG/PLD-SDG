"""v8 夹爪混合残差（gripper_residual=True）。

约定（与 π0 训练数据、LIBERO / robosuite 一致）：夹爪 −1 = 打开，+1 = 关闭；π0 的夹爪输出约为 ±1。
  g_pre = g_b + ξ_g·tanh(z_g),  z_g ~ N(μ_g, σ_g²)
  执行   g = +1（关闭）若 g_pre ≥ 0，否则 −1（打开）
精确越阈概率（Tanh-Gauss 在阈值处的分布函数）：
  c = −g_b/ξ_g,  p_close = P(tanh z_g ≥ c) = 1 (c ≤ −1);  Φ((μ_g − atanh c)/σ_g) (−1 < c < 1);  0 (c ≥ 1)
"""
from __future__ import annotations

import numpy as np
import torch

CLOSE, OPEN = 1.0, -1.0
_EPS = 1e-6


def exec_from_pre(g_pre):
    """g_pre ≥ 0 → +1（关闭），否则 −1（打开）。torch / numpy 通用。"""
    if isinstance(g_pre, torch.Tensor):
        return torch.where(g_pre >= 0, torch.ones_like(g_pre), -torch.ones_like(g_pre))
    return np.where(np.asarray(g_pre) >= 0, CLOSE, OPEN).astype(np.float32)


def base_exec_np(a_b: np.ndarray) -> np.ndarray:
    """只用 π_b 时实际执行的动作：机械臂 clip 到 [−1,1]，夹爪按同一阈值转成 ±1。"""
    a = np.clip(np.asarray(a_b, np.float32), -1.0, 1.0)
    a[..., -1] = exec_from_pre(a_b[..., -1])
    return a


def log_probs(g_b, mu_g, log_std_g, xi: float):
    """返回 (log p_close, log p_open)，对 μ_g、log σ_g 可微；g_b 不回传梯度。"""
    c = (-g_b / xi).detach()
    t = torch.atanh(c.clamp(-1 + _EPS, 1 - _EPS))
    x = (mu_g - t) / log_std_g.exp()
    lc, lo = torch.special.log_ndtr(x), torch.special.log_ndtr(-x)
    zero, ninf = torch.zeros_like(lc), torch.full_like(lc, -torch.inf)
    lc = torch.where(c <= -1, zero, torch.where(c >= 1, ninf, lc))
    lo = torch.where(c <= -1, ninf, torch.where(c >= 1, zero, lo))
    return lc, lo


def bernoulli_entropy(lc, lo):
    """H = −p_c·log p_c − p_o·log p_o；0·log 0 = 0（先把 −inf 换成 0 再乘，避免 0·(−inf) 的 NaN 梯度）。"""
    safe = lambda l: torch.where(torch.isfinite(l), l, torch.zeros_like(l))
    return -(lc.exp() * safe(lc) + lo.exp() * safe(lo))


@torch.no_grad()
def sample_exec(g_b, mu_g, log_std_g, xi: float, deterministic: bool = False):
    """按策略采样执行的夹爪命令 ±1（不回传梯度）；deterministic 时 z_g = μ_g。"""
    z = mu_g if deterministic else mu_g + log_std_g.exp() * torch.randn_like(mu_g)
    return exec_from_pre(g_b + xi * torch.tanh(z))


def flip_prob(g_b, lc, lo):
    """执行结果与 π_b 自身决定（sign 规则）不同的概率。"""
    return torch.where(g_b >= 0, lo.exp(), lc.exp())
