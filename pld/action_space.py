"""动作空间：前 k 维（位置、旋转）在 π_b 训练数据的 q01/q99 归一化空间里加残差，第 k+1 维起（夹爪）保持原始值。

  归一化：   n = 2·(a − q01)/(q99 − q01) − 1        （不截断，残差为 0 时不改变 π_b 的动作）
  反归一化： a = (n + 1)/2·(q99 − q01) + q01
  执行约束： a_exec = clip(a, −1, 1)                  （LIBERO 环境的真实动作边界，不是分位数范围）
Buffer、Critic、残差 Actor 看到的动作都在"存储空间" S：前 k 维为归一化值，其余维为原始值。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

STATS_FILE = "policy_postprocessor_step_0_unnormalizer_processor.safetensors"


def load_action_bounds(cfg) -> tuple[np.ndarray, np.ndarray]:
    """返回前 residual_dims 维的 (q01, q99)。action_norm='none' 或找不到统计文件时用 (−1, 1)（即不归一化）。"""
    k = cfg.residual_dims
    lo, hi = -np.ones(k, np.float32), np.ones(k, np.float32)
    if cfg.action_norm == "q01q99":
        p = Path(cfg.base_checkpoint) / STATS_FILE
        if not p.is_file():
            raise FileNotFoundError(f"找不到 π_b 的动作统计文件：{p}（smoke 可用 --action-norm none）")
        from safetensors.torch import load_file
        d = load_file(str(p))
        lo = d["action.q01"].float().numpy()[:k].astype(np.float32)
        hi = d["action.q99"].float().numpy()[:k].astype(np.float32)
    elif cfg.action_norm != "none":
        raise ValueError(f"未知 action_norm: {cfg.action_norm}")
    if float((hi - lo).min()) < 1e-3:
        raise ValueError(f"q99 − q01 过小，归一化会放大异常：lo={lo}, hi={hi}")
    return lo, hi


class ActionNormNP:
    """numpy 版：原始动作 → 存储空间 S（buffer 写入时用）。"""

    def __init__(self, lo: np.ndarray, hi: np.ndarray):
        self.lo, self.hi, self.k = np.asarray(lo, np.float32), np.asarray(hi, np.float32), len(lo)

    def to_store(self, a: np.ndarray) -> np.ndarray:
        a = np.asarray(a, np.float32)
        out = a.copy()
        out[..., : self.k] = 2.0 * (a[..., : self.k] - self.lo) / (self.hi - self.lo) - 1.0
        return out
