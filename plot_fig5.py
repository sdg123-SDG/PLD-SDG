#!/usr/bin/env python3
"""复现论文 Figure 5 的版式（只画 PLD 一条线）：8 个 LIBERO-90 任务，横轴 Actor Steps，纵轴 100 回合滑动平均成功率，
多个 seed 的均值 + 95% 置信区间。

输入：<runs>/task{ID}_seed{S}/metrics.jsonl（train_pld.py 的 event="episode" 记录：env_steps、success_rate_window）。
用法：python plot_fig5.py --runs runs/pld_fig5 --out runs/pld_fig5/fig5_pld.png
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TASKS = [1, 2, 17, 21, 33, 34, 46, 47]
GREEN = "#7DB61C"


def load_curve(path: Path, grid: np.ndarray):
    xs, ys = [], []
    for line in path.open(encoding="utf-8"):
        r = json.loads(line)
        if r.get("event") == "episode":
            xs.append(r["env_steps"])
            ys.append(r["success_rate_window"])
    if not xs:
        return None
    xs, ys = np.asarray(xs), np.asarray(ys)
    idx = np.searchsorted(xs, grid, side="right") - 1          # 阶梯插值：取该步数之前最近一个回合的滑动成功率
    out = np.where(idx >= 0, ys[np.clip(idx, 0, None)], np.nan)
    out[grid > xs[-1]] = np.nan                                # 还没跑到的部分不画
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs/pld_fig5")
    p.add_argument("--out", default="runs/pld_fig5/fig5_pld.png")
    p.add_argument("--tasks", type=int, nargs="+", default=TASKS)
    p.add_argument("--max-steps", type=int, default=250_000)
    a = p.parse_args()
    grid = np.arange(0, a.max_steps + 1, 1000)
    fig, axes = plt.subplots(2, 4, figsize=(12.5, 5.6), sharey=True)
    for ax, tid in zip(axes.ravel(), a.tasks):
        curves = [c for d in sorted(Path(a.runs).glob(f"task{tid}_seed*")) if (d / "metrics.jsonl").exists()
                  for c in [load_curve(d / "metrics.jsonl", grid)] if c is not None]
        if curves:
            C = np.stack(curves)
            n = np.sum(~np.isnan(C), axis=0)
            mean = np.nanmean(C, axis=0)
            if C.shape[0] > 1:
                sd = np.nanstd(C, axis=0, ddof=1)
                from scipy import stats
                tcrit = np.array([stats.t.ppf(0.975, max(k - 1, 1)) for k in n])
                half = tcrit * sd / np.sqrt(np.maximum(n, 1))
                half[n < 2] = 0
                ax.fill_between(grid, mean - half, mean + half, color=GREEN, alpha=0.25, linewidth=0)
            ax.plot(grid, mean, color=GREEN, lw=1.8, marker="o", ms=2.2, markevery=10)
        ax.set_title(f"Task {tid}", fontsize=10)
        ax.set_ylim(0, 1.0)
        ax.set_xlim(0, a.max_steps)
        ax.set_xticks([0, 100_000, 200_000])
        ax.set_xticklabels(["0", "100k", "200k"])
        ax.grid(alpha=0.25, lw=0.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Success Rate")
    for ax in axes[-1]:
        ax.set_xlabel("Actor Steps")
    fig.legend([plt.Line2D([0], [0], color=GREEN, lw=2, marker="o", ms=3)], ["π0-PLD (Ours)"], loc="upper center",
               ncol=1, frameon=True, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=200)
    fig.savefig(Path(a.out).with_suffix(".pdf"))
    print("saved", a.out)


if __name__ == "__main__":
    main()
