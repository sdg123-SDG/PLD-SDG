#!/usr/bin/env python3
"""画在线阶段的成功率曲线，四种口径一起画，避免把 π0 自己完成的成功和残差的贡献混在一起。

  左：100 回合窗口成功率（全部回合，含 Warmup 与 probing 内成功）  vs  入库步数（计入 250k 预算，不含 probing）
  右：残差接管后成功率（只统计 RL 阶段、probing 前缀内没成功的最近 100 个回合）  vs  真实交互步数（含 probing）
点线：Warmup 结束。

用法：python plot_runs.py --run v6=runs/pld_v6/task1_seed0/metrics.jsonl --run noreg=... --out results/x.png
"""
import argparse
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

COLORS = ["#2a78c8", "#2a9d5c", "#d9822b", "#8e44ad", "#c0392b"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="名称=metrics.jsonl 路径，可重复")
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="")
    a = ap.parse_args()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.8), dpi=150, sharey=True)
    for i, spec in enumerate(a.run):
        name, path = spec.split("=", 1)
        c = COLORS[i % len(COLORS)]
        ep = [x for x in (json.loads(l) for l in open(path, encoding="utf-8")) if x.get("event") == "episode"]
        xs = np.array([x["env_steps"] for x in ep])
        ys = np.array([x["success_rate_window"] for x in ep])
        ax1.plot(xs, ys, color=c, lw=2, label=f"{name}  ({xs[-1] / 1000:.1f}k, {ys[-1]:.2f})")
        w = [x for x in ep if x["phase"] == "warmup"]
        if len(w) >= 100:
            ax1.axvline(w[-1]["env_steps"], color=c, ls=":", lw=1)
        # 右图：残差接管后
        tk = [x for x in ep if x.get("success_rate_takeover") is not None and "env_steps_all" in x]
        if tk:
            xa = np.array([x["env_steps_all"] for x in tk]); ya = np.array([x["success_rate_takeover"] for x in tk])
            ax2.plot(xa, ya, color=c, lw=2, label=f"{name}  ({xa[-1] / 1000:.1f}k, {ya[-1]:.2f})")
        if len(w) >= 100 and "env_steps_all" in w[-1]:
            ax2.axvline(w[-1]["env_steps_all"], color=c, ls=":", lw=1)
    fmt = FuncFormatter(lambda v, _: f"{int(v / 1000)}k")
    for ax, xl, t in ((ax1, "Stored actor steps (budget, excl. probing)", "Overall success (100-ep window)"),
                      (ax2, "Total env steps (incl. probing)", "Residual-takeover success (100-ep window)")):
        ax.set_xlabel(xl); ax.set_title(t); ax.set_ylim(0, 1); ax.xaxis.set_major_formatter(fmt)
        ax.grid(alpha=0.25); ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, loc="lower right")
    ax1.set_ylabel("Success rate")
    if a.title:
        fig.suptitle(a.title)
    fig.tight_layout(); fig.savefig(a.out); print("saved", a.out)


if __name__ == "__main__":
    main()
