#!/usr/bin/env python3
"""画 Q 的变化：Cal-QL 预训练（按预训练步）与在线阶段（按入库步）。每条 metrics.jsonl 一个名字。
用法：python plot_q.py --calql v6=... --calql v7=... --online v6=... --online onlineG=... --out x.png"""
import argparse, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

C = ["#2a78c8", "#d9822b", "#2a9d5c", "#8e44ad"]
ap = argparse.ArgumentParser()
ap.add_argument("--calql", action="append", default=[]); ap.add_argument("--online", action="append", default=[])
ap.add_argument("--out", required=True); a = ap.parse_args()
fig, axs = plt.subplots(1, 2, figsize=(14, 4.8), dpi=150)
ax = axs[0]
for i, spec in enumerate(a.calql):
    n, p = spec.split("=", 1); L = [x for x in (json.loads(l) for l in open(p, encoding="utf-8")) if x.get("event") == "calql"]
    s = [x["step"] for x in L]
    ax.plot(s, [x["calql_q_data"] for x in L], color=C[i], lw=2, label=f"{n}: Q(data)  (now {L[-1]['calql_q_data']:.2f} @ {s[-1]//1000}k)")
    if "q_policy" in L[-1]:
        ax.plot(s, [x["q_policy"] for x in L], color=C[i], lw=1.2, ls="--", label=f"{n}: Q(policy cand.)")
    ax.plot(s, [x["mc_return_mean"] for x in L], color=C[i], lw=1, ls=":", label=f"{n}: MC return G")
ax.axhline(1, color="grey", lw=0.8); ax.text(200, 1.05, "max true Q = 1", color="grey", fontsize=8)
ax.set_title("Cal-QL pretraining"); ax.set_xlabel("Cal-QL step"); ax.set_ylabel("Q (batch mean)")
ax2 = axs[1]
for i, spec in enumerate(a.online):
    n, p = spec.split("=", 1); L = [x for x in (json.loads(l) for l in open(p, encoding="utf-8")) if x.get("event") == "learner"]
    if not L: continue
    ax2.plot([x["env_steps"] for x in L], [x["q_mean"] for x in L], color=C[i], lw=2, label=f"{n}: Q(data)  (now {L[-1]['q_mean']:.2f})")
    ax2.plot([x["env_steps"] for x in L], [x["y_mean"] for x in L], color=C[i], lw=1, ls=":", label=f"{n}: TD target y")
ax2.axhline(1, color="grey", lw=0.8)
ax2.set_title("Online (batch = 128 offline + 128 online)"); ax2.set_xlabel("Stored actor steps")
ax2.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v/1000)}k"))
for x in axs:
    x.grid(alpha=0.25); x.spines[["top", "right"]].set_visible(False); x.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(a.out); print("saved", a.out)
