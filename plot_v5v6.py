import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

runs = {"v5 (frozen actor in Cal-QL, stopped)": ("runs_snapshot_async/v5.jsonl", "#2a78c8", "--"),
        "v6 (online Cal-QL term 0.5)": ("runs_snapshot_async/v6.jsonl", "#2a9d5c", "-"),
        "v6 no online conservative term": ("runs_snapshot_async/v6_noreg.jsonl", "#d9822b", "-")}
fig, ax = plt.subplots(figsize=(9, 4.8), dpi=150)
for name, (p, c, ls) in runs.items():
    ep = [x for x in (json.loads(l) for l in open(p)) if x.get("event") == "episode"]
    xs = np.array([x["env_steps"] for x in ep]); ys = np.array([x["success_rate_window"] for x in ep])
    ax.plot(xs, ys, color=c, lw=2, ls=ls, label=f"{name}  (now {xs[-1]/1000:.1f}k, {ys[-1]:.2f})")
    w = [x["env_steps"] for x in ep if x["phase"] == "warmup"]
    if len(w) >= 100:
        ax.axvline(max(w), color=c, ls=":", lw=1)
ax.set_xlim(0, 250000); ax.set_ylim(0, 1.0)
ax.set_xlabel("Actor Steps (stored)"); ax.set_ylabel("Success Rate (100-episode window)")
ax.set_title("Task 1, seed 0 (dotted = end of warmup)")
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v/1000)}k"))
ax.grid(alpha=0.25); ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig("results/pld_v5_v6_noreg_task1.png"); print("ok")
