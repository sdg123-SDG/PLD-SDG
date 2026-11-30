#!/usr/bin/env python3
"""Task 1（关上柜子上层抽屉，并把黑碗放到柜顶）失败回合归因。读取 diag_rollout.py 的输出，按物体与夹爪状态做规则分类。

规则（启发式，阈值写在下面）：
  抽屉未关         ：结束时子目标 close(top drawer) 不满足
  抓取位置错误     ：碗从未被抬起，且夹爪闭合时末端离碗较远（> FAR）
  抓取时机错误     ：碗从未被抬起，夹爪在碗附近闭合但没抓住（闭合后开口接近 0）
  物体滑落         ：碗被抬起后，在夹爪仍闭合时掉回（高度回落 > DROP）
  夹爪执行错误     ：碗被抬起后，在没到柜顶的位置张开夹爪放下
  任务执行超时     ：以上都不是（例如一直在尝试、动作太慢，到 400 步仍未完成）
每个失败回合同时保存一张 GIF（agentview）供人工核对。
"""
import argparse, glob, json
from collections import Counter
from pathlib import Path

import numpy as np

LIFT, DROP, FAR, OPEN_W, EMPTY_W = 0.03, 0.03, 0.06, 0.06, 0.004


def width(g):
    return g[:, 0] - g[:, 1]


def classify(z):
    bowl, eef, w = z["bowl"], z["eef"], width(z["grip"])
    z0 = bowl[0, 2]
    lifted = bowl[:, 2] - z0 > LIFT
    closing = np.flatnonzero((w[:-1] > OPEN_W) & (np.diff(w) < -0.002))        # 从张开开始闭合的时刻
    dist = np.linalg.norm(eef - bowl, axis=1)
    info = {"steps": int(z["steps"]), "probe": int(z["probe_len"]), "drawer_closed_end": bool(z["goal0"][-1]),
            "bowl_on_top_ever": bool(z["goal1"].any()), "bowl_lifted": bool(lifted.any()),
            "max_bowl_rise": round(float(bowl[:, 2].max() - z0), 3), "n_close_events": int(len(closing)),
            "min_eef_bowl_dist": round(float(dist.min()), 3)}
    cats = []
    if not z["goal0"][-1]:
        cats.append("抽屉未关")
    if not lifted.any():
        if len(closing) and np.min(dist[closing]) > FAR:
            cats.append("抓取位置错误")
        elif len(closing):
            cats.append("抓取时机错误")
    else:
        t_lift = int(np.flatnonzero(lifted)[0])
        after = slice(t_lift, None)
        h = bowl[after, 2] - z0
        closed = w[after] < OPEN_W
        fell = np.flatnonzero((np.maximum.accumulate(h) - h > DROP) & closed)
        released = np.flatnonzero((w[after] > OPEN_W) & (h > LIFT * 0.5))
        if len(fell):
            cats.append("物体滑落")
        elif len(released) and not z["goal1"][t_lift:].any():
            cats.append("夹爪执行错误")
    if not cats or cats == ["抽屉未关"] and info["bowl_on_top_ever"]:
        cats.append("任务执行超时")
    info["categories"] = cats
    return info


def save_gif(frames, path, every=4):
    from PIL import Image
    ims = [Image.fromarray(f[::-1, ::-1]) for f in frames[::every]]   # 转正（环境渲染是倒的）
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=80, loop=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    a = ap.parse_args()
    d = Path(a.dir); (d / "fail_gifs").mkdir(exist_ok=True)
    rows, cnt, n_ok = [], Counter(), 0
    for p in sorted(glob.glob(str(d / "ep_*.npz"))):
        z = np.load(p)
        if bool(z["success"]):
            n_ok += 1
            continue
        info = classify(z); info["ep"] = Path(p).stem
        rows.append(info); cnt.update(info["categories"])
        if "raw_rgb" in z.files:
            save_gif(z["raw_rgb"], d / "fail_gifs" / f"{Path(p).stem}.gif")
    n = n_ok + len(rows)
    summary = {"episodes": n, "success": n_ok, "failures": len(rows), "category_counts": dict(cnt.most_common())}
    (d / "failure_analysis.json").write_text(json.dumps({"summary": summary, "episodes": rows}, ensure_ascii=False, indent=1))
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    for r in rows:
        print(r["ep"], r["categories"], {k: r[k] for k in ("steps", "probe", "bowl_lifted", "max_bowl_rise", "n_close_events",
                                                         "min_eef_bowl_dist", "drawer_closed_end", "bowl_on_top_ever")})


if __name__ == "__main__":
    main()
