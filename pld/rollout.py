"""与环境交互（技术流程 Step 2 / 4 / 5）。

run_episode 统一处理三种情形：
  mode="base"      只用 π_b（离线成功轨迹收集、warmup）
  mode="residual"  ā = clip(a_b + ξ·tanh(z))（在线 RL）
  probe_steps>0    前 probe_steps 步只用 π_b，这一段不进 buffer（base-policy probing，§3.2）

每步都调用一次 π_b 得到 a_b,t（π0 内部用动作块队列）；a_b,t+1 在下一步取到后补进上一条转移。
时间截断（d=0）时为了 bootstrap 额外取一次 a_b,t+1；真正终止（d=1）时 a_b,t+1 置零（被 (1−d) 屏蔽）。
"""
from __future__ import annotations

import numpy as np

from .envs import rl_view


def run_episode(env, base, cfg, episode_index: int, mode: str, agent=None, probe_steps: int = 0,
                on_step=None, deterministic: bool = False, seed: int | None = None,
                record_raw: bool = False, on_transition=None) -> tuple[dict, dict]:
    obs = env.reset(episode_index, seed=seed)
    base.reset()
    D = cfg.action_dim
    images, states, a_base, actions, a_base_next, rewards, dones = [], [], [], [], [], [], []
    success, steps, recorded = False, 0, False
    probe_success = False   # 成功发生在 probing 前缀里（这一回合的成功完全靠 π_b，残差没有参与）
    raw = {"rgb_agentview": [], "rgb_wrist": []}
    raw_extra: dict[str, list] = {}

    def _grab(o):
        raw["rgb_agentview"].append(np.asarray(o["pixels"]["image"], np.uint8))
        raw["rgb_wrist"].append(np.asarray(o["pixels"]["image2"], np.uint8))
        for k, v in o.get("extras", {}).items():
            raw_extra.setdefault(k, []).append(v)
    if record_raw:
        _grab(obs)
    a_b = base.act(obs)
    while True:
        rec = steps >= probe_steps
        if rec and not recorded:
            im, st = rl_view(obs, cfg.rl_image_size)
            images.append(im)
            states.append(st)
            recorded = True
        if mode == "residual" and rec:
            im, st = images[-1], states[-1]
            a = agent.act(im, st, a_b, deterministic)
        elif getattr(cfg, "gripper_residual", False):   # v8：夹爪与残差模式用同一阈值规则转成 ±1
            from .gripper import base_exec_np
            a = base_exec_np(a_b)
        else:
            a = np.clip(a_b, -1.0, 1.0)
        obs, r, term, trunc, info = env.step(a)
        steps += 1
        if record_raw:
            _grab(obs)
        if bool(info.get("is_success", False)):
            if not success and not rec:
                probe_success = True
            success = True
        if rec:
            im, st = rl_view(obs, cfg.rl_image_size)
            images.append(im)
            states.append(st)
            a_base.append(a_b.astype(np.float32))
            actions.append(np.asarray(a, np.float32))
            rewards.append(float(r))
            dones.append(float(term or (trunc and cfg.timeout_is_terminal)))
        end = term or trunc
        a_b = base.act(obs) if not (term or (trunc and cfg.timeout_is_terminal)) else np.zeros(D, np.float32)
        if rec:
            a_base_next.append(a_b.astype(np.float32))
            if on_transition is not None:  # 异步版：每条转移一产生就交出去（第一条附带起始帧）
                on_transition({"first": (images[-2], states[-2]) if len(a_base) == 1 else None,
                               "next": (images[-1], states[-1]), "a_base": a_base[-1], "action": actions[-1],
                               "a_base_next": a_base_next[-1], "reward": rewards[-1], "done": dones[-1]})
            if on_step is not None:
                on_step()
        if end:
            break
    ep = {"images": np.asarray(images, np.uint8), "states": np.asarray(states, np.float32),
          "a_base": np.asarray(a_base, np.float32).reshape(-1, D), "action": np.asarray(actions, np.float32).reshape(-1, D),
          "a_base_next": np.asarray(a_base_next, np.float32).reshape(-1, D),
          "reward": np.asarray(rewards, np.float32), "done": np.asarray(dones, np.float32)}
    if record_raw:  # 与 images/states 同长（T+1 帧）；图像保持环境原始渲染方向（未旋转），分辨率为环境相机分辨率
        ep["rgb_agentview"] = np.asarray(raw["rgb_agentview"], np.uint8)
        ep["rgb_wrist"] = np.asarray(raw["rgb_wrist"], np.uint8)
        for k, v in raw_extra.items():
            ep["proprio_" + k.replace("robot0_", "")] = np.asarray(v, np.float32)
    stats = {"success": success, "steps": steps, "recorded_steps": len(rewards), "probe_steps": min(probe_steps, steps),
             "probe_success": probe_success}
    return ep, stats
