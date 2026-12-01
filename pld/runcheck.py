"""实验一致性检查：防止换了任务 / 模型 / 超参数后，同一输出目录里的旧文件被静默复用。

  离线 buffer（offline_buffer.npz）里存一份"数据指纹"；Cal-QL 检查点里本来就存了完整 cfg。
  加载时逐项比较，不一致就报错并列出差异。旧文件没有指纹时只给出提醒（动作归一化统计另有严格校验）。
"""
from __future__ import annotations

import json

import numpy as np

# 决定离线数据内容的配置
DATA_KEYS = ("suite", "task_id", "base_checkpoint", "base_lora_base", "base_n_action_steps", "offline_dir",
             "offline_success_episodes", "action_norm", "residual_dims", "rl_image_size", "camera_size",
             "discount", "timeout_is_terminal", "base_n_action_steps", "gripper_residual")
# 决定 Critic / 残差 Actor 网络结构与动作约定的配置（在线阶段加载 Cal-QL 检查点时必须一致）
MODEL_KEYS = ("action_dim", "residual_dims", "action_norm", "action_scale", "entropy_space", "num_q",
              "critic_hidden_layers", "actor_hidden_layers", "hidden_dim", "latent_dim", "num_spatial_features",
              "state_embed_dim", "activation", "layer_norm", "visual_encoder", "freeze_encoder", "rl_image_size",
              "log_std_min", "log_std_max", "calql_impl", "gripper_residual", "gripper_scale")
# 决定 Cal-QL 预训练结果的配置（train_pld.py 复用已有 critic_calql.pt 时必须一致）
CALQL_KEYS = tuple(dict.fromkeys(DATA_KEYS + MODEL_KEYS + (
    "calql_steps", "calql_alpha", "calql_max_target_backup", "calql_n_actions", "calql_temp", "batch_size", "lr", "weight_decay", "tau",
    "grad_clip_norm", "reward_bias", "target_entropy", "init_temperature", "seed",
    "gripper_target_entropy", "gripper_init_temperature", "gripper_init_log_std")))


def fingerprint(cfg_dict: dict, keys) -> dict:
    return {k: cfg_dict.get(k) for k in keys}


# 字段加入前的旧检查点实际使用的值（与当前默认值不同的才需要列在这里）
LEGACY_VALUES = {"calql_impl": "v6"}


def _saved(saved: dict, k):
    """旧检查点里没有的字段：先按加入该字段前的实际取值，否则按 PLDConfig 默认值比较。"""
    if k in saved:
        return saved[k]
    if k in LEGACY_VALUES:
        return LEGACY_VALUES[k]
    from .config import PLDConfig
    return getattr(PLDConfig(), k, None)


def diff(saved: dict, current: dict, keys) -> list[str]:
    return [f"{k}: 文件={_saved(saved, k)!r}  当前={current.get(k)!r}" for k in keys if _saved(saved, k) != current.get(k)]


def check_or_raise(saved_cfg: dict, cur_cfg: dict, keys, what: str):
    d = diff(saved_cfg, cur_cfg, keys)
    if d:
        raise ValueError(f"{what} 与当前配置不一致，不能复用（换一个输出目录或删掉旧文件）：\n  " + "\n  ".join(d))


def npz_fingerprint(cfg_dict: dict) -> np.ndarray:
    return np.array(json.dumps(fingerprint(cfg_dict, DATA_KEYS), ensure_ascii=False))


def check_offline_npz(d: dict, cfg_dict: dict) -> str:
    """返回 "ok" 或 "no_fingerprint"；不一致时抛错。"""
    if "data_fingerprint" not in d:
        return "no_fingerprint"
    saved = json.loads(str(d["data_fingerprint"]))
    check_or_raise(saved, cfg_dict, DATA_KEYS, "离线 buffer（offline_buffer.npz）")
    return "ok"


def check_episode_file(z, cfg, f):
    """collect_base_data.py 存的单条轨迹文件：π0 执行步数、夹爪执行方式、π0 检查点必须与当前配置一致。
    旧文件没有这些字段时，只接受与旧做法一致的设置（50 步、夹爪不二值化；检查点不查）。"""
    want = {"n_action_steps": -1 if cfg.base_n_action_steps is None else int(cfg.base_n_action_steps),
            "gripper_residual": bool(cfg.gripper_residual), "base_checkpoint": cfg.base_checkpoint}
    old = {"n_action_steps": -1, "gripper_residual": False, "base_checkpoint": cfg.base_checkpoint}
    for k, v in want.items():
        got = z[k].item() if k in z.files else old[k]
        if got != v:
            raise RuntimeError(f"{f} 的 {k}={got!r} 与当前配置 {v!r} 不一致")
