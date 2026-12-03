"""环境与基础策略接口。

LiberoTaskEnv：直接包 LIBERO 的 OffScreenRenderEnv，观测格式与 LeRobot LiberoEnv 一致
  （agentview + 腕部相机，robot_state 字典），不自动 reset；奖励 r = 1[任务成功]（PLD §2.3 稀疏二值奖励）。
Pi0Base：LeRobot π0 检查点，处理链与 lerobot_eval 相同：
  preprocess_observation → 加 task → LiberoProcessorStep(图像旋转 180°、8 维状态) → 策略预处理 →
  select_action（动作块队列）→ 策略后处理（反归一化）。输出 7 维 LIBERO 动作。
FakeEnv / FakeBase：只用于 CPU smoke，不依赖 LIBERO / π0。

RL 网络的观测 x_t：与 π0 看到的同一对图像（已旋转 180°）缩放到 rl_image_size，加 8 维状态。
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]


def quat2axisangle(q: np.ndarray) -> np.ndarray:
    """(x, y, z, w) → axis-angle，与 LeRobot LiberoProcessorStep 一致。"""
    w = float(np.clip(q[3], -1.0, 1.0))
    den = np.sqrt(max(1.0 - w * w, 0.0))
    if den <= 1e-10:
        return np.zeros(3, np.float32)
    return (q[:3] / den * 2.0 * np.arccos(w)).astype(np.float32)


def _resize(img: np.ndarray, size: int) -> np.ndarray:
    if img.shape[0] == size and img.shape[1] == size:
        return img
    from PIL import Image
    return np.asarray(Image.fromarray(img).resize((size, size), Image.BILINEAR))


def rl_view(raw_obs: dict, size: int) -> tuple[np.ndarray, np.ndarray]:
    """从环境观测得到 RL 输入：(V,H,W,3) uint8 图像（旋转 180° 后缩放）与 8 维状态。"""
    ims = [_resize(np.ascontiguousarray(raw_obs["pixels"][k][::-1, ::-1]), size) for k in ("image", "image2")]
    rs = raw_obs["robot_state"]
    state = np.concatenate([rs["eef"]["pos"], quat2axisangle(rs["eef"]["quat"]), rs["gripper"]["qpos"]]).astype(np.float32)
    return np.stack(ims, 0), state


# ============================================================================ LIBERO
class LiberoTaskEnv:
    def __init__(self, suite: str, task_id: int, camera_size: int, max_episode_steps: int, num_steps_wait: int,
                 libero_config: str | None = None, render_gpu_device_id: int = -1):
        if libero_config:
            os.environ.setdefault("LIBERO_CONFIG_PATH", libero_config)
        os.environ.setdefault("MUJOCO_GL", "osmesa")
        os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")
        from libero.libero import benchmark, get_libero_path
        import libero.libero as libero_package
        assets = Path(get_libero_path("assets")).resolve()
        if not (assets / "scenes" / "libero_tabletop_base_style.xml").is_file():
            raise FileNotFoundError(f"LIBERO assets 不完整: {assets}")
        libero_package._assets_path_cache = str(assets)  # 与 LIBERO_TOOL/worker.py 相同的处理
        from libero.libero.envs import OffScreenRenderEnv

        self.suite = benchmark.get_benchmark(suite)(task_order_index=0)
        task = self.suite.get_task(task_id)
        self.task_name, self.language = task.name, task.language
        self.init_states = self.suite.get_task_init_states(task_id)
        bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        kw = dict(bddl_file_name=str(bddl), camera_heights=camera_size, camera_widths=camera_size)
        if render_gpu_device_id >= 0:
            kw["render_gpu_device_id"] = render_gpu_device_id
        self.env = OffScreenRenderEnv(**kw)
        self.max_episode_steps = max_episode_steps
        self.num_steps_wait = num_steps_wait
        self.t = 0

    def _format(self, raw):
        return {"pixels": {"image": raw["agentview_image"], "image2": raw["robot0_eye_in_hand_image"]},
                "robot_state": {"eef": {"pos": raw["robot0_eef_pos"], "quat": raw["robot0_eef_quat"]},
                                "gripper": {"qpos": raw["robot0_gripper_qpos"]}},
                # 原始本体感知（论文 o_t 含 robot proprioception，如关节角）；策略不读，只用于存盘
                "extras": {k: np.asarray(raw[k], np.float32) for k in
                           ("robot0_joint_pos", "robot0_joint_vel", "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")
                           if k in raw}}

    def reset(self, episode_index: int, seed: int | None = None):
        if seed is not None:
            self.env.seed(seed)
        self.env.reset()
        raw = self.env.set_init_state(self.init_states[episode_index % len(self.init_states)])
        for _ in range(self.num_steps_wait):
            raw, _, _, _ = self.env.step(LIBERO_DUMMY_ACTION)
        self.t = 0
        return self._format(raw)

    def step(self, action):
        raw, _, done, info = self.env.step(np.asarray(action, np.float64).tolist())
        self.t += 1
        success = bool(self.env.check_success())
        terminated = success or bool(done)
        truncated = (not terminated) and self.t >= self.max_episode_steps
        return self._format(raw), float(success), terminated, truncated, {"is_success": success}

    def close(self):
        self.env.close()


class Pi0Base:
    """冻结的 π0（LeRobot 检查点）。"""

    def __init__(self, checkpoint: str, device: str, task_text: str, n_action_steps: int | None = None,
                 tokenizer_dir: str | None = None, lora_base: str | None = None):
        """checkpoint: 完整 π0 检查点；或（给了 lora_base 时）PEFT 训练输出的 pretrained_model 目录
        （adapter + 配置 + 预处理/归一化统计），lora_base 为未改动的 π0 基础权重目录。
        LoRA 情形：加载基础权重 → 套 adapter → merge_and_unload（含 modules_to_save 的投影层）。"""
        import torch
        from lerobot.policies.pi0.modeling_pi0 import PI0Policy
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.processor.env_processor import LiberoProcessorStep
        from lerobot.envs.utils import preprocess_observation

        self.torch = torch
        if lora_base is None:
            self.policy = PI0Policy.from_pretrained(checkpoint)
        else:
            from lerobot.configs.policies import PreTrainedConfig
            from peft import PeftModel
            pcfg = PreTrainedConfig.from_pretrained(checkpoint)
            pcfg.device = device
            pcfg.compile_model = False
            pcfg.gradient_checkpointing = False
            base = PI0Policy.from_pretrained(lora_base, config=pcfg)
            self.policy = PeftModel.from_pretrained(base, checkpoint, is_trainable=False).merge_and_unload()
        if n_action_steps is not None:
            self.policy.config.n_action_steps = n_action_steps
        self.policy.config.device = device
        self.policy.to(device).eval().requires_grad_(False)
        # 检查点里的 tokenizer 指向 google/paligemma-3b-pt-224（需联网）；服务器离线，改用本地的
        # PaliGemma sentencepiece 词表转成的 tokenizer（assets/paligemma_tokenizer，已核对与原始编码逐 token 一致）
        tokenizer_dir = tokenizer_dir or str(Path(__file__).resolve().parents[1] / "assets" / "paligemma_tokenizer")
        overrides = {"device_processor": {"device": device}, "tokenizer_processor": {"tokenizer_name": tokenizer_dir}}
        self.pre, self.post = make_pre_post_processors(self.policy.config, pretrained_path=checkpoint,
                                                       preprocessor_overrides=overrides,
                                                       postprocessor_overrides={"device_processor": {"device": "cpu"}})
        self.libero_step = LiberoProcessorStep()
        self.preprocess_observation = preprocess_observation
        self.task_text = task_text
        self.policy.reset()

    def reset(self):
        self.policy.reset()

    def act(self, raw_obs: dict) -> np.ndarray:
        torch = self.torch
        batched = {"pixels": {k: v[None] for k, v in raw_obs["pixels"].items()},
                   "robot_state": {g: {k: np.asarray(v)[None] for k, v in d.items()} for g, d in raw_obs["robot_state"].items()}}
        obs = self.preprocess_observation(batched)
        obs["task"] = [self.task_text]
        obs = self.libero_step.observation(obs)
        obs = self.pre(obs)
        with torch.inference_mode():
            a = self.policy.select_action(obs)
        a = self.post(a)
        return a[0].float().cpu().numpy().astype(np.float32)


# ============================================================================ smoke 用的假环境 / 假策略
class FakeEnv:
    """随机图像 + 简单动力学：状态向一个目标点移动，到达即成功。只用于检查数据流。"""

    def __init__(self, camera_size=64, max_episode_steps=40, seed=0):
        self.size, self.max_episode_steps = camera_size, max_episode_steps
        self.rng = np.random.default_rng(seed)
        self.language = "fake task"
        self.task_name = "fake"

    def _obs(self):
        img = self.rng.integers(0, 255, (self.size, self.size, 3), dtype=np.uint8)
        return {"pixels": {"image": img, "image2": img[::-1].copy()},
                "robot_state": {"eef": {"pos": self.pos.copy(), "quat": np.array([0, 0, 0, 1.0])},
                                "gripper": {"qpos": np.array([0.02, -0.02])}}}

    def reset(self, episode_index, seed=None):
        self.pos = self.rng.normal(0, 0.3, 3)
        self.t = 0
        return self._obs()

    def step(self, action):
        self.pos = self.pos + 0.1 * np.asarray(action[:3])
        self.t += 1
        success = bool(np.linalg.norm(self.pos) < 0.15)
        truncated = (not success) and self.t >= self.max_episode_steps
        return self._obs(), float(success), success, truncated, {"is_success": success}

    def close(self):
        pass


class FakeBase:
    """朝原点走的带噪声比例控制器，有动作块队列（模拟 π0 的 select_action）。"""

    def __init__(self, chunk=5, seed=0):
        self.chunk, self.rng, self.queue = chunk, np.random.default_rng(seed), []

    def reset(self):
        self.queue = []

    def act(self, raw_obs):
        if not self.queue:
            p = raw_obs["robot_state"]["eef"]["pos"]
            for _ in range(self.chunk):
                a = np.zeros(7, np.float32)
                a[:3] = np.clip(-p / 0.1 * 0.5 + self.rng.normal(0, 0.3, 3), -1, 1)
                a[6] = -1.0
                self.queue.append(a)
        return self.queue.pop(0)
