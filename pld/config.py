"""PLD 第一阶段（Residual Policy Learning）配置。

默认值来源：
  [T5]  PLD 附录 C.1 Table 5（论文明确给出）
  [A1]  PLD 附录 A Algorithm 1
  [S3]  PLD 正文 §3.1/§3.2、附录 B.2
  [DOC] 论文未给出，按《PLD 第一阶段完整技术流程（修订版）》采用的标准实现
每个字段后面的注释标明来源；[DOC] 项都可以通过命令行改。
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict


@dataclass
class PLDConfig:
    # ---------------- 任务与环境 ----------------
    suite: str = "libero_90"            # [S3] §4.1 / B.2：RL 消融在 LIBERO-90 的 8 个任务上
    task_id: int = 1                    # 任务编号（LIBERO 标准顺序）；论文 Task 1/2/17/21/33/34/46/47
    max_episode_steps: int = 400        # [DOC] LIBERO-90 常用上限；论文未给
    timeout_is_terminal: bool = True    # v5：到 max_episode_steps 仍未成功按失败终止（d=1，不再 bootstrap）
    num_steps_wait: int = 10            # [DOC] 与 LeRobot LiberoEnv 一致：reset 后空动作稳定 10 步
    camera_size: int = 128              # 环境渲染分辨率；LoRA 微调数据是 128×128（π0 内部再缩到 224）
    rl_image_size: int = 128            # [DOC] RL 网络输入分辨率（SERL 默认 128）
    action_dim: int = 7                 # [§2.1] 6-DoF delta pose + 1 gripper

    # ---------------- 基础策略 π_b（冻结） ----------------
    # 基础策略：LIBERO-90 八任务 LoRA32 微调版 π0（最终第 30000 步）；base_lora_base 是未改动的 π0 基础权重目录，
    # 加载方式 = 基础权重 + adapter → merge_and_unload；预处理/归一化统计用该次训练保存的那份。
    # 设 base_lora_base=None 时 base_checkpoint 按完整 π0 检查点读取（旧的 pi0_libero_finetuned_v044 用这种方式）。
    base_checkpoint: str = "/root/disk/Residual-RL/runs/pi0_libero90_lora32/checkpoints/030000/pretrained_model"
    base_lora_base: str | None = "/root/disk/Residual-RL/data/libero90_8tasks/pi0_base_libero90_adapter"
    base_n_action_steps: int | None = None  # None=沿用检查点配置（50）；论文未给 π0 的重规划间隔

    # ---------------- 离线数据与 Cal-QL 预训练 ----------------
    offline_success_episodes: int = 50  # [S3] §4.1：每任务 50 条 π0 成功轨迹
    offline_max_attempts: int = 1000    # 收集离线成功轨迹的尝试上限（防止死循环）
    # 已采集好的基础策略成功轨迹目录（collect_base_data.py 的输出，task_XX/ep_*.npz）。该任务目录里有足够条数就直接读，
    # 取尝试序号最小的 offline_success_episodes 条；不够或设为 None 则回退为训练开头现场采集。
    offline_dir: str | None = "/root/disk/Residual-RL/data/lora32_success_libero90"
    calql_steps: int = 20000            # [DOC] 预训练步数论文未给；v6 / v7 都用 20000
    calql_impl: str = "official"        # 默认 v7："official" 见下；"v6" = 有限候选、无重要性修正、LogMeanExp（v6 原始实现）；
                                        # "official" = 按 Cal-QL 官方源码恢复（pld/calql_restore_6d.py）：原始 6D 动作坐标的重要性修正、
                                        # 边界截断候选权重为 0、LogSumExp、预训练 TD 取 10 个候选的最大值、预训练用 Adam 且不裁剪梯度、
                                        # 预训练温度用官方损失形式（目标熵 −6）；在线保守项也用同一实现
    calql_max_target_backup: bool = True  # 仅 calql_impl=official：预训练 TD 取 calql_n_actions 个候选的最大值（官方默认）；False = 单候选（实验 B）
    calql_alpha: float = 0.5            # 预训练阶段 Cal-QL 保守系数 λ_C（与在线 online_calql_alpha 同为 0.5；论文图 14 测过 α∈{0,0.5,1}）
    calql_n_actions: int = 10           # [DOC] Cal-QL 官方默认：每个状态采 10 个候选动作
    calql_temp: float = 1.0             # [DOC] Cal-QL 官方默认 LogSumExp 温度
    calql_target_entropy: float | None = None  # 已不用（Cal-QL 不再有独立 π_pre，候选动作由残差 Actor 生成）；保留只为兼容旧配置
    calql_save_steps: str | None = None # 逗号分隔的步数，在这些 Cal-QL 步额外保存 critic_calql_<N/1000>k.pt，例如 "10000,20000"
    calql_init: str | None = None       # 异步训练用：直接读取这个 Cal-QL 检查点作为初始化（不再预训练）

    # ---------------- 异步 Actor–Learner（train_pld_async.py） ----------------
    sync_every: int = 4                 # Learner 每完成这么多次 learner 迭代（C→C→A）就把残差 Actor 参数发布给采集进程
    queue_maxsize: int = 4096           # Actor→Learner 队列容量（条消息）；满了 Actor 会等，防止图像在队列里积压
    max_msgs_per_iter: int = 512        # Learner 每轮最多先收这么多条消息再做一次更新，避免一直收数据不训练
    learner_wait_new_data: bool = False # True：每次 learner 迭代前必须有新转移（没有就等）；False：不等，同一 buffer 上重新抽样继续更新，新转移到了就并入

    # ---------------- 在线 RL ----------------
    total_env_steps: int = 250_000      # [S3] 图 5：250k actor steps
    warmup_episodes: int = 100          # [T5] Warmup episodes = 100，期间只用 π_b 采集
    probe_max_frac: float = 0.4         # [DOC] base-policy probing 最长前缀占回合上限的比例（图 4 最大 40%）
    probe_during_warmup: bool = False   # [DOC] warmup 期间不做 probing
    learner_start: int = 128            # [DOC] 在线 buffer 至少有这么多条才开始梯度更新（v8 用 1：Warmup 一开始就学习）
    online_fill_from_offline: bool = False  # v8：在线 buffer 不足 batch 的在线份额（128）时，不足部分从离线 buffer 补齐，总数仍为 batch_size
                                            # （在线部分不放回抽样）；False = 在线份额总是从在线 buffer 有放回抽满
    learner_during_warmup: bool = False # Warmup 期间是否做梯度更新；False = Warmup 期间所有网络都不更新
    max_updates_per_env_step: float = 4.0  # 异步版：Learner 迭代次数 ≤ 该值 × Warmup 结束后的环境步数（≤0 表示不限）
    online_calql_alpha: float = 0.5     # 在线 Critic 损失里 Cal-QL 保守项的系数 λ_C（0 = 纯 TD）
    online_mc_calibration: bool = True  # 在线回合结束时回填真实蒙特卡洛回报作为校准下界 G（成功回合 G_t=γ^(T−1−t)，失败回合 0）；
                                        # False = 在线样本一律 G=0（v6 原始做法）
    updates_per_env_step: int = 1       # [DOC] 串行实现：每个环境步做几轮 learner 更新（论文为异步，图 15 显示不敏感）

    # ---------------- Table 5 训练超参数 ----------------
    batch_size: int = 256               # [T5]
    buffer_capacity: int = 250_000      # [T5]
    offline_ratio: float = 0.5          # [S3]/[A1] 离线、在线等量采样
    discount: float = 0.99              # [T5]
    grad_clip_norm: float = 1.0         # [T5]
    lr: float = 3e-4                    # [T5]
    weight_decay: float = 0.01          # [DOC] AdamW 的权重衰减论文未给，取 PyTorch 默认
    reward_bias: float = 0.0            # [T5]
    critic_actor_ratio: int = 2         # [T5]
    otf_ratio: int = 1                  # [T5] On-the-fly ratio
    backup_entropy: bool = False        # [S3] 式 (2) 的 TD 目标不含熵项

    # ---------------- 残差策略 ----------------
    action_norm: str = "q01q99"         # v5：前 residual_dims 维在 π_b 训练数据的 q01/q99 归一化空间里加残差（"none" = 原始空间）
    residual_dims: int = 6              # 残差只作用于前几维；6 = 只改位置和旋转，夹爪（第 7 维）直接用 π_b 的值
                                        # （robosuite 的 Panda 夹爪只看正负号，±ξ 的残差翻不了 ±1 的号）
    target_entropy: float | None = None # [T5] None → -residual_dims/2（残差动作的维数）
    entropy_space: str = "u"            # v5：log π/熵定义在 u=tanh(z) 上（不含 ξ 缩放）；"residual" = 定义在 a_δ=ξ·u 上（含 −k·ln ξ）
    init_temperature: float = 1.0       # [T5]
    action_scale: float = 0.5           # [T5] ξ
    actor_hidden_layers: int = 3        # [C.1] 3-layer MLP Gaussian policy
    log_std_min: float = -5.0           # [DOC]
    log_std_max: float = 2.0            # [DOC]
    actor_q_agg: str = "min"            # [DOC] Actor loss 中双 Q 的聚合（min / mean）
    # v8：夹爪混合残差（6 维连续机械臂残差 + 1 维越阈值夹爪残差）。π0 夹爪输出约 ±1（−1 打开，+1 关闭）。
    #   g_pre = g_b + ξ_g·tanh(z_g)，执行 g = +1（关闭）若 g_pre ≥ 0，否则 −1（打开）；
    #   Actor 用精确越阈概率 p_close = P(g_pre ≥ 0) 对 Q(关闭)/Q(打开) 求期望，夹爪熵为 Bernoulli 熵（独立温度 α_g）。
    #   False = v7 及以前：夹爪直接用 π_b 的值。
    gripper_residual: bool = False
    gripper_scale: float = 1.2          # ξ_g；|g_b|≈1，ξ_g>1 才能越过 0；1.2 对应 [0,1] 约定下的 0.6
    gripper_target_entropy: float = 0.008  # 夹爪 Bernoulli 熵目标（nats）；0.008 ≈ 每步翻转概率 0.1%（夹住 50 步不误翻约 95%）
    gripper_init_temperature: float = 0.01  # α_g 初值；Bernoulli 熵最大只有 ln2，α_g=1 时熵奖励远大于 Q 差，会把翻转概率推向 50%
    gripper_init_log_std: float = -1.0  # 夹爪维 log σ 输出层偏置的初值：σ≈0.37，随机初始化时每步翻转概率 < 0.1%

    # ---------------- Critic ----------------
    num_q: int = 2                      # [T5] Q functions ensemble
    tau: float = 0.005                  # [T5] target update rate
    critic_hidden_layers: int = 2       # [DOC]

    # ---------------- 网络结构 ----------------
    visual_encoder: str = "resnet10"    # [T5] ResNetV1-10
    resnet_weights: str | None = "auto" # [T5] 预训练 ResNetV1-10；"auto"=<仓库>/assets/resnet10（helper2424/resnet10@b96bcce）；None=随机初始化（只用于 smoke）
    freeze_encoder: bool = True         # [DOC] 冻结预训练骨干，只训练池化与投影
    hidden_dim: int = 256               # [T5]
    latent_dim: int = 256               # [T5]
    num_spatial_features: int = 8       # [DOC] SERL spatial learned embeddings
    state_embed_dim: int = 64           # [DOC]
    q_dropout: float = 0.0              # [T5]
    activation: str = "tanh"            # [T5]
    layer_norm: bool = True             # [T5]

    # ---------------- 运行 ----------------
    device: str = "cuda"
    seed: int = 0
    out_dir: str = "runs/pld_default"
    log_every: int = 1000
    save_every: int = 25_000
    success_window: int = 100           # [S3] 图 5：100 个回合的滑动平均成功率

    extra: dict = field(default_factory=dict)

    def resolved_target_entropy(self) -> float:
        return -self.residual_dims / 2.0 if self.target_entropy is None else self.target_entropy

    def policy_dims(self) -> int:
        """残差 Actor 输出的高斯维数：机械臂 residual_dims 维，夹爪混合残差时再加 1 维。"""
        return self.residual_dims + (1 if self.gripper_residual else 0)

    def resolved_calql_target_entropy(self) -> float:
        return -float(self.action_dim) if self.calql_target_entropy is None else self.calql_target_entropy

    def to_dict(self) -> dict:
        return asdict(self)
