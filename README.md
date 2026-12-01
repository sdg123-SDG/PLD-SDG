# PLD-SDG

PLD（Probe, Learn, Distill）第一阶段 Residual Policy Learning 的独立复现，当前默认配置为 v7。
不使用 PLD 作者仓库；基础策略是 LIBERO-90 上 LoRA 微调的 π0（LeRobot）。

全部公式（与代码逐项对应）见 [docs/PLD_第一阶段_代码公式全流程_v7.md](docs/PLD_第一阶段_代码公式全流程_v7.md)；v6 的版本见 [docs/PLD_第一阶段_代码公式全流程_v6.md](docs/PLD_第一阶段_代码公式全流程_v6.md)。

## 流程

1. **离线数据**：π0 采 50 条成功轨迹（`collect_base_data.py`，π0 每 50 步推理一次）。
2. **Cal-QL 预训练**（`train_pld.py --stop-after calql`，20000 步）：Critic 与一个**临时残差 Actor**（及其温度）一起训练；TD 的下一步动作和保守项的策略候选都由「π0 + 临时残差」生成。
3. **Warmup**：100 个完整回合只用 π0 采集，成功与失败都进在线 buffer，不做任何梯度更新。
4. **在线 RL**（`train_pld_async.py`，异步）：Actor 进程负责 π0 + 残差交互，Learner 进程负责更新。在线残差 Actor 随机初始化，在线温度从 1.0 开始；保留 Cal-QL 的 Critic 和 Target Critic。

## v8（`v8` 分支，用开关启用，默认值仍是 v7）

| 项 | v7 | v8 | 开关 |
|---|---|---|---|
| Warmup 期间更新 | 不更新 | Critic 与残差 Actor 从 Warmup 开始就更新 | `--learner-during-warmup true --learner-start 1` |
| 在线份额不足 128 | 在线 buffer 有放回抽满 | 在线全部不放回取出，不足部分从离线补，总数仍 256 | `--online-fill-from-offline true` |
| 在线 Critic | TD + 0.5·R | 只用 TD | `--online-calql-alpha 0` |
| π0 执行步数 | 每次推理执行 50 步 | 推理 50 步、执行前 20 步 | `--base-n-action-steps 20` |
| 基础策略 | LoRA32 第 30000 步 | LoRA32 续训到第 50000 步（学习率保持 2.5e-6） | `--base-checkpoint .../050000/pretrained_model` |
| 夹爪 | 直接用 π0 的值 | 7D 混合残差（见下） | `--gripper-residual true` |
| 日志 | Q 等为 256 条混合、最后一次迭代的值 | 离线 / 在线分开（`q_off`/`q_on`、`y_*`、`td_*`、`q1q2_*`、`mc_*`），按 1000 次迭代求平均 | 自动 |

夹爪混合残差（`pld/gripper.py`）。π0 夹爪输出约 ±1（−1 打开，+1 关闭）：

- 执行：$g_{\mathrm{pre}}=g_b+\xi_g\tanh z_g$，$\xi_g=1.2$；$g_{\mathrm{pre}}\ge0$ 执行 +1（关闭），否则 −1（打开）。机械臂 6 维与 q01/q99 归一化不变。
- 越阈概率：$c=-g_b/\xi_g$，$p_{\mathrm{close}}=\Phi\big((\mu_g-\operatorname{atanh}c)/\sigma_g\big)$（$c\le-1$ 为 1，$c\ge1$ 为 0）。
- Actor：$L=\alpha\log\pi_{\mathrm{arm}}-\alpha_g H(p)-\big[p_c\min_iQ_i(x,[\tilde a_{\mathrm{arm}},+1])+p_o\min_iQ_i(x,[\tilde a_{\mathrm{arm}},-1])\big]$，$H$ 为 Bernoulli 熵；夹爪温度 $\alpha_g$ 独立，初值 0.01，目标熵 0.008（约每步翻转 0.1%）。夹爪维初始 $\mu_g=0$、$\log\sigma_g=-1$，随机初始化时翻转概率 < 0.1%。
- Cal-QL：策略候选的 log 权重 = −(机械臂原始 6D 对数密度 + 夹爪执行命令的对数概率)；随机候选夹爪 {−1,+1} 等概率，修正项 $7\ln2$；临时残差 Actor 同样带夹爪残差和自己的 $\alpha_g$。
- 只用 π0 执行时（采集、Warmup）夹爪也按同一阈值转成 ±1。
- 测试：`tests/test_gripper_hybrid.py`（越阈概率对蒙特卡洛、四种开合情况、Actor/Critic 梯度、Cal-QL 权重、补齐采样）。

注意：在线不加 R 时，π0 从不翻转夹爪，"翻转"这一动作在在线阶段没有保守约束；看 `grip_flip_prob`、`grip_q_close_minus_open`。

```bash
CK=/root/disk/Residual-RL/runs/pi0_libero90_lora32/checkpoints/050000/pretrained_model
OFF=/root/disk/Residual-RL/data/lora32_50k_n20_grip_success_libero90
# 1. 离线数据（会同时记下失败回合，用于统计基础成功率）
python -u collect_base_data.py --task-ids 1 --per-task 50 --checkpoint $CK \
    --lora-base /root/disk/Residual-RL/data/libero90_8tasks/pi0_base_libero90_adapter \
    --n-action-steps 20 --gripper-residual true --out $OFF
# 2. Cal-QL 预训练
V8="--base-checkpoint $CK --base-n-action-steps 20 --gripper-residual true --offline-dir $OFF"
python -u train_pld.py --suite libero_90 --task-id 1 --seed 0 --out-dir runs/v8/calql_task1 --device cuda \
    --calql-save-steps 1000,5000,10000,15000,20000 --stop-after calql $V8
# 3. 在线
python -u train_pld_async.py --suite libero_90 --task-id 1 --seed 0 --out-dir runs/v8/task1_seed0 --device cuda \
    --calql-init runs/v8/calql_task1/critic_calql.pt $V8 \
    --learner-during-warmup true --learner-start 1 --online-fill-from-offline true --online-calql-alpha 0
```

## v7 的主要设置（默认）

| 项 | 设置 |
|:--|:--|
| 残差维数 | 前 6 维（位置、旋转）；夹爪直接用 π0 的值 |
| 残差空间 | π0 训练数据的 q01/q99 归一化空间：$\bar a=\mathrm{clip}(\mathcal N^{-1}(\mathcal N(a_b)+\xi u),-1,1)$，$\xi=0.5$ |
| 熵 | 定义在 $u=\tanh z$ 空间，目标熵 $-3$ |
| TD 目标 | 在线：$y=r+\gamma(1-d)\min_i Q'_i(x^+,\tilde a^+)$，单候选、不含熵项。Cal-QL 预训练：10 个候选取 $\max_m\min_i Q'_i$（官方默认） |
| 超时 | 400 步未成功按失败终止（$d=1$） |
| Cal-QL 保守项 | 三组候选（原始动作空间 6 维随机 / 当前策略 / 下一策略，各 10 个），策略候选用 $\max(Q,G)$ 校准；重要性修正（随机 $+6\ln2$，策略减去执行动作的原始 6D 对数密度，截到边界的权重为 0）；LogSumExp；预训练与在线系数都是 0.5 |
| Cal-QL 预训练 | 20000 步；Critic、临时残差 Actor、温度用独立 Adam（3e-4 / 1e-4 / 1e-4），不裁剪梯度，同一组参数上算梯度后一起更新；温度用官方损失形式，目标熵 −6 |
| 校准下界 $G$ | 离线：成功轨迹的 MC 回报。在线：回合结束时回填真实 MC 回报（成功回合 $G_t=\gamma^{T-1-t}$，失败 / 超时回合为 0；`--online-mc-calibration false` 回到在线一律 $G=0$ 的 v6 原始做法） |
| 采样 | 每次更新 128 离线 + 128 在线，Critic : Actor = 2 : 1，每次 Critic 更新后 Polyak（τ = 0.005） |
| 异步 | Learner 每 4 轮迭代向 Actor 进程同步一次参数；更新轮数 ≤ 4 × Warmup 后的环境步数 |
| Probing | 在线回合前 $p\sim U\{0,\dots,160\}$ 步只用 π0，不入库、不计入 250k 预算 |
| 其余（在线阶段） | Table 5：batch 256、buffer 250k、γ 0.99、lr 3e-4、AdamW、梯度裁剪 1.0、ResNetV1-10（冻结骨干）、隐藏/潜在维 256、Tanh、LayerNorm |

所有超参数及来源注释在 `pld/config.py`，都能用命令行覆盖（字段名下划线换成短横线）。

三个版本都在同一份代码里，用开关切换（在线阶段加载 Cal-QL 检查点时会检查实现一致）：

| 版本 | 参数 | Cal-QL 实现 |
|:--|:--|:--|
| **v7（默认）** | 无需额外参数 | `official`：按 Cal-QL 官方源码恢复（`pld/calql_restore_6d.py`），预训练 TD 取 10 个候选的最大值 |
| v7b | `--calql-max-target-backup false` | 同 v7，但预训练 TD 只取 1 个候选（我们的变体） |
| v6 | `--calql-impl v6` | 有限候选、无重要性修正、LogMeanExp；预训练 TD 取 1 个候选；预训练用 AdamW（带梯度裁剪） |

另：`--online-mc-calibration false` 回到在线一律 $G=0$（v6 最早那一轮的做法）。

注意：残差策略只覆盖 π0 动作附近约 $5\times10^{-6}$ 的动作空间体积，随机候选几乎不落在其中，所以 v7 的保守项不是全动作空间积分的无偏估计；Task 1 上 v7 的最大值 backup 会让预训练 Q 持续升高（20000 步时约 23，真实回报约 0.42），但进入在线阶段后很快回落（见 `diag_calql_official.py`、`plot_q.py`）。

两个保守系数分开控制：`--calql-alpha`（Cal-QL 预训练）和 `--online-calql-alpha`（在线 Critic）。只关在线保守项用 `--online-calql-alpha 0`，可以复用已有的 Cal-QL 检查点；关预训练保守项要用 `--calql-alpha 0` 在**新的输出目录**里重新训练 Cal-QL。

## 任务编号

`--task-id` 直接传给 LIBERO 的 `get_task()`（0 起始），与 PLD 论文附录 Table 4 的 Task 编号一致，不需要加减 1：

| Task | 指令（`smoke_real.py --list-tasks` 输出，与 Table 4 一致） |
|:--|:--|
| 1 | close the top drawer of the cabinet and put the black bowl on top of it |
| 2 | put the black bowl in the top drawer of the cabinet |
| 17 | stack the middle black bowl on the back black bowl |
| 21 | turn on the stove and put the frying pan on it |
| 33 | close the microwave |
| 34 | put the yellow and white mug to the front of the white mug |
| 46 | pick up the alphabet soup and put it in the basket |
| 47 | pick up the cream cheese box and put it in the basket |

## 防误用检查

- 离线数据必须正好 `offline_success_episodes`（默认 50）条成功轨迹：已有文件先全部用上，不够就现场补采，补不够直接报错，不会静默进入 Cal-QL。
- `offline_buffer.npz` 里存数据指纹（任务、π0 检查点、离线目录、动作归一化等）；`train_pld.py` 复用已有的 `critic_calql.pt`、`train_pld_async.py` 加载 `--calql-init` 时，都会和当前配置逐项比较，不一致直接报错并列出差异。
- 异步队列有容量上限（`--queue-maxsize`，满了 Actor 等待），Learner 每轮最多先收 `--max-msgs-per-iter` 条消息再更新。

## 文件

| 文件 | 内容 |
|:--|:--|
| `pld/config.py` | 全部超参数 |
| `pld/action_space.py` | q01/q99 归一化、存储空间转换 |
| `pld/networks.py` | ResNetV1-10 骨干、空间嵌入池化、Critic 集成、残差高斯 Actor、tanh 高斯采样 |
| `pld/agent.py` | Cal-QL 预训练一步（Critic + 临时残差 Actor + 温度）、在线 Critic / Actor / 温度更新、保守项、Polyak |
| `pld/buffer.py` | 离线 / 在线回放（帧环形存储、按步写入）、MC 回报、128+128 混合采样 |
| `pld/rollout.py` | 一个回合：π0 动作块队列、probing、残差交互、超时终止 |
| `pld/envs.py` | LIBERO 单任务环境、π0（基础权重 + LoRA adapter 合并）、smoke 用假环境 |
| `train_pld.py` | 离线数据 → Cal-QL（也可串行跑完在线阶段） |
| `train_pld_async.py` | Warmup + 异步在线 RL（Learner 主进程 + Actor 子进程） |
| `collect_base_data.py` | 用 π0 采集成功轨迹；默认读 config 里的 LoRA 设置、写到训练读取的 `offline_dir`，有任务没凑够会以非 0 退出 |
| `pld/runcheck.py` | 数据指纹与检查点配置一致性检查 |
| `diag_calql.py` | Cal-QL 诊断：TD 与保守项对 Q 整体平移的方向导数、梯度夹角（`--net pre` 用临时残差 Actor，即 v6；`--net online` 对应 v5） |
| `diag_rollout.py` | 用某个在线检查点按训练方式（随机残差 + probing）重跑回合，逐步记录物体、夹爪、子目标等状态 |
| `diag_v6.py` | 平台期诊断：Critic（Q、ΔQ、动作梯度、双 Q 分歧、TD）与残差 Actor（幅度、σ、熵、截断比例），分离线 / 在线成功 / 在线失败三组状态 |
| `diag_failures.py` | Task 1 失败回合归因（碗滑落、抽屉未关、抓取位置 / 时机错误等启发式规则），并为每个失败回合存 GIF |
| `diag_calql_official.py` | official 版 Cal-QL 诊断：TD 的最大值 backup 偏差、保守项各组权重与方向导数、残差策略支持域 |
| `plot_q.py` | Cal-QL 预训练与在线阶段的 Q 变化曲线 |
| `smoke_real.py` | 真实 π0 + LIBERO 接口检查（与正式训练同一 q01/q99 动作空间）；`--list-tasks` 列出任务指令 |
| `plot_runs.py` | 在线阶段曲线：整体成功率 vs 入库步数（不含 probing），残差接管后成功率 vs 真实交互步数（含 probing） |
| `plot_fig5.py` | 论文 Fig. 5 风格的 8 任务网格图 |
| `requirements.txt` | 实际跑通的依赖版本 |
| `tests/` | 15 个单元测试（含官方 Cal-QL 恢复版的概率变换、截断质量、LogSumExp 与梯度测试） |

## 运行

```bash
# Cal-QL 预训练（v7 默认，20000 步，存 1k/5k/10k/15k/20k）
python -u train_pld.py --suite libero_90 --task-id 1 --seed 0 --out-dir runs/v7/calql_task1 \
    --device cuda --calql-save-steps 1000,5000,10000,15000,20000 --stop-after calql

# 在线阶段（异步）
python -u train_pld_async.py --suite libero_90 --task-id 1 --seed 0 --out-dir runs/v7/task1_seed0 \
    --device cuda --calql-init runs/v7/calql_task1/critic_calql.pt

# v6：两条命令都加 --calql-impl v6；v7b：都加 --calql-max-target-backup false

# 不用 GPU 的冒烟测试
python train_pld.py --fake --device cpu --resnet-weights None --action-norm none --batch-size 32 \
    --buffer-capacity 4000 --max-episode-steps 30 --camera-size 64 --rl-image-size 64 \
    --offline-success-episodes 3 --calql-steps 20 --log-every 10 --stop-after calql --out-dir runs/smoke
```

## 不在仓库里的外部依赖

- π0 基础权重与 LoRA adapter、动作归一化统计：路径见 `PLDConfig.base_checkpoint` / `base_lora_base`。
- 预训练 ResNetV1-10：`helper2424/resnet10`（固定版本 `b96bcce`），放在 `assets/resnet10/model.safetensors`。
- PaliGemma tokenizer：`assets/paligemma_tokenizer/`（离线环境用）。
- LIBERO 环境与配置、离线成功轨迹（`offline_dir`）。

数据、权重、训练输出都不放进仓库（见 `.gitignore`）。

## 已知限制

- Cal-QL 保守项是有限候选、无重要性修正的变体（见公式文档 §10），不是原版 Cal-QL 的连续动作目标。
- 被环境边界截断的动作维对 Actor 没有梯度；日志里的 `clip_frac` / `pre_clip_frac` 是截断比例。夹爪不加残差，夹爪开合时机的错误纠正不了。
- `env_steps`（250k 预算）不含 probing 前缀；`env_steps_all` 是真实交互步数。论文 Actor Steps 的口径没有写明。
- 在线阶段不能断点续训：在线 buffer 不落盘，`ckpt_*.pt` 只用于评测或分析。
- 没有独立的评测入口；训练曲线的 100 回合窗口成功率不等于独立评测成功率。
- `torch.load(..., weights_only=False)`：只加载自己产生的检查点。
