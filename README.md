# PLD-SDG

PLD（Probe, Learn, Distill）第一阶段 Residual Policy Learning 的独立复现，v6 版本。
不使用 PLD 作者仓库；基础策略是 LIBERO-90 上 LoRA 微调的 π0（LeRobot）。

全部公式（与代码逐项对应）见 [docs/PLD_第一阶段_代码公式全流程_v6.md](docs/PLD_第一阶段_代码公式全流程_v6.md)。

## 流程

1. **离线数据**：π0 采 50 条成功轨迹（`collect_base_data.py`，π0 每 50 步推理一次）。
2. **Cal-QL 预训练**（`train_pld.py --stop-after calql`，20000 步）：Critic 与一个**临时残差 Actor**（及其温度）一起训练；TD 的下一步动作和保守项的策略候选都由「π0 + 临时残差」生成。
3. **Warmup**：100 个完整回合只用 π0 采集，成功与失败都进在线 buffer，不做任何梯度更新。
4. **在线 RL**（`train_pld_async.py`，异步）：Actor 进程负责 π0 + 残差交互，Learner 进程负责更新。在线残差 Actor 随机初始化，在线温度从 1.0 开始；保留 Cal-QL 的 Critic 和 Target Critic。

## v6 的主要设置

| 项 | 设置 |
|:--|:--|
| 残差维数 | 前 6 维（位置、旋转）；夹爪直接用 π0 的值 |
| 残差空间 | π0 训练数据的 q01/q99 归一化空间：$\bar a=\mathrm{clip}(\mathcal N^{-1}(\mathcal N(a_b)+\xi u),-1,1)$，$\xi=0.5$ |
| 熵 | 定义在 $u=\tanh z$ 空间，目标熵 $-3$ |
| TD 目标 | $y=r+\gamma(1-d)\min_i Q'_i(x^+,\tilde a^+)$，不含熵项 |
| 超时 | 400 步未成功按失败终止（$d=1$） |
| Cal-QL 保守项 | 三组候选（6 维随机 / 当前策略 / 下一策略，各 10 个），策略候选用 $\max(Q,G)$ 校准，无重要性修正，LogMeanExp；预训练与在线系数都是 0.5（`--online-calql-alpha 0` 可关掉在线保守项） |
| 校准下界 $G$ | 离线：成功轨迹的 MC 回报。在线：回合结束时回填真实 MC 回报（成功回合 $G_t=\gamma^{T-1-t}$，失败 / 超时回合为 0；`--online-mc-calibration false` 回到在线一律 $G=0$ 的 v6 原始做法） |
| 采样 | 每次更新 128 离线 + 128 在线，Critic : Actor = 2 : 1，每次 Critic 更新后 Polyak（τ = 0.005） |
| 异步 | Learner 每 4 轮迭代向 Actor 进程同步一次参数；更新轮数 ≤ 4 × Warmup 后的环境步数 |
| Probing | 在线回合前 $p\sim U\{0,\dots,160\}$ 步只用 π0，不入库、不计入 250k 预算 |
| 其余 | Table 5：batch 256、buffer 250k、γ 0.99、lr 3e-4、AdamW、梯度裁剪 1.0、ResNetV1-10（冻结骨干）、隐藏/潜在维 256、Tanh、LayerNorm |

所有超参数及来源注释在 `pld/config.py`，都能用命令行覆盖（字段名下划线换成短横线）。

Cal-QL 有两种实现，用 `--calql-impl` 选择（在线阶段加载检查点时会检查两边一致）：

- `v6`（默认）：有限候选、无重要性修正、LogMeanExp；预训练 TD 取 1 个候选；预训练用 AdamW（带梯度裁剪）。
- `official`（v7）：按 Cal-QL 官方源码恢复（`pld/calql_restore_6d.py`）：在原始 6D 动作坐标里做重要性修正（随机候选在环境完整动作空间 $[-1,1]^6$ 均匀采样，加 $6\ln2$；策略候选减去执行动作的真实对数密度，截到边界的候选权重为 0）、LogSumExp、预训练 TD 取 10 个候选的最大值、预训练用 Adam（3e-4 / 1e-4 / 1e-4）且不裁剪梯度、预训练温度用官方损失形式（目标熵 −6）。在线保守项也用同一实现。
  `--calql-max-target-backup false` 把预训练 TD 改成单候选（实验 B，我们的变体），其余与 official 相同。
  注意：残差策略只覆盖 π0 动作附近约 $5	imes10^{-6}$ 的动作空间体积，随机候选几乎不落在其中，所以这不是全动作空间积分的无偏估计；而且 Task 1 上最大值 backup 会让预训练 Q 持续发散（见 `diag_calql_official.py`）。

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
# Cal-QL 预训练（20000 步，存 1k/5k/10k/15k/20k）
python -u train_pld.py --suite libero_90 --task-id 1 --seed 0 --out-dir runs/v6/calql_task1 \
    --device cuda --calql-steps 20000 --calql-save-steps 1000,5000,10000,15000,20000 --stop-after calql

# 在线阶段（异步）
python -u train_pld_async.py --suite libero_90 --task-id 1 --seed 0 --out-dir runs/v6/task1_seed0 \
    --device cuda --calql-init runs/v6/calql_task1/critic_calql.pt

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
