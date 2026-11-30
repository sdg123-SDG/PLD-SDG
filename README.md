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
| 采样 | 每次更新 128 离线 + 128 在线，Critic : Actor = 2 : 1，每次 Critic 更新后 Polyak（τ = 0.005） |
| 异步 | Learner 每 4 轮迭代向 Actor 进程同步一次参数；更新轮数 ≤ 4 × Warmup 后的环境步数 |
| Probing | 在线回合前 $p\sim U\{0,\dots,160\}$ 步只用 π0，不入库、不计入 250k 预算 |
| 其余 | Table 5：batch 256、buffer 250k、γ 0.99、lr 3e-4、AdamW、梯度裁剪 1.0、ResNetV1-10（冻结骨干）、隐藏/潜在维 256、Tanh、LayerNorm |

所有超参数及来源注释在 `pld/config.py`，都能用命令行覆盖（字段名下划线换成短横线）。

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
| `collect_base_data.py` | 用 π0 采集成功轨迹 |
| `diag_calql.py` | Cal-QL 诊断：TD 与保守项对 Q 整体平移的方向导数、梯度夹角 |
| `smoke_real.py` | 真实 π0 + LIBERO 接口检查 |
| `plot_fig5.py`、`plot_v5v6.py` | 画成功率曲线 |
| `tests/test_pld_math.py` | 13 个单元测试 |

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
