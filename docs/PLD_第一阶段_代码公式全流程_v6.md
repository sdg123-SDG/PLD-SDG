# PLD 第一阶段：代码实际执行的全部公式（v6，Task 1）

## 相对 v4 的改动一览

| 项目 | v4 | v6 |
|---|---|---|
| 加残差的空间 | 环境原始动作空间 | π0 训练数据的 q01/q99 归一化空间（前 6 维） |
| Cal-QL 的策略 | 在线残差 Actor，冻结 | 独立的临时残差 Actor $\pi_{\mathrm{pre},\delta}$，参与训练（SAC）+ 自己的温度 |
| 在线残差 Actor | 沿用 Cal-QL 期间那一个 | Cal-QL 期间不参与，保持随机初始化进入在线阶段 |
| 保守项 | 7 维随机候选 + 截断概率的重要性修正 + LogSumExp | 6 维随机候选（夹爪 = $a_b$）+ 无重要性修正 + LogMeanExp |
| 熵空间 | 缩放后 $a_\delta=\xi u$ | 未缩放 $u=\tanh z$ |
| 超时 | 不终止，继续 bootstrap | 失败终止，$d=1$ |
| 预训练保守系数 | 0.5 | 0.5（不变） |

## 0. 符号与数值

$$
D=7\ (\text{动作维数}),\qquad k=6\ (\text{加残差的维数；第 7 维夹爪不加}),\qquad \xi=0.5
$$

$$
\gamma=0.99,\quad \tau=0.005,\quad B=256,\quad K=10,\quad \lambda_{\mathrm{pre}}=0.5,\quad \lambda_{\mathrm{on}}=0.5
$$

$$
\alpha_0=\alpha_{\mathrm{pre},0}=1,\qquad \bar{\mathcal H}=-\tfrac{k}{2}=-3,\qquad \eta=3\times10^{-4},\qquad \text{AdamW weight decay}=0.01\ (\text{两个温度为 }0),\qquad \|\nabla\|_{\max}=1
$$

$$
T_{\max}=400,\qquad H=50\ (\pi_0\ \text{动作块}),\qquad N_{\mathrm{off}}=50,\qquad N_{\mathrm{CalQL}}=20000,\qquad N_{\mathrm{warm}}=100,\qquad T_{\mathrm{budget}}=250000
$$

## 1. 观测、奖励、终止（`envs.py`、`rollout.py`）

$$
x_t=\big(I^{\mathrm{agent}}_t,\ I^{\mathrm{wrist}}_t,\ s_t\big),\qquad I\in\{0,\dots,255\}^{128\times128\times3}\ (\text{旋转 }180^\circ),\qquad
s_t=\big[p^{\mathrm{eef}}_t,\ \mathrm{axisangle}(q^{\mathrm{eef}}_t),\ q^{\mathrm{grip}}_t\big]\in\mathbb R^{8}
$$

$$
r_t=\mathbb 1\big[\mathrm{success}(x_{t+1})\big]
$$

$$
d_t=\mathbb 1\big[\mathrm{success}(x_{t+1})\ \lor\ \text{env done}\ \lor\ t+1\ge T_{\max}\big]
$$

| 情况 | $r_t$ | $d_t$ | $y_t$ |
|---|---|---|---|
| 普通一步 | 0 | 0 | $\gamma\min_i Q'_i(x_{t+1},\tilde a_{t+1})$ |
| 成功终止 | 1 | 1 | 1 |
| 超时（第 400 步仍未成功） | 0 | 1 | 0 |

## 2. 动作空间（`action_space.py`，`PLDAgent.to_norm / to_raw / constrain`）

取 π0 训练数据动作统计的前 $k$ 维分位数：

$$
q_{01},\ q_{99}\in\mathbb R^{6},\qquad \Delta=q_{99}-q_{01}
$$

$$
q_{01}=[-0.458,\,-0.641,\,-0.726,\,-0.083,\,-0.125,\,-0.092],\qquad q_{99}=[0.712,\,0.656,\,0.817,\,0.081,\,0.121,\,0.128]
$$

归一化与反归一化（逐维，不截断）：

$$
\mathcal N(a)=2\,\frac{a-q_{01}}{\Delta}-1,\qquad \mathcal N^{-1}(n)=\frac{n+1}{2}\,\Delta+q_{01}
$$

存储空间 $\mathcal S$（Buffer、Critic、残差 Actor 看到的动作）：

$$
\mathcal S(a)=\big[\ \mathcal N(a^{1:6})\ ;\ a^{7}\ \big]
$$

与实际执行一致的动作约束（返回 $\mathcal S$ 空间动作）：

$$
\mathcal C\big(n^{1:6},\,g\big)=\Big[\ \mathcal N\big(\mathrm{clip}(\mathcal N^{-1}(n^{1:6}),-1,1)\big)\ ;\ \mathrm{clip}(g,-1,1)\ \Big]
$$

残差 $u$ 对应的原始控制幅度：

$$
a^{\mathrm{raw}}_{\delta,l}=\frac{\Delta_l}{2}\,\xi\,u_l,\qquad \frac{\xi\Delta}{2}=[0.293,\,0.324,\,0.386,\,0.041,\,0.061,\,0.055]
$$

## 3. 基础策略 π0 的动作块（`rollout.py`）

π0 在回合开始和每次队列取空时，用当时的观测推理一次：

$$
A=\pi_b(o_{t_0},g)\in\mathbb R^{50\times7},\qquad a_{b,t}=A_{\,t-t_0},\quad t_0\le t<t_0+50
$$

下一步基础动作在执行完第 $t$ 步后立刻取（块边界时就是用 $x_{t+1}$ 重新推理的第一个）：

$$
a_{b,t+1}=\begin{cases}\pi_b\ \text{队列中的下一个动作}, & d_t=0\\ \mathbf 0, & d_t=1\end{cases}
$$

## 4. 实际执行的动作

离线采集、Warmup、probing 前缀：

$$
\bar a_t=\mathrm{clip}(a_{b,t},-1,1)
$$

在线 RL（残差参与，`PLDAgent.act`）：

$$
\hat a_{b,t}=\mathcal S(a_{b,t}),\qquad (\mu_t,\ \log\sigma_t)=f_{\theta_\delta}\big(x_t,\hat a_{b,t}\big)\in\mathbb R^{6}\times\mathbb R^{6},\qquad \log\sigma_t\leftarrow\mathrm{clip}(\log\sigma_t,-5,2)
$$

$$
z_t=\mu_t+\sigma_t\odot\varepsilon_t,\quad \varepsilon_t\sim\mathcal N(0,I_6),\qquad u_t=\tanh(z_t)
$$

$$
\hat a_t=\mathcal C\big(\hat a_{b,t}^{1:6}+\xi u_t,\ \hat a_{b,t}^{7}\big),\qquad
\bar a_t=\big[\ \mathcal N^{-1}(\hat a_t^{1:6})\ ;\ \hat a_t^{7}\ \big]=\Big[\ \mathrm{clip}\big(a_{b,t}^{1:6}+\tfrac{\Delta}{2}\xi u_t,-1,1\big)\ ;\ \mathrm{clip}(a^{7}_{b,t},-1,1)\ \Big]
$$

当 $u_t=0$ 时 $\bar a_t=\mathrm{clip}(a_{b,t})$，与 π0 原样一致。

## 5. 网络（`networks.py`）

冻结的 ResNet-10 骨干（所有头部共用）：

$$
\Phi_v=\mathrm{ResNet10}\Big(\tfrac{I_v/255-m}{\sigma_{\mathrm{IN}}}\Big)\in\mathbb R^{512\times4\times4},\qquad v\in\{\mathrm{agent},\mathrm{wrist}\}
$$

每个头部（Critic 1、Critic 2、两个 Target、在线残差 Actor、临时残差 Actor）各自一套观测编码：

$$
h_v[c,f]=\sum_{i,j}\Phi_v[c,i,j]\,K_v[c,i,j,f],\quad f=1..8,\qquad
e_v=\tanh\big(\mathrm{LN}(W_v\,\mathrm{vec}(h_v)+b_v)\big)\in\mathbb R^{256}
$$

$$
e_s=\tanh\big(\mathrm{LN}(W_s s+b_s)\big)\in\mathbb R^{64},\qquad o=[e_{\mathrm{agent}},e_{\mathrm{wrist}},e_s]\in\mathbb R^{576}
$$

$$
\mathrm{L}(h)=\tanh\big(\mathrm{LN}(Wh+b)\big)
$$

Critic（两个独立，各 2 层 256；动作输入为 $\mathcal S$ 空间 7 维）：

$$
Q_i(x,\hat a)=w_i^\top\,\mathrm L\big(\mathrm L([o_i,\hat a])\big)+c_i\in\mathbb R,\qquad i=1,2
$$

残差 Actor（在线 $\theta_\delta$ 与临时 $\theta_{\mathrm{pre}}$ 结构相同、参数独立；3 层 256；输入 $\mathcal S$ 空间基础动作）：

$$
g=\mathrm L\big(\mathrm L\big(\mathrm L([o,\hat a_b])\big)\big),\qquad \mu=W_\mu g+b_\mu\in\mathbb R^6,\qquad \log\sigma=\mathrm{clip}(W_\sigma g+b_\sigma,-5,2)\in\mathbb R^6
$$

## 6. 残差策略的对数概率与熵（$u=\tanh z$ 空间，不含 $\xi$）

$$
\log\pi(u\mid x,\hat a_b)=\sum_{l=1}^{6}\Big[\log\mathcal N(z_l;\mu_l,\sigma_l^2)-\log\big(1-\tanh^2 z_l\big)\Big]
$$

$$
\log\mathcal N(z_l;\mu_l,\sigma_l^2)=-\tfrac12\Big(\tfrac{z_l-\mu_l}{\sigma_l}\Big)^2-\log\sigma_l-\tfrac12\log 2\pi,\qquad
\log(1-\tanh^2 z)=2\big(\log2-z-\mathrm{softplus}(-2z)\big)
$$

$$
\hat{\mathcal H}=-\frac1B\sum_j\log\pi(u_j\mid x_j,\hat a_{b,j}),\qquad \bar{\mathcal H}=-3
$$

## 7. 数据与回报（`buffer.py`）

每条转移（动作都在 $\mathcal S$ 空间）：

$$
e_t=\big(x_t,\ \hat a_{b,t}=\mathcal S(a_{b,t}),\ \hat{\bar a}_t=\mathcal S(\bar a_t),\ r_t,\ x_{t+1},\ \hat a_{b,t+1}=\mathcal S(a_{b,t+1}),\ d_t,\ G_t\big)
$$

离线成功轨迹（50 条完整轨迹，含最后一条成功终止转移）：

$$
G_T=0,\qquad G_t=r_t+\gamma\,G_{t+1}
$$

在线转移（`online_mc_calibration=True`，默认）：在线回合结束时按这一回合入库部分的奖励回填

$$
G_t=r_t+\gamma G_{t+1},\qquad G_T=0\quad\Rightarrow\quad
G_t=\begin{cases}\gamma^{\,T-1-t}, & \text{成功回合}\\ 0, & \text{失败 / 超时回合}\end{cases}
$$

回合结束前，已入库的转移暂时 $G_t=0$。`online_mc_calibration=False` 时在线样本一律 $G_t\equiv0$（v6 最初那一轮训练用的是这个）。

## 8. 策略动作（Learner 内生成，不与环境交互）

记 $\pi$ 为当前使用的残差网络：Cal-QL 阶段 $\pi=\pi_{\mathrm{pre},\delta}$，在线阶段 $\pi=\pi_\delta$。

$$
\tilde a_j=\mathcal C\big(\hat a_{b,j}^{1:6}+\xi\tanh z_j,\ \hat a_{b,j}^{7}\big),\qquad z_j\sim\mathcal N\big(\mu_\pi(x_j,\hat a_{b,j}),\sigma^2_\pi(x_j,\hat a_{b,j})\big)
$$

$$
\tilde a_j^{+}=\mathcal C\big(\hat a_{b,j+}^{1:6}+\xi\tanh z_j^{+},\ \hat a_{b,j+}^{7}\big),\qquad z_j^{+}\sim\mathcal N\big(\mu_\pi(x_j^{+},\hat a_{b,j+}),\sigma^2_\pi(x_j^{+},\hat a_{b,j+})\big)
$$

（$\hat a_{b,j+}$ 即缓存的 $\mathcal S(a_{b,t+1})$。）

## 9. TD 目标（PLD 式 2，不含熵项，$M=1$）

$$
y_j=r_j+\gamma\,(1-d_j)\,\min_{i=1,2}Q'_i\big(x_j^{+},\tilde a_j^{+}\big)
$$

## 10. Cal-QL 保守项（预训练与在线共用，`calql_regularizer`）

每个 $j$ 三组候选，每组 $K=10$ 个，全部在当前状态 $x_j$ 上评估；候选生成不回传梯度：

$$
a^{R}_{jk}=\mathcal C\big(\nu_{jk},\ \hat a_{b,j}^{7}\big),\qquad \nu_{jk}\sim U([-1,1]^{6})\ (\text{归一化空间})
$$

$$
\tilde a_{jk}=\mathcal C\big(\hat a_{b,j}^{1:6}+\xi\tanh z_{jk},\ \hat a_{b,j}^{7}\big),\qquad z_{jk}\sim\pi(\cdot\mid x_j,\hat a_{b,j})
$$

$$
\tilde a^{+}_{jk}=\Big[\ \mathcal C\big(\hat a_{b,j+}^{1:6}+\xi\tanh z^{+}_{jk},\cdot\big)^{1:6}\ ;\ \mathrm{clip}(\hat a_{b,j}^{7},-1,1)\ \Big],\qquad z^{+}_{jk}\sim\pi(\cdot\mid x_j^{+},\hat a_{b,j+})
$$

（下一状态候选的夹爪固定为当前 $\hat a_{b,j}^{7}$。）

$$
Z^{R}_{ijk}=Q_i(x_j,a^R_{jk}),\qquad
Z^{C}_{ijk}=\max\big(Q_i(x_j,\tilde a_{jk}),\,G_j\big),\qquad
Z^{N}_{ijk}=\max\big(Q_i(x_j,\tilde a^{+}_{jk}),\,G_j\big)
$$

$$
\mathcal R_i=\frac1B\sum_{j=1}^{B}\Big[\log\Big(\frac1{3K}\sum_{m=1}^{3K}e^{Z_{ijm}}\Big)-Q_i(x_j,\hat{\bar a}_j)\Big]
$$

## 11. Critic 损失与更新（两个阶段同一形式）

$$
\mathcal L_{\mathrm{TD},i}=\frac1B\sum_{j=1}^{B}\big(Q_i(x_j,\hat{\bar a}_j)-y_j\big)^2
$$

$$
\mathcal L_Q=\frac12\sum_{i=1}^{2}\Big(\mathcal L_{\mathrm{TD},i}+\lambda\,\mathcal R_i\Big),\qquad
\lambda=\begin{cases}\lambda_{\mathrm{pre}}=0.5 & \text{Cal-QL（}B=256\text{ 全部离线，}\pi=\pi_{\mathrm{pre},\delta}\text{）}\\ \lambda_{\mathrm{on}}=0.5 & \text{在线（128 离线 + 128 在线，}\pi=\pi_\delta\text{）}\end{cases}
$$

$$
\psi\leftarrow\mathrm{AdamW}\big(\psi,\ \mathrm{clipnorm}(\nabla_\psi\mathcal L_Q,1)\big),\qquad
\psi'_i\leftarrow(1-\tau)\,\psi'_i+\tau\,\psi_i\quad(\text{每次 Critic 更新后})
$$

## 12. 残差 Actor 损失与温度（两个阶段同一形式，各用各的参数）

$$
\mathcal L_\pi=\frac1B\sum_{j=1}^{B}\Big[\operatorname{sg}(\alpha)\,\log\pi(u_j\mid x_j,\hat a_{b,j})-\min_{i=1,2}Q_i(x_j,\tilde a_j)\Big]
$$

（$\tilde a_j$ 重参数化生成；Critic 参数固定，对动作的梯度保留；被 $\mathcal C$ 截到边界的维没有梯度。）

$$
\theta\leftarrow\mathrm{AdamW}\big(\theta,\ \mathrm{clipnorm}(\nabla_\theta\mathcal L_\pi,1)\big)
$$

$$
\mathcal L_\alpha=\alpha\,\operatorname{sg}\big(\hat{\mathcal H}-\bar{\mathcal H}\big),\qquad \alpha=e^{\ell},\qquad
\ell\leftarrow\mathrm{AdamW}\Big(\ell,\ \frac{\partial\mathcal L_\alpha}{\partial\ell}=\alpha(\hat{\mathcal H}-\bar{\mathcal H})\Big)
$$

| 阶段 | Actor 参数 $\theta$ | 温度 $\ell$ | 用于 TD / 保守项的 $\pi$ |
|---|---|---|---|
| Cal-QL | $\theta_{\mathrm{pre}}$（更新） | $\ell_{\mathrm{pre}}$（更新，初值 0） | $\pi_{\mathrm{pre},\delta}$ |
| Warmup | 都不更新 | 都不更新 | — |
| 在线 RL | $\theta_\delta$（更新，从随机初始化开始） | $\ell$（更新，初值 0） | $\pi_\delta$ |

## 13. 一次更新

Cal-QL 一步（同一个离线 batch，`calql_step`）：

$$
\mathcal B\sim\mathcal D_{\mathrm{off}}^{(256)}\ \to\ \underbrace{\mathcal L_Q\to\psi,\ \psi'}_{\text{① Critic}}\ \to\ \underbrace{\mathcal L_\pi\to\theta_{\mathrm{pre}}}_{\text{② 临时 Actor}}\ \to\ \underbrace{\mathcal L_\alpha\to\ell_{\mathrm{pre}}}_{\text{③ 预训练温度}}
$$

在线一次 Learner 迭代（每次重新抽样）：

$$
\underbrace{\mathcal B^{(1)}\to\mathcal L_Q\to\psi,\psi'}_{\text{第一次双 Critic 联合更新}}\ \to\
\underbrace{\mathcal B^{(2)}\to\mathcal L_Q\to\psi,\psi'}_{\text{第二次双 Critic 联合更新}}\ \to\
\underbrace{\mathcal B^{(3)}\to\mathcal L_\pi\to\theta_\delta;\ \mathcal L_\alpha\to\ell}_{\text{Actor + 温度}},\qquad
\mathcal B^{(n)}=\mathcal B_{\mathrm{off}}^{(128)}\cup\mathcal B_{\mathrm{on}}^{(128)}
$$

## 14. 阶段与调度

阶段 1：离线数据——$N_{\mathrm{off}}=50$ 条 π0 成功轨迹（每 50 步推理一次），$\bar a_t=\mathrm{clip}(a_{b,t})$，按 §7 转到 $\mathcal S$ 空间存入离线 buffer。

阶段 2：Cal-QL，$n=1,\dots,20000$，每步执行 §13 的 ①②③；在线 $\theta_\delta$、$\ell$ 不参与。结束时保留 $\psi,\psi'$，丢弃 $\theta_{\mathrm{pre}},\ell_{\mathrm{pre}}$ 不用。

阶段 3：Warmup——100 个完整回合，$\bar a_t=\mathrm{clip}(a_{b,t})$，不做 probing，成功与失败都写入在线 buffer，不做任何梯度更新。

阶段 4：在线 RL（异步：Actor 进程交互，Learner 进程更新）。每回合 probing 长度：

$$
p\sim U\{0,1,\dots,\lfloor0.4\,T_{\max}\rfloor\}=U\{0,\dots,160\}
$$

前 $p$ 步 $\bar a_t=\mathrm{clip}(a_{b,t})$，不入库、不计入 $T_{\mathrm{env}}$；之后每步执行 §4 的残差动作，每条转移立刻送给 Learner 写入在线 buffer。

更新次数上限、参数同步与结束条件：

$$
n_{\mathrm{iter}}\le 4\,\big(T_{\mathrm{env}}-T_{\mathrm{warm}}\big),\qquad
\theta_\delta^{\mathrm{Actor\,进程}}\leftarrow\theta_\delta^{\mathrm{Learner}}\ \ \text{每 }4\text{ 次迭代},\qquad
T_{\mathrm{env}}=250000\ (\text{入库步数，含 Warmup，不含 probing})
$$

（$n_{\mathrm{iter}}$ 的实际值由 Learner 速度决定，上式只是上限；Learner 不等新数据，在当前 buffer 上重新抽样。）

## 15. 记录的指标

$$
\mathrm{SR}_{\mathrm{win}}=\frac1{100}\sum_{e=E-99}^{E}\mathbb 1[\text{success}_e],\qquad
\mathrm{SR}^{\mathrm{excl.probe}}_{\mathrm{win}}=\frac1{100}\sum_{e=E-99}^{E}\mathbb 1[\text{success}_e\land\lnot\,\text{probe\_success}_e]
$$

$$
\mathrm{SR}_{\mathrm{takeover}}=\frac{\sum_{e\in W}\mathbb 1[\text{success}_e]}{|W|},\qquad W=\text{最近 100 个 RL 阶段、且 probing 前缀内未成功的回合}
$$

$$
T_{\mathrm{all}}=\sum_e\text{steps}_e\ (\text{含 probing 的真实交互步数})
$$

Cal-QL 每 1000 步额外记录：

$$
\overline{Q(x,\hat{\bar a})},\quad \overline{Q(x,a^R)},\quad \overline{Q(x,\tilde a)},\quad \bar G,\quad \bar y,\quad \mathcal L_{\mathrm{TD}},\quad \mathcal R,\quad
\Pr\big[Q(x,\tilde a)<G\big],\quad \Big\|\frac{\partial\min_iQ_i(x,\hat{\bar a})}{\partial\hat{\bar a}^{1:6}}\Big\|,\quad \hat{\mathcal H}_{\mathrm{pre}},\ \alpha_{\mathrm{pre}}
$$
