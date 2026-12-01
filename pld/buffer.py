"""经验回放（离线 / 在线各一个，PLD §3.1 + Table 5 容量 250k）。

每条转移：
  x_t（各视角 uint8 图像 + 本体状态）、a_b,t（基础动作）、ā_t（实际执行的完整动作）、
  r_t、d_t（真正终止为 1；时间截断为 0）、x_{t+1}、a_b,t+1（下一状态的基础动作，采集时缓存）、
  G_t（Monte Carlo 回报，只在离线成功轨迹上有意义，供 Cal-QL 使用）

图像按帧环形存储，转移只记帧索引（每步只新增一帧，避免 obs/next_obs 重复存两份）。
帧被覆盖后对应的转移也已经被覆盖；采样时用帧的写入代号校验，一旦错位直接报错。
"""
from __future__ import annotations

import numpy as np
import torch

from .runcheck import npz_fingerprint


class ReplayBuffer:
    def __init__(self, capacity: int, num_views: int, image_size: int, state_dim: int, action_dim: int,
                 act_bounds: tuple | None = None):
        """act_bounds=(q01, q99)：写入时把 a_b、ā、a_b⁺ 的前 k 维转到归一化存储空间（见 pld/action_space.py）；
        None 表示原样存储。"""
        from .action_space import ActionNormNP
        self.act_norm = ActionNormNP(*act_bounds) if act_bounds is not None else None
        self.capacity = int(capacity)
        self.frame_capacity = self.capacity + max(self.capacity // 4, 1024)
        self.images = np.zeros((self.frame_capacity, num_views, image_size, image_size, 3), np.uint8)
        self.states = np.zeros((self.frame_capacity, state_dim), np.float32)
        self.frame_gen = np.full(self.frame_capacity, -1, np.int64)
        self.frame_ptr = 0
        self.frame_count = 0

        n = self.capacity
        self.obs_f = np.zeros(n, np.int64)
        self.next_f = np.zeros(n, np.int64)
        self.obs_gen = np.zeros(n, np.int64)
        self.next_gen = np.zeros(n, np.int64)
        self.a_base = np.zeros((n, action_dim), np.float32)
        self.action = np.zeros((n, action_dim), np.float32)
        self.a_base_next = np.zeros((n, action_dim), np.float32)
        self.reward = np.zeros(n, np.float32)
        self.done = np.zeros(n, np.float32)
        self.mc_return = np.zeros(n, np.float32)
        self.ptr = 0
        self.size = 0
        self.episodes = 0

    # ------------------------------------------------------------------ 写入
    def _tf(self, a):
        return self.act_norm.to_store(a) if self.act_norm is not None else a

    def _add_frame(self, images: np.ndarray, state: np.ndarray) -> tuple[int, int]:
        i = self.frame_ptr
        self.images[i] = images
        self.states[i] = state
        gen = self.frame_count
        self.frame_gen[i] = gen
        self.frame_ptr = (i + 1) % self.frame_capacity
        self.frame_count += 1
        return i, gen

    def add_episode(self, ep: dict, discount: float, with_mc: bool = True):
        """ep: 一个回合中进入 buffer 的那一段（probing 前缀已去掉）。

        ep["images"]: (T+1, V, H, W, 3)  ep["states"]: (T+1, S)
        ep["a_base"], ep["action"], ep["a_base_next"]: (T, D)  ep["reward"], ep["done"]: (T,)
        """
        T = len(ep["reward"])
        if T == 0:
            return
        mc = monte_carlo_returns(ep["reward"], discount) if with_mc else np.zeros(T, np.float32)  # 在线数据的校准值 G=0
        prev = self._add_frame(ep["images"][0], ep["states"][0])
        for t in range(T):
            nxt = self._add_frame(ep["images"][t + 1], ep["states"][t + 1])
            k = self.ptr
            self.obs_f[k], self.obs_gen[k] = prev
            self.next_f[k], self.next_gen[k] = nxt
            self.a_base[k] = self._tf(ep["a_base"][t])
            self.action[k] = self._tf(ep["action"][t])
            self.a_base_next[k] = self._tf(ep["a_base_next"][t])
            self.reward[k] = ep["reward"][t]
            self.done[k] = ep["done"][t]
            self.mc_return[k] = mc[t]
            self.ptr = (k + 1) % self.capacity
            self.size = min(self.size + 1, self.capacity)
            prev = nxt
        self.episodes += 1

    # ------------------------------------------------------------------ 逐步写入（异步版：Actor 每产生一条转移就送来）
    def begin_episode(self, image: np.ndarray, state: np.ndarray):
        self._open = self._add_frame(image, state)
        self._open_steps = 0

    def add_step(self, next_image, next_state, a_base, action, a_base_next, reward: float, done: float):
        """在当前打开的回合后面接一条转移。G_t 只在离线 Cal-QL 用，在线逐步写入时记 0。"""
        nxt = self._add_frame(next_image, next_state)
        k = self.ptr
        self.obs_f[k], self.obs_gen[k] = self._open
        self.next_f[k], self.next_gen[k] = nxt
        self.a_base[k], self.action[k], self.a_base_next[k] = self._tf(a_base), self._tf(action), self._tf(a_base_next)
        self.reward[k], self.done[k], self.mc_return[k] = reward, done, 0.0
        self.ptr = (k + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        self._open = nxt
        self._open_steps += 1

    def set_mc_returns(self, idx, discount: float):
        """回合结束后按这一回合的奖励倒推 G_t = r_t + γ·G_{t+1}（G_T = 0），写回这些转移的 mc_return。"""
        idx = np.asarray(idx, np.int64)
        if len(idx):
            self.mc_return[idx] = monte_carlo_returns(self.reward[idx], discount)

    def end_episode(self):
        if getattr(self, "_open_steps", 0) > 0:
            self.episodes += 1
        self._open, self._open_steps = None, 0

    # ------------------------------------------------------------------ 采样
    def sample_idx(self, n: int, rng: np.random.Generator) -> np.ndarray:
        if self.size == 0:
            raise RuntimeError("buffer 为空")
        return rng.integers(0, self.size, size=n)

    def gather(self, idx: np.ndarray, device) -> dict:
        of, nf = self.obs_f[idx], self.next_f[idx]
        if not (np.array_equal(self.frame_gen[of], self.obs_gen[idx]) and np.array_equal(self.frame_gen[nf], self.next_gen[idx])):
            raise RuntimeError("帧环形缓存与转移不一致（帧已被覆盖）；请增大 frame_capacity")
        t = lambda a: torch.as_tensor(a, device=device)
        return {
            "images": t(self.images[of]), "state": t(self.states[of]),
            "next_images": t(self.images[nf]), "next_state": t(self.states[nf]),
            "a_base": t(self.a_base[idx]), "action": t(self.action[idx]), "a_base_next": t(self.a_base_next[idx]),
            "reward": t(self.reward[idx]), "done": t(self.done[idx]), "mc_return": t(self.mc_return[idx]),
        }

    def sample(self, n: int, rng: np.random.Generator, device) -> dict:
        return self.gather(self.sample_idx(n, rng), device)

    # ------------------------------------------------------------------ 存取
    def state_dict(self, cfg_dict: dict | None = None) -> dict:
        """cfg_dict 给出时附带数据指纹（pld/runcheck.py），以后加载时用于一致性检查。"""
        n = self.size
        f = self.frame_count if self.frame_count < self.frame_capacity else self.frame_capacity
        return {k: getattr(self, k)[: (f if k in ("images", "states", "frame_gen") else n)].copy()
                for k in ("images", "states", "frame_gen", "obs_f", "next_f", "obs_gen", "next_gen", "a_base",
                          "action", "a_base_next", "reward", "done", "mc_return")} | {
            "meta": np.array([self.ptr, self.size, self.frame_ptr, self.frame_count, self.episodes], np.int64),
            "act_bounds": (np.concatenate([self.act_norm.lo, self.act_norm.hi]) if self.act_norm is not None
                           else np.zeros(0, np.float32))} | (
            {"data_fingerprint": npz_fingerprint(cfg_dict)} if cfg_dict else {})

    def load_state_dict(self, d: dict):
        meta = d["meta"]
        saved = d.get("act_bounds", np.zeros(0, np.float32))
        mine = (np.concatenate([self.act_norm.lo, self.act_norm.hi]) if self.act_norm is not None else np.zeros(0, np.float32))
        if saved.shape != mine.shape or not np.allclose(saved, mine):
            raise ValueError("保存的 buffer 与当前动作空间（归一化统计）不一致，不能复用；请从原始轨迹重新构建")
        if meta[3] > self.frame_capacity or meta[1] > self.capacity:
            raise ValueError("保存的 buffer 比当前容量大")
        for k in ("images", "states", "frame_gen"):
            getattr(self, k)[: len(d[k])] = d[k]
        for k in ("obs_f", "next_f", "obs_gen", "next_gen", "a_base", "action", "a_base_next", "reward", "done", "mc_return"):
            getattr(self, k)[: len(d[k])] = d[k]
        self.ptr, self.size, self.frame_ptr, self.frame_count, self.episodes = (int(x) for x in meta)


def monte_carlo_returns(rewards, discount: float) -> np.ndarray:
    """G_t = r_t + γ G_{t+1}，G_T = 0（技术流程 Step 3.3）。"""
    rewards = np.asarray(rewards, np.float64)
    g = np.zeros_like(rewards)
    acc = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        acc = rewards[t] + discount * acc
        g[t] = acc
    return g.astype(np.float32)


def mixed_batch(offline: ReplayBuffer, online: ReplayBuffer, batch_size: int, offline_ratio: float,
                rng: np.random.Generator, device, fill_from_offline: bool = False) -> dict:
    """RLPD 式对称回放：离线 batch·ratio 条 + 在线其余，拼成一个 batch（默认 128 + 128）。
    fill_from_offline=True 且在线条数不足在线份额时：在线 buffer 全部（不放回）取出，不足部分从离线补齐，总数仍为 batch_size。
    batch["is_online"]：每条样本是否来自在线 buffer（1/0），供分开统计。"""
    n_off = int(round(batch_size * offline_ratio))
    n_on = batch_size - n_off
    on_idx = None
    if fill_from_offline and online.size < n_on:
        n_on = online.size
        n_off = batch_size - n_on
        on_idx = rng.permutation(online.size)[:n_on]
    a = offline.sample(n_off, rng, device)
    a["is_online"] = torch.zeros(n_off, device=device)
    if n_on == 0:
        return a
    b = online.gather(on_idx, device) if on_idx is not None else online.sample(n_on, rng, device)
    b["is_online"] = torch.ones(n_on, device=device)
    return {k: torch.cat([a[k], b[k]], 0) for k in a}
