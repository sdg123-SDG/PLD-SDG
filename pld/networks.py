"""Actor / Critic 网络（PLD 附录 C.1）。

  视觉：预训练 ResNetV1-10（冻结骨干）→ 每个视角一个 spatial learned embedding 池化 → Linear → LayerNorm → Tanh（latent 256）
  本体：Linear → LayerNorm → Tanh
  Critic：[obs_emb, a] → MLP(256, LayerNorm, Tanh) → 标量 Q；Clipped Double Q（2 个独立 Critic）
  残差 Actor：[obs_emb, a_b] → 3 层 MLP(256, LayerNorm, Tanh) → (μ, log σ)
  Cal-QL 预训练策略 π_pre：[obs_emb] → 3 层 MLP → (μ, log σ)，输出完整动作

骨干只算一次（冻结时在 no_grad 下），各头部（Actor、每个 Critic、每个 target Critic、π_pre）各有自己的池化与投影参数。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ----------------------------------------------------------------------------- 视觉骨干
# 结构与参数名逐一对应 SERL ResNetV1-10 的 PyTorch 移植（helper2424/resnet10@b96bcce 的 modeling_resnet.py）：
# GroupNorm(4 组)、块内卷积与 max-pool 用 JAX "SAME" 非对称 padding、stem 卷积 padding=3。
# 这里自己实现、直接读 model.safetensors（strict），不执行权重仓库里的自定义代码。
def _same_pad(h: int, w: int, k: int, s: int) -> tuple[int, int, int, int]:
    ph = max(0, (math.ceil(h / s) - 1) * s + k - h)
    pw = max(0, (math.ceil(w / s) - 1) * s + k - w)
    return pw // 2, pw - pw // 2, ph // 2, ph - ph // 2


class _ConvSame(nn.Module):
    def __init__(self, cin, cout, k, stride=1):
        super().__init__()
        self.k, self.s = k, stride
        self.conv = nn.Conv2d(cin, cout, k, stride, 0, bias=False)

    def forward(self, x):
        return self.conv(F.pad(x, _same_pad(x.shape[-2], x.shape[-1], self.k, self.s)))


class _MaxPoolSame(nn.Module):
    def forward(self, x):
        return F.max_pool2d(F.pad(x, _same_pad(x.shape[-2], x.shape[-1], 3, 2), value=-float("inf")), 3, 2)


class _GN(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.group_norm = nn.GroupNorm(4, c, 1e-5, True)

    def forward(self, x):
        return self.group_norm(x)


class _BasicBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int):
        super().__init__()
        self.conv1 = _ConvSame(cin, cout, 3, stride)
        self.norm1 = _GN(cout)
        self.conv2 = _ConvSame(cout, cout, 3, 1)
        self.norm2 = _GN(cout)
        self.shortcut = nn.Sequential(_ConvSame(cin, cout, 1, stride), _GN(cout)) if cin != cout else None

    def forward(self, x):
        h = F.relu(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return F.relu(h + (x if self.shortcut is None else self.shortcut(x)))


class _Stages(nn.Module):
    def __init__(self):
        super().__init__()
        self.stages = nn.ModuleList([_BasicBlock(64, 64, 1), _BasicBlock(64, 128, 2),
                                     _BasicBlock(128, 256, 2), _BasicBlock(256, 512, 2)])

    def forward(self, x):
        for s in self.stages:
            x = s(x)
        return x


class ResNet10Backbone(nn.Module):
    """ResNetV1-10：stem（7×7 s2 conv + GN + ReLU + max-pool）+ 4 个 stage 各 1 个 BasicBlock，通道 64/128/256/512。

    weights 给出时（目录或 model.safetensors 文件）严格加载预训练权重；否则随机初始化（只用于 smoke）。
    输入按 ImageNet 均值方差归一化（与权重的 preprocessor_config 一致）。输出 (B, 512, H/32, W/32)。
    """

    out_channels = 512

    def __init__(self, weights: str | None = None):
        super().__init__()
        self.embedder = nn.Sequential(nn.Conv2d(3, 64, 7, 2, 3, bias=False), _GN(64), nn.ReLU(), _MaxPoolSame())
        self.encoder = _Stages()
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        self.pretrained = False
        if weights:
            from pathlib import Path
            from safetensors.torch import load_file
            p = Path(weights)
            sd = load_file(str(p / "model.safetensors" if p.is_dir() else p))
            self.load_state_dict(sd, strict=True)
            self.pretrained = True

    def forward(self, img_uint8: torch.Tensor) -> torch.Tensor:
        """img_uint8: (B, H, W, 3) uint8 → (B, 512, h, w)"""
        x = img_uint8.permute(0, 3, 1, 2).float().div_(255.0)
        x = (x - self.mean) / self.std
        return self.encoder(self.embedder(x))


class SharedVision(nn.Module):
    """所有头部共享的视觉骨干。freeze=True 时参数不训练、BN 固定在 eval 模式。"""

    def __init__(self, weights_dir: str | None, freeze: bool):
        super().__init__()
        if weights_dir == "auto":
            from pathlib import Path
            weights_dir = str(Path(__file__).resolve().parents[1] / "assets" / "resnet10")
            if not Path(weights_dir, "model.safetensors").is_file():
                raise FileNotFoundError(f"找不到预训练 ResNet-10 权重: {weights_dir}（smoke 可用 --resnet-weights None）")
        self.backbone = ResNet10Backbone(weights_dir)
        self.freeze = freeze
        if freeze:
            self.backbone.requires_grad_(False)
            self.backbone.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze:
            self.backbone.eval()
        return self

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """images: (B, V, H, W, 3) uint8 → (B, V, 512, h, w)"""
        b, v = images.shape[:2]
        flat = images.reshape(b * v, *images.shape[2:])
        if self.freeze:
            with torch.no_grad():
                f = self.backbone(flat)
        else:
            f = self.backbone(flat)
        return f.reshape(b, v, *f.shape[1:])


# ----------------------------------------------------------------------------- 头部
def _act(name: str) -> nn.Module:
    return {"tanh": nn.Tanh(), "relu": nn.ReLU(), "gelu": nn.GELU()}[name]


def mlp(in_dim: int, hidden: int, n_layers: int, act: str, layer_norm: bool, dropout: float = 0.0) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = in_dim
    for _ in range(n_layers):
        layers.append(nn.Linear(d, hidden))
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        if layer_norm:
            layers.append(nn.LayerNorm(hidden))
        layers.append(_act(act))
        d = hidden
    return nn.Sequential(*layers)


class SpatialLearnedEmbeddings(nn.Module):
    """SERL 的空间可学习嵌入池化：每个通道学 F 个 H×W 权重图，输出 C·F 维。"""

    def __init__(self, c: int, h: int, w: int, num_features: int):
        super().__init__()
        self.kernel = nn.Parameter(torch.empty(c, h, w, num_features))
        nn.init.kaiming_normal_(self.kernel.view(c, -1), mode="fan_in", nonlinearity="linear")

    def forward(self, feat: torch.Tensor) -> torch.Tensor:  # (B, C, H, W)
        out = torch.einsum("bchw,chwf->bcf", feat, self.kernel)
        return out.flatten(1)


class ObsEncoder(nn.Module):
    """单个头部的观测编码：每视角池化+瓶颈，本体状态投影，拼接成 obs_emb。"""

    def __init__(self, num_views: int, feat_hw: tuple[int, int], state_dim: int, cfg):
        super().__init__()
        h, w = feat_hw
        c = ResNet10Backbone.out_channels
        self.pools = nn.ModuleList(SpatialLearnedEmbeddings(c, h, w, cfg.num_spatial_features) for _ in range(num_views))
        self.necks = nn.ModuleList(
            nn.Sequential(nn.Linear(c * cfg.num_spatial_features, cfg.latent_dim), nn.LayerNorm(cfg.latent_dim), nn.Tanh())
            for _ in range(num_views))
        self.state_proj = nn.Sequential(nn.Linear(state_dim, cfg.state_embed_dim), nn.LayerNorm(cfg.state_embed_dim), nn.Tanh())
        self.out_dim = num_views * cfg.latent_dim + cfg.state_embed_dim

    def forward(self, feats: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        parts = [neck(pool(feats[:, i])) for i, (pool, neck) in enumerate(zip(self.pools, self.necks))]
        parts.append(self.state_proj(state))
        return torch.cat(parts, dim=-1)


class Critic(nn.Module):
    """单个 Q 网络：Q(x, a) ∈ R。"""

    def __init__(self, num_views, feat_hw, state_dim, action_dim, cfg):
        super().__init__()
        self.enc = ObsEncoder(num_views, feat_hw, state_dim, cfg)
        self.body = mlp(self.enc.out_dim + action_dim, cfg.hidden_dim, cfg.critic_hidden_layers, cfg.activation,
                        cfg.layer_norm, cfg.q_dropout)
        self.head = nn.Linear(cfg.hidden_dim, 1)

    def forward(self, feats, state, action):
        return self.head(self.body(torch.cat([self.enc(feats, state), action], -1))).squeeze(-1)


class CriticEnsemble(nn.Module):
    """Clipped Double Q：num_q 个独立 Critic；forward 返回 (num_q, B)。"""

    def __init__(self, num_views, feat_hw, state_dim, action_dim, cfg):
        super().__init__()
        self.qs = nn.ModuleList(Critic(num_views, feat_hw, state_dim, action_dim, cfg) for _ in range(cfg.num_q))

    def forward(self, feats, state, action):
        return torch.stack([q(feats, state, action) for q in self.qs], 0)


class GaussianHead(nn.Module):
    """3 层 MLP 高斯策略头：输出 (μ, log σ)。cond_dim>0 时把 cond（基础动作 a_b）拼进输入。"""

    def __init__(self, num_views, feat_hw, state_dim, action_dim, cond_dim, cfg):
        super().__init__()
        self.enc = ObsEncoder(num_views, feat_hw, state_dim, cfg)
        self.body = mlp(self.enc.out_dim + cond_dim, cfg.hidden_dim, cfg.actor_hidden_layers, cfg.activation, cfg.layer_norm)
        self.mu = nn.Linear(cfg.hidden_dim, action_dim)
        self.log_std = nn.Linear(cfg.hidden_dim, action_dim)
        self.log_std_min, self.log_std_max = cfg.log_std_min, cfg.log_std_max

    def forward(self, feats, state, cond=None):
        h = self.enc(feats, state)
        if cond is not None:
            h = torch.cat([h, cond], -1)
        h = self.body(h)
        log_std = self.log_std(h).clamp(self.log_std_min, self.log_std_max)
        return self.mu(h), log_std


# ----------------------------------------------------------------------------- Tanh 高斯
_LOG_2PI = math.log(2 * math.pi)


def tanh_gaussian_sample(mu: torch.Tensor, log_std: torch.Tensor, deterministic: bool = False,
                         log_scale: float = 0.0, z: torch.Tensor | None = None):
    """重参数化采样 z = μ + σ⊙ε，u = tanh(z)。

    返回 (u, log π)。
    log_scale=0：log π 定义在 u = tanh(z) 空间：log N(z; μ, σ²) − Σ log(1 − tanh²(z))
    log_scale=ln ξ：按技术流程 §8.6，log π 定义在缩放后的残差动作 a_δ = ξ·u 空间，
      log π_δ(a_δ) = log N(z; μ, σ²) − Σ log(ξ·(1 − tanh²(z))) = (上式) − D·ln ξ
    """
    std = log_std.exp()
    if z is None:   # 也可以由调用方给定 z（同一个样本再算截断后的似然）
        z = mu if deterministic else mu + std * torch.randn_like(mu)
    u = torch.tanh(z)
    logp_z = (-0.5 * ((z - mu) / std) ** 2 - log_std - 0.5 * _LOG_2PI).sum(-1)
    # log(1 - tanh(z)^2) 的数值稳定形式：2·(log2 − z − softplus(−2z))
    log_det = (2.0 * (math.log(2.0) - z - F.softplus(-2.0 * z))).sum(-1)
    return u, logp_z - log_det - mu.shape[-1] * log_scale


def clipped_residual_logp(mu: torch.Tensor, log_std: torch.Tensor, z: torch.Tensor, a_base: torch.Tensor,
                          xi: float, log_scale: float = 0.0, eps: float = 1e-6) -> torch.Tensor:
    """组合动作 ã = clip(a_b + ξ·tanh(z), −1, 1) 的对数似然（按维截断后的"删失"分布，逐维求和）。

    未被截断的维：与 tanh_gaussian_sample 相同的密度
        log N(z; μ, σ²) − log(1 − tanh²z) − log_scale
    被截到上界 +1 的维（a_b + ξ·tanh z ≥ 1）：该维落在上界的概率质量
        log P(z ≥ z_hi) = log Φ(−(z_hi − μ)/σ)，z_hi = atanh((1 − a_b)/ξ)
    被截到下界 −1 的维：log P(z ≤ z_lo) = log Φ((z_lo − μ)/σ)，z_lo = atanh((−1 − a_b)/ξ)
    用于 Cal-QL 保守项的重要性修正：Critic 评价的是截断后的动作，所以概率也按截断后的动作算。
    """
    std = log_std.exp()
    u = torch.tanh(z)
    raw = a_base + xi * u
    dens = -0.5 * ((z - mu) / std) ** 2 - log_std - 0.5 * _LOG_2PI         - 2.0 * (math.log(2.0) - z - F.softplus(-2.0 * z)) - log_scale
    z_hi = torch.atanh(((1.0 - a_base) / xi).clamp(-1 + eps, 1 - eps))
    z_lo = torch.atanh(((-1.0 - a_base) / xi).clamp(-1 + eps, 1 - eps))
    log_up = torch.special.log_ndtr(-(z_hi - mu) / std)
    log_dn = torch.special.log_ndtr((z_lo - mu) / std)
    out = torch.where(raw >= 1.0, log_up, torch.where(raw <= -1.0, log_dn, dens))
    return out.sum(-1)


def feat_hw_for(image_size: int) -> tuple[int, int]:
    """ResNet-10 下采样 32 倍后的空间尺寸。"""
    s = image_size
    for k, st, p in [(7, 2, 3), (3, 2, 1)]:  # conv1, maxpool
        s = (s + 2 * p - k) // st + 1
    for _ in range(3):  # 后三个 stage 各 stride 2
        s = (s + 2 - 3) // 2 + 1
    return s, s
