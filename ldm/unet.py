"""Phase 3: the tiny cross-attention U-Net that predicts noise in the 4x4x4 latent."""

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from .attention import SpatialCrossAttention, zero_module
from .config import CondConfig, UNetConfig
from .conditioning import ConditionEncoder


def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
    """Standard sinusoidal position encoding evaluated at the diffusion timestep."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(half, dtype=torch.float32, device=t.device) / half
    )
    args = t.float()[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


def _norm(channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(num_groups=min(8, channels), num_channels=channels)


class ResBlock(nn.Module):
    """Two convolutions with the timestep embedding broadcast-added in between."""

    def __init__(self, in_channels: int, out_channels: int, time_dim: int):
        super().__init__()
        self.norm1 = _norm(in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.time_proj = nn.Linear(time_dim, out_channels)
        self.norm2 = _norm(out_channels)
        self.conv2 = zero_module(nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1))
        self.act = nn.SiLU()
        self.skip = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels else nn.Identity()
        )

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(self.act(self.norm1(x)))
        # (B, C) -> (B, C, 1, 1) so the time signal is added to every spatial position.
        h = h + self.time_proj(self.act(t_emb))[:, :, None, None]
        h = self.conv2(self.act(self.norm2(h)))
        return h + self.skip(x)


class TinyUNet(nn.Module):
    """4 -> 32 -> 64 -> 32 -> 4 U-Net with cross-attention at every stage."""

    def __init__(self, cfg: UNetConfig = None, cond_cfg: CondConfig = None):
        super().__init__()
        self.cfg = cfg or UNetConfig()
        self.cond_cfg = cond_cfg or CondConfig()
        c, mid = self.cfg.base_channels, self.cfg.mid_channels
        t_dim, ctx_dim, attn_dim = self.cfg.time_embed_dim, self.cond_cfg.token_dim, self.cfg.attn_dim

        self.cond_encoder = ConditionEncoder(self.cond_cfg)
        self.time_mlp = nn.Sequential(
            nn.Linear(self.cfg.sinusoidal_dim, t_dim), nn.SiLU(), nn.Linear(t_dim, t_dim)
        )

        self.conv_in = nn.Conv2d(self.cfg.in_channels, c, kernel_size=3, padding=1)

        # Encoder at 4x4.
        self.enc_res = ResBlock(c, c, t_dim)
        self.enc_attn = SpatialCrossAttention(c, ctx_dim, attn_dim)
        self.downsample = nn.Conv2d(c, mid, kernel_size=3, stride=2, padding=1)   # 4x4 -> 2x2

        # Bottleneck at 2x2.
        self.mid_res1 = ResBlock(mid, mid, t_dim)
        self.mid_attn = SpatialCrossAttention(mid, ctx_dim, attn_dim)
        self.mid_res2 = ResBlock(mid, mid, t_dim)

        # Decoder back at 4x4; the skip is concatenated, hence 2 * c inputs.
        self.upsample = nn.ConvTranspose2d(mid, c, kernel_size=4, stride=2, padding=1)
        self.dec_res = ResBlock(2 * c, c, t_dim)
        self.dec_attn = SpatialCrossAttention(c, ctx_dim, attn_dim)

        self.out_norm = _norm(c)
        self.out_act = nn.SiLU()
        self.conv_out = zero_module(nn.Conv2d(c, self.cfg.in_channels, kernel_size=3, padding=1))

    def forward(
        self,
        z: torch.Tensor,
        t: torch.Tensor,
        labels: torch.Tensor,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        context = self.cond_encoder(labels)
        t_emb = self.time_mlp(timestep_embedding(t, self.cfg.sinusoidal_dim))

        h = self.conv_in(z)
        h = self.enc_res(h, t_emb)
        h, enc_attn = self.enc_attn(h, context, return_attn=return_attn)
        skip = h

        h = self.downsample(h)
        h = self.mid_res1(h, t_emb)
        h, mid_attn = self.mid_attn(h, context, return_attn=return_attn)
        h = self.mid_res2(h, t_emb)

        h = self.upsample(h)
        h = self.dec_res(torch.cat([h, skip], dim=1), t_emb)
        h, dec_attn = self.dec_attn(h, context, return_attn=return_attn)

        eps = self.conv_out(self.out_act(self.out_norm(h)))
        maps = {"encoder": enc_attn, "bottleneck": mid_attn, "decoder": dec_attn} if return_attn else None
        return eps, maps
