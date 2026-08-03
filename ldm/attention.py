"""Phase 3: single-head cross-attention written from scratch (no nn.MultiheadAttention)."""

from typing import Optional, Tuple

import torch
import torch.nn as nn


def zero_module(module: nn.Module) -> nn.Module:
    """Zero a layer's parameters so its residual branch starts as an exact identity."""
    nn.init.zeros_(module.weight)
    if getattr(module, "bias", None) is not None:
        nn.init.zeros_(module.bias)
    return module


class CrossAttention(nn.Module):
    """Softmax(Q K^T / sqrt(d)) V with Q from the feature map and K, V from the tokens."""

    def __init__(self, query_dim: int, context_dim: int, inner_dim: int):
        super().__init__()
        self.scale = inner_dim ** -0.5
        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)
        self.to_k = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_v = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_out = zero_module(nn.Linear(inner_dim, query_dim))

    def forward(
        self, x: torch.Tensor, context: torch.Tensor, return_attn: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # x: (B, N, query_dim) spatial queries, context: (B, L, context_dim) condition tokens.
        q = self.to_q(x)                       # (B, N, d)
        k = self.to_k(context)                 # (B, L, d)
        v = self.to_v(context)                 # (B, L, d)

        logits = torch.bmm(q, k.transpose(1, 2)) * self.scale   # (B, N, L)
        attn = torch.softmax(logits, dim=-1)                    # rows sum to 1 over the L tokens
        out = self.to_out(torch.bmm(attn, v))                   # (B, N, query_dim)
        return (out, attn) if return_attn else (out, None)


class SpatialCrossAttention(nn.Module):
    """Flattens a (B, C, H, W) map into N = H*W queries, cross-attends, and adds the residual."""

    def __init__(self, channels: int, context_dim: int, inner_dim: int):
        super().__init__()
        self.norm = nn.GroupNorm(num_groups=min(8, channels), num_channels=channels)
        self.attn = CrossAttention(channels, context_dim, inner_dim)
        self.ff_norm = nn.LayerNorm(channels)
        self.ff = nn.Sequential(
            nn.Linear(channels, 4 * channels),
            nn.GELU(),
            zero_module(nn.Linear(4 * channels, channels)),
        )

    def forward(
        self, x: torch.Tensor, context: torch.Tensor, return_attn: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        b, c, h, w = x.shape

        # (B, C, H, W) -> (B, N, C) with N = H * W query positions.
        tokens = self.norm(x).flatten(2).transpose(1, 2)
        attended, attn = self.attn(tokens, context, return_attn=return_attn)
        x = x + attended.transpose(1, 2).reshape(b, c, h, w)

        residual = x.flatten(2).transpose(1, 2)
        residual = self.ff(self.ff_norm(residual))
        x = x + residual.transpose(1, 2).reshape(b, c, h, w)
        return x, attn
