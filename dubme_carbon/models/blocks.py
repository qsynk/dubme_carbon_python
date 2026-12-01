"""
Core hardware-friendly neural building blocks for CARBON-1:
- ConvNeXt1DBlock & AdaLN-Zero Conditioned ConvNeXt1DBlock (matches Rust inference 1:1!)
- Rotary Positional Embedding (RoPE) Multi-Head Self & Cross Attention
- SwiGLU Feed-Forward Network
- Sinusoidal Flow-Matching Time Embedding
- Attentive Statistics Pooling (ECAPA-style mean + std speaker pooling)
"""

from __future__ import annotations

import math
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimeEmbedding(nn.Module):
    """Continuous flow-time t in [0, 1] -> dense sinusoidal embedding [B, dim]."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.SiLU(),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        if t.dim() == 0:
            t = t.unsqueeze(0)
        if t.dim() == 2:
            t = t.squeeze(-1)
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(0, half, dtype=torch.float32, device=t.device) / max(1, half - 1)
        )
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0) * 1000.0
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return self.mlp(emb)


class ConvNeXt1DBlock(nn.Module):
    """
    Fast 1D Depthwise-Separable ConvNeXt block operating on [B, C, T].
    Zero transposed-conv aliasing and 10x faster than heavy attention on long audio frames.
    """

    def __init__(
        self,
        dim: int,
        intermediate_dim: int,
        kernel_size: int = 7,
        dilation: int = 1,
        layer_scale_init: float = 1e-2,
    ) -> None:
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.dwconv = nn.Conv1d(
            dim, dim, kernel_size=kernel_size, padding=padding, dilation=dilation, groups=dim
        )
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, intermediate_dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(intermediate_dim, dim)
        self.gamma = nn.Parameter(torch.full((dim,), layer_scale_init))

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        residual = x
        x = self.dwconv(x)
        x = x.transpose(1, 2)  # [B, T, C]
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        x = x * self.gamma
        x = x.transpose(1, 2)  # [B, C, T]
        out = residual + x
        if mask is not None:
            out = out * mask
        return out


class AdaLNConvNeXt1DBlock(nn.Module):
    """
    AdaLN-Zero conditioned ConvNeXt-1D block for Optimal-Transport Flow Matching & Speaker Conditioning.
    Injects global vector c (time + speaker + emotion) cleanly into every acoustic layer.
    """

    def __init__(self, dim: int, cond_dim: int, intermediate_dim: int, kernel_size: int = 7, dilation: int = 1) -> None:
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=padding, dilation=dilation, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.ada_proj = nn.Linear(cond_dim, dim * 3)
        nn.init.zeros_(self.ada_proj.weight)
        nn.init.zeros_(self.ada_proj.bias)
        self.pwconv1 = nn.Linear(dim, intermediate_dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(intermediate_dim, dim)

    def forward(self, x: torch.Tensor, cond: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        x: [B, C, T], cond: [B, cond_dim], mask: optional [B, 1, T]
        """
        residual = x
        h = self.dwconv(x).transpose(1, 2)  # [B, T, C]
        h = self.norm(h)
        shift, scale, gate = self.ada_proj(F.silu(cond)).chunk(3, dim=-1)  # each [B, C]
        h = h * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        h = self.pwconv2(self.act(self.pwconv1(h)))
        h = h * (1.0 + gate.unsqueeze(1))
        out = residual + h.transpose(1, 2)
        if mask is not None:
            out = out * mask
        return out


def apply_rope(x: torch.Tensor) -> torch.Tensor:
    """Apply Rotary Positional Embedding to [B, H, T, D_head]."""
    B, H, T, D = x.shape
    half = D // 2
    if half == 0:
        return x
    pos = torch.arange(T, device=x.device, dtype=x.dtype)
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=x.device, dtype=x.dtype) / float(half)))
    angles = torch.outer(pos, inv_freq)  # [T, half]
    sin = angles.sin()[None, None, :, :]
    cos = angles.cos()[None, None, :, :]
    x1 = x[..., :half]
    x2 = x[..., half : 2 * half]
    rotated = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    if D > 2 * half:
        rotated = torch.cat([rotated, x[..., 2 * half :]], dim=-1)
    return rotated


class RoPEMultiHeadAttention(nn.Module):
    """Multi-Head Attention supporting both RoPE self-attention and cross-attention."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0, use_rope: bool = True) -> None:
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.use_rope = use_rope

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = dropout

    def forward(
        self,
        q_in: torch.Tensor,
        kv_in: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
        is_causal: bool = False,
    ) -> torch.Tensor:
        is_self = kv_in is None
        kv = q_in if kv_in is None else kv_in
        B, Tq, _ = q_in.shape
        Tk = kv.shape[1]

        q = self.q_proj(q_in).view(B, Tq, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kv).view(B, Tk, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv).view(B, Tk, self.n_heads, self.head_dim).transpose(1, 2)

        if self.use_rope and is_self:
            q = apply_rope(q)
            k = apply_rope(k)

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=is_causal and attn_mask is None,
        )
        out = out.transpose(1, 2).contiguous().view(B, Tq, self.d_model)
        return self.out_proj(out)


class SwiGLUFFN(nn.Module):
    """SwiGLU Feed-Forward Network for expressive LM & acoustic Transformer layers."""

    def __init__(self, d_model: int, mult: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        hidden = int(d_model * mult * 2 / 3)
        hidden = ((hidden + 7) // 8) * 8
        self.w_gate = nn.Linear(d_model, hidden)
        self.w_val = nn.Linear(d_model, hidden)
        self.w_out = nn.Linear(hidden, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_out(self.drop(F.silu(self.w_gate(x)) * self.w_val(x)))


class AttentiveStatsPooling(nn.Module):
    """
    ECAPA-TDNN inspired Attentive Statistics Pooling over [B, C, T].
    Computes attention-weighted temporal mean AND standard deviation for rich vocal timbre capture.
    """

    def __init__(self, in_dim: int, bottleneck_dim: int = 64) -> None:
        super().__init__()
        self.attn = nn.Sequential(
            nn.Conv1d(in_dim, bottleneck_dim, kernel_size=1),
            nn.Tanh(),
            nn.Conv1d(bottleneck_dim, in_dim, kernel_size=1),
        )

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x: [B, C, T], mask: optional [B, 1, T] (1.0 for valid frames, 0.0 for pad)
        Returns: pooled [B, 2*C], weights [B, C, T]
        """
        scores = self.attn(x)
        if mask is not None:
            scores = scores.masked_fill(mask < 0.5, -1e4)
        alpha = torch.softmax(scores, dim=-1)
        mean = torch.sum(alpha * x, dim=-1)
        var = torch.sum(alpha * (x - mean.unsqueeze(-1)).pow(2), dim=-1)
        std = torch.sqrt(var.clamp(min=1e-6))
        return torch.cat([mean, std], dim=-1), alpha
