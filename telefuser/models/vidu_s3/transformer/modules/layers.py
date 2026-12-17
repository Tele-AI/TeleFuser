# Adapted from shengshu-ai/Vidu-S3 @ c03189aacaf4aed85d3cb26ef35ddae150c3086f.
# See telefuser/models/vidu_s3/LICENSE and NOTICE for upstream terms.
"""PyTorch layers and tensor operations shared by the transformer models."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .quantized import Int8Linear


def validate_i0_renoise_t(t: float | None) -> float:
    if t is None:
        return 0.0
    if isinstance(t, bool) or not isinstance(t, (int, float)) or not 0 <= t <= 1:
        raise ValueError("i0_renoise_t must be a number in [0, 1]")
    return float(t)


def renoise_avatar_head(tokens: Tensor, t: float, seed: int) -> Tensor:
    rng = torch.Generator(device="cpu").manual_seed((seed + 1) % (2**64))
    noise = torch.randn(tokens.shape, generator=rng, device="cpu", dtype=torch.float32)
    return (1 - t) * tokens + t * noise.to(tokens.device)


class TimestepEmbedding(nn.Module):
    def __init__(self, hidden_size: int, *, dtype: torch.dtype | None = None, fp32_silu: bool = False):
        super().__init__()
        self.linear1 = nn.Linear(256, hidden_size, dtype=dtype)
        self.linear2 = nn.Linear(hidden_size, hidden_size, dtype=dtype)
        self.fp32_silu = fp32_silu

    def forward(self, time: Tensor) -> Tensor:
        index = torch.arange(128, device=time.device, dtype=torch.float32)
        frequency = torch.exp(-math.log(10000) * index / 128)
        phase = (time * 1000).float()[:, None] * frequency
        features = torch.cat((phase.cos(), phase.sin()), dim=-1).to(self.linear1.weight)
        hidden = self.linear1(features)
        hidden = F.silu(hidden.float()).to(hidden.dtype) if self.fp32_silu else F.silu(hidden)
        return self.linear2(hidden)


class AdaLN(nn.Module):
    def __init__(self, hidden_size: int, *, dtype: torch.dtype | None = None, fp32_silu: bool = False):
        super().__init__()
        self.modulate_proj = nn.Linear(hidden_size, 4 * hidden_size, dtype=dtype)
        self.fp32_silu = fp32_silu

    def forward(self, time: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        time = F.silu(time.float()).to(time.dtype) if self.fp32_silu else F.silu(time)
        attn_scale, attn_gate, mlp_scale, mlp_gate = self.modulate_proj(time).chunk(4, dim=-1)
        return 1 + attn_scale, attn_gate.tanh(), 1 + mlp_scale, mlp_gate.tanh()


class GatedMLP(nn.Module):
    """Two-layer MLP with a SwiGLU gate."""

    def __init__(
        self,
        hidden_size: int,
        ffn_hidden_size: int,
        *,
        quantized: bool = False,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        if quantized:
            self.linear_fc1 = Int8Linear(hidden_size, 2 * ffn_hidden_size, group_size=128)
            self.linear_fc2 = Int8Linear(ffn_hidden_size, hidden_size, group_size=64)
        else:
            self.linear_fc1 = nn.Linear(hidden_size, 2 * ffn_hidden_size, bias=False, dtype=dtype)
            self.linear_fc2 = nn.Linear(ffn_hidden_size, hidden_size, bias=False, dtype=dtype)

    def forward(self, x: Tensor) -> Tensor:
        gate, up = self.linear_fc1(x).chunk(2, dim=-1)
        return self.linear_fc2((F.silu(gate.float()) * up.float()).to(x.dtype))


class CaptionEmbedding(nn.Module):
    def __init__(
        self,
        text_dim: int,
        hidden_size: int,
        caption_length: int,
        *,
        dtype: torch.dtype | None = None,
        buffer_dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.register_buffer("y_embedding", torch.empty(caption_length, text_dim, dtype=buffer_dtype))
        self.y_proj = nn.Linear(text_dim, hidden_size, dtype=dtype)

    def forward(self, prompt: Tensor) -> Tensor:
        return self.y_proj(prompt)
