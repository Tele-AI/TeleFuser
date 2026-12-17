# Adapted from shengshu-ai/Vidu-S3 @ c03189aacaf4aed85d3cb26ef35ddae150c3086f.
# See telefuser/models/vidu_s3/LICENSE and NOTICE for upstream terms.
"""Final inference weight formats. These layers never quantize or repack weights."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class Int8Linear(nn.Module):
    """Groupwise W8A8 with [out_features, in_features / group_size] FP32 scales."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        group_size: int = 64,
        bias: bool = False,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        if in_features <= 0 or out_features <= 0 or group_size <= 0 or in_features % group_size:
            raise ValueError("INT8 dimensions must be positive and in_features divisible by group_size")
        self.register_buffer("weight", torch.empty(out_features, in_features, dtype=torch.int8))
        self.register_buffer("weight_scale", torch.empty(out_features, in_features // group_size, dtype=torch.float32))
        self.bias = nn.Parameter(torch.empty(out_features, dtype=dtype)) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        from telefuser.ops.vidu_s3.int8 import int8_linear

        out = int8_linear(x, self.weight, self.weight_scale)
        return out if self.bias is None else out + self.bias


class W4A8Linear(nn.Module):
    """Sign-magnitude W4, G16 integer scales, per-channel scale and input smoothing.

    Each K128 block stores its first 64 columns in low nibbles and the next
    64 columns in high nibbles. The input dimension is padded to 128 in storage.
    """

    def __init__(self, in_features: int, out_features: int, *, bias: bool = False, dtype: torch.dtype | None = None):
        super().__init__()
        if in_features <= 0 or out_features <= 0:
            raise ValueError("W4A8 dimensions must be positive")
        self.in_features = in_features
        padded = (in_features + 127) // 128 * 128
        self.register_buffer("weight", torch.empty(out_features, padded // 2, dtype=torch.uint8))
        self.register_buffer("group_scale", torch.empty(out_features, padded // 16, dtype=torch.uint8))
        self.register_buffer("channel_scale", torch.empty(out_features, dtype=torch.float32))
        self.register_buffer("inv_smooth", torch.empty(padded, dtype=torch.float32))
        self.bias = nn.Parameter(torch.empty(out_features, dtype=dtype)) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        from telefuser.ops.vidu_s3.w4a8 import w4a8_linear

        if x.shape[-1] != self.in_features:
            raise ValueError(f"Expected {self.in_features} input channels, got {x.shape[-1]}")
        out = w4a8_linear(x, self.weight, self.group_scale, self.channel_scale, self.inv_smooth)
        return out if self.bias is None else out + self.bias

    def forward_prequantized(self, quantized: Tensor, row_scale: Tensor, *, dtype: torch.dtype) -> Tensor:
        """Project rows already quantized with this layer's inverse smoothing."""
        from telefuser.ops.vidu_s3.w4a8 import w4a8_linear_prequantized

        out = w4a8_linear_prequantized(
            quantized, row_scale, self.weight, self.group_scale, self.channel_scale, dtype=dtype
        )
        return out if self.bias is None else out + self.bias


class GroupedW4A8Linear(nn.Module):
    """Complete expert matrices with a leading expert axis in the final state dict."""

    def __init__(self, num_experts: int, in_features: int, out_features: int):
        super().__init__()
        if min(num_experts, in_features, out_features) <= 0:
            raise ValueError("Grouped W4A8 dimensions must be positive")
        self.in_features = in_features
        padded = (in_features + 127) // 128 * 128
        self.register_buffer("weight", torch.empty(num_experts, out_features, padded // 2, dtype=torch.uint8))
        self.register_buffer("group_scale", torch.empty(num_experts, out_features, padded // 16, dtype=torch.uint8))
        self.register_buffer("channel_scale", torch.empty(num_experts, out_features, dtype=torch.float32))
        self.register_buffer("inv_smooth", torch.empty(num_experts, padded, dtype=torch.float32))

    def forward(self, x: Tensor, routing, *, gather: bool = False) -> Tensor:
        from telefuser.ops.vidu_s3.moe import grouped_w4a8_linear

        if x.shape[-1] != self.in_features:
            raise ValueError(f"Expected {self.in_features} input channels, got {x.shape[-1]}")
        return grouped_w4a8_linear(
            x, self.weight, self.group_scale, self.channel_scale, self.inv_smooth, routing, gather=gather
        )
