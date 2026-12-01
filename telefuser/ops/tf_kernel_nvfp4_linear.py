"""Native TeleFuser NVFP4 GEMM wrappers backed by ``tf-kernel``.

This module deliberately does not use TorchAO.  The tf-kernel FP4 ABI stores
two E2M1 values per byte and a swizzled E4M3 scale for every 16 values.  Both
weights and activations are quantized with that ABI, then dispatched to the
Blackwell CUTLASS scaled GEMM kernel.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
import torch.nn as nn

try:
    import tf_kernel
except ImportError:  # pragma: no cover - exercised by optional dependency tests
    tf_kernel = None


FLOAT4_E2M1_MAX = 6.0
FLOAT8_E4M3_MAX = float(torch.finfo(torch.float8_e4m3fn).max)


@dataclass(frozen=True)
class NVFP4GemmOptions:
    """Storage and casting policy for a native tf-kernel FP4 Linear."""

    cast_inputs: bool = True
    cast_output_back: bool = True
    fp16_weight_storage: str = "discard"
    materialize_on_wrap: bool = True


def _require_tf_kernel():
    if tf_kernel is None:
        raise ImportError("tf-kernel is required for TeleFuser NVFP4 GEMM")
    if not getattr(tf_kernel, "FP4_AVAILABLE", False):
        raise RuntimeError(
            "tf-kernel was found, but NVFP4 operators are unavailable. "
            "Build the SM100 target with ENABLE_NVFP4 on a Blackwell GPU."
        )
    return tf_kernel


def _global_scale(x: torch.Tensor) -> torch.Tensor:
    maximum = torch.amax(torch.abs(x.float()))
    # E4M3 has a finite range; zero tensors need a finite non-zero scale too.
    return ((FLOAT8_E4M3_MAX * FLOAT4_E2M1_MAX) / maximum.clamp_min(1e-12)).to(torch.float32)


class NVFP4Linear(nn.Module):
    """Drop-in Linear using tf-kernel dynamic-activation W4A4 GEMM.

    The original BF16 weight is copied to CPU only until the packed FP4 cache
    is materialized.  In the default ``discard`` mode the steady-state module
    contains only packed FP4 weights, FP8 block scales, and an optional BF16
    bias; no layer-wise CPU/GPU offload occurs during inference.
    """

    def __init__(self, linear: nn.Linear, *, options: NVFP4GemmOptions = NVFP4GemmOptions()):
        super().__init__()
        if not isinstance(linear, nn.Linear):
            raise TypeError(f"expected nn.Linear, got {type(linear)}")
        if linear.in_features % 16:
            raise ValueError(
                f"tf-kernel NVFP4 requires in_features divisible by 16, got {linear.in_features}"
            )
        if options.fp16_weight_storage not in {"keep", "cpu_offload", "discard"}:
            raise ValueError("fp16_weight_storage must be keep, cpu_offload, or discard")
        _require_tf_kernel()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.options = options
        self.linear = linear if options.fp16_weight_storage == "keep" else None
        self._weight_cpu = (
            linear.weight.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
            if options.fp16_weight_storage != "keep"
            else None
        )
        self.bias = (
            nn.Parameter(linear.bias.detach().to(dtype=torch.bfloat16), requires_grad=False)
            if options.fp16_weight_storage != "keep" and linear.bias is not None
            else None
        )
        self.register_buffer("weight_fp4", None, persistent=False)
        self.register_buffer("weight_scale", None, persistent=False)
        self.register_buffer("weight_global_scale", None, persistent=False)
        if options.materialize_on_wrap and linear.weight.is_cuda:
            self.materialize_weight(linear.weight.device)

    @property
    def _tf_kernel(self):
        return _require_tf_kernel()

    def materialize_weight(self, device: torch.device | str) -> None:
        """Quantize the BF16 weight once and keep the packed cache on ``device``."""
        device = torch.device(device)
        if device.type != "cuda":
            raise RuntimeError("tf-kernel NVFP4 weights must be materialized on CUDA")
        source = self.linear.weight.detach() if self.linear is not None else self._weight_cpu
        if source is None:
            raise RuntimeError("NVFP4 weight source was discarded and cannot be rebuilt")
        weight = source.to(device=device, dtype=torch.bfloat16, non_blocking=True).contiguous()
        global_scale = _global_scale(weight)
        packed, scales = self._tf_kernel.scaled_fp4_quant(weight, global_scale)
        self.weight_fp4 = packed
        self.weight_scale = scales
        self.weight_global_scale = global_scale
        if self.options.fp16_weight_storage == "discard":
            self._weight_cpu = None
            if self.linear is not None:
                self.linear = None

    def _weight_ready(self, device: torch.device) -> None:
        if self.weight_fp4 is None or self.weight_fp4.device != device:
            self.materialize_weight(device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not x.is_cuda:
            if self.linear is not None:
                return self.linear(x)
            if self._weight_cpu is None:
                raise RuntimeError("NVFP4Linear has no CPU fallback after weight discard")
            bias = self.bias.to(x.dtype) if self.bias is not None else None
            return torch.nn.functional.linear(x, self._weight_cpu.to(x.dtype), bias)
        if x.dtype not in (torch.float16, torch.bfloat16):
            if not self.options.cast_inputs:
                if self.linear is None:
                    raise RuntimeError("cast_inputs=False requires retained BF16 weights")
                return self.linear(x)
            original_dtype = x.dtype
            x_fp = x.to(torch.bfloat16)
        else:
            original_dtype = x.dtype
            x_fp = x
        shape = x_fp.shape
        x_2d = x_fp.reshape(-1, self.in_features).contiguous()
        self._weight_ready(x_2d.device)
        input_global_scale = _global_scale(x_2d)
        input_fp4, input_scale = self._tf_kernel.scaled_fp4_quant(x_2d, input_global_scale)
        alpha = 1.0 / (input_global_scale * self.weight_global_scale)
        output_dtype = x_fp.dtype
        output = self._tf_kernel.cutlass_scaled_fp4_mm(
            input_fp4,
            self.weight_fp4,
            input_scale,
            self.weight_scale,
            alpha,
            output_dtype,
        )
        bias = self.bias
        if bias is None and self.linear is not None:
            bias = self.linear.bias
        if bias is not None:
            output = output + bias.to(device=output.device, dtype=output.dtype)
        output = output.reshape(*shape[:-1], self.out_features)
        if self.options.cast_output_back and output.dtype != original_dtype:
            output = output.to(original_dtype)
        return output


def _matches(name: str, include_names: Iterable[str] | None, exclude_names: Iterable[str]) -> bool:
    if include_names is not None and not any(token in name for token in include_names):
        return False
    return not any(token and token in name for token in exclude_names)


def replace_linear_layers_with_tf_kernel_nvfp4(
    module: nn.Module,
    *,
    include_names: Iterable[str] | None = None,
    exclude_names: Iterable[str] = (),
    options: NVFP4GemmOptions = NVFP4GemmOptions(),
) -> int:
    """Replace selected DiT Linear projections with native tf-kernel NVFP4."""
    selected = 0

    def recurse(prefix: str, parent: nn.Module) -> None:
        nonlocal selected
        for child_name, child in list(parent.named_children()):
            name = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child, nn.Linear) and _matches(name, include_names, exclude_names):
                setattr(parent, child_name, NVFP4Linear(child, options=options))
                selected += 1
            else:
                recurse(name, child)

    recurse("", module)
    return selected


def count_tf_kernel_nvfp4_layers(
    module: nn.Module,
    *,
    include_names: Iterable[str] | None = None,
    exclude_names: Iterable[str] = (),
) -> int:
    return sum(
        isinstance(child, nn.Linear) and _matches(name, include_names, exclude_names)
        for name, child in module.named_modules()
    )
