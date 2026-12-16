# Adapted from shengshu-ai/Vidu-S3 @ c03189aacaf4aed85d3cb26ef35ddae150c3086f.
# See telefuser/models/vidu_s3/LICENSE and NOTICE for upstream terms.
"""SwiGLU and FC2 activation quantization for the INT8 Refiner."""

import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.language.extra.cuda import libdevice

from . import int8
from .int8 import maximum_with_nan


@triton.jit
def swiglu_quantize(
    GATE_UP,
    QUANTIZED,
    SCALES,
    M: tl.constexpr,
    K: tl.constexpr,
    GROUPS: tl.constexpr,
    PACKED_ROW: tl.constexpr,
    PACKED_COL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    group = tl.program_id(1).to(tl.int64)
    columns = group * GROUP_SIZE + tl.arange(0, GROUP_SIZE)
    offsets = rows[:, None] * K + columns[None, :]
    packed_offsets = rows[:, None] * PACKED_ROW + columns[None, :] * PACKED_COL
    valid = rows[:, None] < M
    gate = tl.load(GATE_UP + packed_offsets, valid, other=0).to(tl.float32)
    up = tl.load(GATE_UP + packed_offsets + K * PACKED_COL, valid, other=0).to(tl.float32)
    silu = tl.div_rn(gate, 1.0 + libdevice.exp(-gate))
    hidden = (silu * up).to(tl.bfloat16, fp_downcast_rounding="rtne")
    values = hidden.to(tl.float32)
    amax = tl.reduce(tl.abs(values), axis=1, combine_fn=maximum_with_nan)
    scale = tl.maximum(amax, 1.0e-6, propagate_nan=tl.PropagateNan.ALL) * (1.0 / 127.0)
    quantized = libdevice.nearbyint(tl.div_rn(values, scale[:, None]))
    quantized = tl.minimum(tl.maximum(quantized, -127.0), 127.0).to(tl.int8)
    tl.store(QUANTIZED + offsets, quantized, valid)
    tl.store(SCALES + rows * GROUPS + group, scale, rows < M)


def refiner_swiglu(x: Tensor, mlp) -> Tensor:
    """Fuse BF16 SwiGLU and G64 activation quantization for an INT8 GatedMLP."""
    packed = mlp.linear_fc1(x)
    packed = packed.reshape(-1, packed.shape[-1])
    fc2 = mlp.linear_fc2
    m, packed_width = packed.shape
    k = packed_width // 2
    n, groups = fc2.weight_scale.shape
    output = torch.empty((m, n), device=x.device, dtype=x.dtype)
    if m:
        quantized = torch.empty((m, k), device=x.device, dtype=torch.int8)
        scales = torch.empty((m, groups), device=x.device, dtype=torch.float32)
        with torch.cuda.device(x.device):
            swiglu_quantize[(triton.cdiv(m, 16), groups)](
                packed,
                quantized,
                scales,
                m,
                k,
                groups,
                packed.stride(0),
                packed.stride(1),
                16,
                64,
                num_warps=4,
                enable_fp_fusion=False,
            )
            int8.int8_matmul(quantized, scales, fc2.weight, fc2.weight_scale, output)
    output = output.reshape(*x.shape[:-1], n)
    return output if fc2.bias is None else output + fc2.bias
