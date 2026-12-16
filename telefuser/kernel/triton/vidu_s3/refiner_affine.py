# Adapted from shengshu-ai/Vidu-S3 @ c03189aacaf4aed85d3cb26ef35ddae150c3086f.
# See telefuser/models/vidu_s3/LICENSE and NOTICE for upstream terms.
"""Elementwise post-RMS modulation for the INT8 Refiner."""

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def refiner_affine_kernel(
    X,
    INVERSE,
    MODULATION,
    SELECTOR,
    RESIDUAL,
    OUT,
    H,
    TILES_PER_ROW: tl.constexpr,
    HAS_TAIL: tl.constexpr,
    X_BATCH: tl.constexpr,
    X_ROW: tl.constexpr,
    X_COL: tl.constexpr,
    INVERSE_BATCH: tl.constexpr,
    INVERSE_ROW: tl.constexpr,
    MOD_ROW: tl.constexpr,
    MOD_COL: tl.constexpr,
    SELECTOR_ROW: tl.constexpr,
    RES_BATCH: tl.constexpr,
    RES_ROW: tl.constexpr,
    RES_COL: tl.constexpr,
    OUT_BATCH: tl.constexpr,
    OUT_ROW: tl.constexpr,
    OUT_COL: tl.constexpr,
    ADD_RESIDUAL: tl.constexpr,
    HAS_SELECTOR: tl.constexpr,
    BLOCK: tl.constexpr,
):
    tile = tl.program_id(0)
    batch = tl.program_id(1).to(tl.int64)
    token = (tile // TILES_PER_ROW).to(tl.int64)
    col = (tile % TILES_PER_ROW).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    if HAS_TAIL:
        valid = col < H
    else:
        valid = tl.full((BLOCK,), True, tl.int1)
    value = tl.load(X + batch * X_BATCH + token * X_ROW + col * X_COL, valid, other=0).to(tl.float32)
    inverse = tl.load(INVERSE + batch * INVERSE_BATCH + token * INVERSE_ROW)
    normalized = value * inverse
    modulation = MODULATION
    if HAS_SELECTOR:
        index = tl.load(SELECTOR + token * SELECTOR_ROW).to(tl.int64)
        modulation = modulation + index * MOD_ROW
    scaled = normalized * tl.load(modulation + col * MOD_COL, valid, other=0)
    delta = scaled.to(tl.bfloat16, fp_downcast_rounding="rtne")
    if ADD_RESIDUAL:
        original = tl.load(
            RESIDUAL + batch * RES_BATCH + token * RES_ROW + col * RES_COL,
            valid,
            other=0,
        ).to(tl.float32)
        delta = (original + delta.to(tl.float32)).to(tl.bfloat16, fp_downcast_rounding="rtne")
    tl.store(OUT + batch * OUT_BATCH + token * OUT_ROW + col * OUT_COL, delta, valid)


def refiner_affine(
    x: Tensor,
    modulation: Tensor,
    residual: Tensor | None = None,
    *,
    selector: Tensor | None = None,
) -> Tensor:
    """Modulate CUDA BF16 [B,Tlocal,H] rows using FP32 modulation.

    Supply one [H] row, or a [2,H] table with a local integer [Tlocal] selector (0 or 1) shared across batches.
    """
    out = torch.empty_like(x)
    batch, tokens, hidden = x.shape
    if not tokens or not hidden:
        return out

    value = x.float()
    inverse = torch.rsqrt(value.square().mean(dim=-1, keepdim=True) + 1e-6)
    block = 1024
    tiles_per_row = triton.cdiv(hidden, block)
    original = x if residual is None else residual
    with torch.cuda.device(x.device):
        refiner_affine_kernel[(tokens * tiles_per_row, batch)](
            x,
            inverse,
            modulation,
            modulation if selector is None else selector,
            original,
            out,
            hidden,
            tiles_per_row,
            hidden % block != 0,
            x.stride(0),
            x.stride(1),
            x.stride(2),
            inverse.stride(0),
            inverse.stride(1),
            modulation.stride(0) if selector is not None else 0,
            modulation.stride(-1),
            selector.stride(0) if selector is not None else 0,
            original.stride(0),
            original.stride(1),
            original.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            residual is not None,
            selector is not None,
            block,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out
