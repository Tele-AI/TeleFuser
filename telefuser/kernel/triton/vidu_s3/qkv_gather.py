# Adapted from shengshu-ai/Vidu-S3 @ c03189aacaf4aed85d3cb26ef35ddae150c3086f.
# See telefuser/models/vidu_s3/LICENSE and NOTICE for upstream terms.
"""Wire format for Pro video QKV inputs: INT8 rows + raw FP32 scale bytes."""

from __future__ import annotations

import torch
import torch.distributed as dist
import triton
import triton.language as tl
from torch import Tensor

from telefuser.distributed.vidu_s3 import gather_sequence

from .w4a8 import w4a8_quantize_rows


# The wire row stride is only guaranteed to align to 4 B, so move the bits in 32-bit words.
@triton.jit
def pack_rows(Q_WORDS, SCALE, PACKET, WORDS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    words = tl.load(Q_WORDS + row * WORDS + col, col < WORDS, other=0)
    tl.store(PACKET + row * (WORDS + 1) + col, words, col < WORDS)
    bits = tl.load(SCALE + row).to(tl.int32, bitcast=True)
    tl.store(PACKET + row * (WORDS + 1) + WORDS, bits)


@triton.jit
def unpack_rows(
    PACKET,
    Q_WORDS,
    SCALE,
    WORDS: tl.constexpr,
    PACKET_WORDS: tl.constexpr,
    COUNTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    local_row, rank = tl.program_id(0), tl.program_id(1)
    count = 0
    row_offset = 0
    start = 0
    for i in tl.static_range(len(COUNTS)):
        count = tl.where(rank == i, COUNTS[i], count)
        row_offset = tl.where(rank == i, start, row_offset)
        start += COUNTS[i]

    if local_row < count:
        row = row_offset.to(tl.int64) + local_row
        packet_row = PACKET + rank.to(tl.int64) * PACKET_WORDS + local_row.to(tl.int64) * (WORDS + 1)
        col = tl.arange(0, BLOCK)
        words = tl.load(packet_row + col, col < WORDS, other=0)
        tl.store(Q_WORDS + row * WORDS + col, words, col < WORDS)
        bits = tl.load(packet_row + WORDS)
        tl.store(SCALE + row, bits.to(tl.float32, bitcast=True))


def gather_quantized_rows(
    x: Tensor,
    inv_smooth: Tensor,
    counts: tuple[int, ...],
    group: dist.ProcessGroup,
) -> tuple[Tensor, Tensor]:
    """Quantize local rows and gather them in rank order with shared column-TP smoothing."""
    with torch.cuda.device(x.device):
        quantized, row_scale = w4a8_quantize_rows(x.contiguous(), inv_smooth)
        local_rows, padded_k = quantized.shape
        total_rows = sum(counts)
        if total_rows == 0:
            return quantized, row_scale

        # Align each rank's packet for NCCL without changing the wire row stride.
        max_rows = max(counts)
        row_bytes = padded_k + 4
        packet_bytes = triton.cdiv(max_rows * row_bytes, 16) * 16
        packet = quantized.new_empty((packet_bytes,), dtype=torch.uint8)
        words = padded_k // 4
        block = triton.next_power_of_2(words)
        if local_rows:
            pack_rows[(local_rows,)](quantized.view(torch.int32), row_scale, packet.view(torch.int32), words, block)
        used_bytes = local_rows * row_bytes
        if used_bytes < packet_bytes:
            packet[used_bytes:].zero_()

        gathered = gather_sequence(packet, (packet_bytes,) * len(counts), group)
        quantized = quantized.new_empty((total_rows, padded_k))
        row_scale = row_scale.new_empty((total_rows,))
        unpack_rows[(max_rows, len(counts))](
            gathered.view(torch.int32),
            quantized.view(torch.int32),
            row_scale,
            words,
            packet_bytes // 4,
            counts,
            block,
        )
    return quantized, row_scale
