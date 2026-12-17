"""Vidu S3 checkpoint-format operations (ported from upstream c03189a)."""

from telefuser.kernel.triton.vidu_s3.moe import (
    ExpertRouting,
    combine,
    combine_routes,
    count_routes,
    dispatch,
    expert_tile_rows,
    grouped_bf16_linear,
    grouped_bf16_matmul,
    grouped_matmul,
    grouped_w4a8_linear,
    prefix_routes,
    quantize_expert_rows,
    quantize_grouped_rows,
    scatter_routes,
)

__all__ = [
    "ExpertRouting",
    "expert_tile_rows",
    "count_routes",
    "prefix_routes",
    "scatter_routes",
    "dispatch",
    "quantize_expert_rows",
    "grouped_matmul",
    "quantize_grouped_rows",
    "grouped_w4a8_linear",
    "grouped_bf16_matmul",
    "grouped_bf16_linear",
    "combine_routes",
    "combine",
]
