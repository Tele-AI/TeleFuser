"""Vidu S3 checkpoint-format operations (ported from upstream c03189a)."""

from telefuser.kernel.triton.vidu_s3.int8 import (
    grouped_matmul,
    int8_linear,
    int8_linear_prequantized,
    int8_matmul,
    int8_quantize_groups,
    maximum_with_nan,
    quantize_groups,
    quantize_rows,
    weight_layout,
)

__all__ = [
    "maximum_with_nan",
    "quantize_groups",
    "grouped_matmul",
    "quantize_rows",
    "int8_quantize_groups",
    "weight_layout",
    "int8_matmul",
    "int8_linear_prequantized",
    "int8_linear",
]
