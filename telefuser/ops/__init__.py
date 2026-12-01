"""Custom operations module for TeleFuser.

Provides activation functions, feed-forward networks, normalization layers,
rotary position embeddings, and attention implementations optimized for video generation.

All operations support torch.compile via automatic dispatch:
- In compile mode: PyTorch native implementations
- In eager mode: Optimized kernels (Triton on CUDA)
"""

from __future__ import annotations

from .activations import silu_and_mul_reuse_input
from .base import CustomOp, CustomOpFunction
from .custom_op import TritonKernelWrapper, register_custom_op
from .moe import grouped_expert_forward, route_topk
from .neighborhood_attention import (
    configure_neighborhood_attention_kv_parallelism,
    natten_available,
    neighborhood_attention_3d,
)
from .normalization import (
    AdaLayerNormContinuous,
    LayerNorm,
    RMSNorm,
    fused_scale_shift,
    indexed_gate,
    indexed_rmsnorm_scale_shift,
    indexed_scale_shift,
    modulate,
)
from .rotary import apply_qk_norm_rope_neox, apply_rotary_emb
from .tf_kernel_nvfp4_attention import (
    LTXNVFP4AttentionProcessor,
    enable_ltx_tf_kernel_nvfp4_attention,
    tf_kernel_nvfp4_attention,
)
from .tf_kernel_nvfp4_linear import (
    NVFP4GemmOptions,
    NVFP4Linear,
    count_tf_kernel_nvfp4_layers,
    replace_linear_layers_with_tf_kernel_nvfp4,
)

__all__ = [
    # Base classes
    "CustomOp",
    "CustomOpFunction",
    # Custom op registration
    "register_custom_op",
    "TritonKernelWrapper",
    # Normalization
    "RMSNorm",
    "LayerNorm",
    "AdaLayerNormContinuous",
    "fused_scale_shift",
    "modulate",
    "configure_neighborhood_attention_kv_parallelism",
    "indexed_gate",
    "indexed_rmsnorm_scale_shift",
    "indexed_scale_shift",
    "route_topk",
    "grouped_expert_forward",
    # Neighborhood attention
    "natten_available",
    "neighborhood_attention_3d",
    # Rotary
    "apply_rotary_emb",
    "apply_qk_norm_rope_neox",
    "silu_and_mul_reuse_input",
    # Native Blackwell NVFP4
    "NVFP4GemmOptions",
    "NVFP4Linear",
    "count_tf_kernel_nvfp4_layers",
    "replace_linear_layers_with_tf_kernel_nvfp4",
    "tf_kernel_nvfp4_attention",
    "LTXNVFP4AttentionProcessor",
    "enable_ltx_tf_kernel_nvfp4_attention",
]
