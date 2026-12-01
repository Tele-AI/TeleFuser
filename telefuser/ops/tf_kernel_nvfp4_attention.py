"""Optional native FP4 attention path exposed by TeleFuser.

The tf-kernel implementation is SageAttention3's Blackwell block-scaled
kernel.  It accepts Q/K/V in ``[B, H, L, D]`` and performs its own FP4
quantization.  This adapter keeps the public TeleFuser convention
``[B, L, H, D]`` and is intentionally opt-in for models whose attention
semantics match SageAttention3 (LTX's quality profile leaves attention BF16).
"""

from __future__ import annotations

import torch

try:
    import tf_kernel
except ImportError:  # pragma: no cover - optional CUDA dependency
    tf_kernel = None


def tf_kernel_nvfp4_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    is_causal: bool = False,
) -> torch.Tensor:
    """Run Blackwell SageAttention3 FP4 attention on ``[B, L, H, D]`` tensors."""
    if tf_kernel is None or not getattr(tf_kernel, "FP4_AVAILABLE", False):
        raise RuntimeError("tf-kernel SageAttention3 FP4 operators are unavailable")
    if not (query.ndim == key.ndim == value.ndim == 4):
        raise ValueError("NVFP4 attention expects [batch, sequence, heads, head_dim] tensors")
    if query.shape[0] != key.shape[0] or query.shape[2:] != key.shape[2:]:
        raise ValueError("query and key must have matching batch/head dimensions")
    if key.shape[:1] + key.shape[2:] != value.shape[:1] + value.shape[2:]:
        raise ValueError("key and value must have matching batch/head dimensions")
    if query.shape[-1] >= 256:
        raise ValueError("SageAttention3 FP4 requires head_dim < 256")
    # tf-kernel's SageAttention3 adapter owns the quantization and packed
    # scale layout; no TorchAO or PyTorch FP4 emulation is involved.
    return (
        tf_kernel.sageattn3_blackwell(
            query.transpose(1, 2).contiguous(),
            key.transpose(1, 2).contiguous(),
            value.transpose(1, 2).contiguous(),
            is_causal=is_causal,
        )
        .transpose(1, 2)
        .contiguous()
    )


def enable_ltx_tf_kernel_nvfp4_attention(transformer: torch.nn.Module) -> int:
    """Install the adapter on compatible Diffusers LTX attention modules.

    This is opt-in because LTX uses rotary/cross-attention semantics that must
    be validated with the target checkpoint. Modules with an explicit mask are
    rejected by the processor and should use the model's BF16 processor.
    """
    from diffusers.models.transformers.transformer_ltx import LTXAttention

    replaced = 0
    for module in transformer.modules():
        if isinstance(module, LTXAttention):
            module.set_processor(LTXNVFP4AttentionProcessor())
            replaced += 1
    return replaced


class LTXNVFP4AttentionProcessor:
    """Diffusers processor using tf-kernel SageAttention3 after LTX QKV setup."""

    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        image_rotary_emb=None,
    ) -> torch.Tensor:
        if attention_mask is not None:
            raise ValueError("LTX NVFP4 attention does not support explicit attention masks")
        from diffusers.models.embeddings import apply_rotary_emb

        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states
        query = attn.norm_q(attn.to_q(hidden_states))
        key = attn.norm_k(attn.to_k(encoder_hidden_states))
        value = attn.to_v(encoder_hidden_states)
        if image_rotary_emb is not None:
            query = apply_rotary_emb(query, image_rotary_emb)
            key = apply_rotary_emb(key, image_rotary_emb)
        query = query.unflatten(2, (attn.heads, -1))
        key = key.unflatten(2, (attn.heads, -1))
        value = value.unflatten(2, (attn.heads, -1))
        output = tf_kernel_nvfp4_attention(query, key, value)
        output = output.flatten(2, 3).to(query.dtype)
        return attn.to_out[1](attn.to_out[0](output))
