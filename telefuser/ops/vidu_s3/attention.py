"""Vidu layouts routed through TeleFuser's attention dispatch."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from torch import Tensor

from telefuser.core.config import AttentionConfig, AttnImplType
from telefuser.ops.attention import attention

_CONFIG: ContextVar[AttentionConfig | None] = ContextVar("vidu_s3_attention", default=None)


@contextmanager
def attention_scope(config: AttentionConfig) -> Iterator[None]:
    """Keep backend choice local to a stage call and its worker."""
    token = _CONFIG.set(config)
    try:
        yield
    finally:
        _CONFIG.reset(token)


def flash_attn_func(q: Tensor, k: Tensor, v: Tensor, *, causal: bool = False) -> Tensor:
    config = _CONFIG.get() or AttentionConfig.dense_attention(AttnImplType.TORCH_SDPA)
    return attention(q, k, v, attention_config=config, is_causal=causal)


def sage_attention(q: Tensor, k: Tensor, v: Tensor, *, tensor_layout: str = "NHD") -> Tensor:
    if tensor_layout not in ("NHD", "HND"):
        raise ValueError(f"Unsupported Vidu attention layout: {tensor_layout}")
    layout = "BSND" if tensor_layout == "NHD" else "BNSD"
    config = _CONFIG.get() or AttentionConfig.dense_attention(AttnImplType.TORCH_SDPA)
    return attention(q, k, v, attention_config=config, input_layout=layout, output_layout=layout)
