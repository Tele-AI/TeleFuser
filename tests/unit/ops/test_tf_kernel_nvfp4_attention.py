"""Tests for the optional tf-kernel SageAttention3 adapter."""

from importlib import import_module
from types import SimpleNamespace

import pytest
import torch

nvfp4_attn = import_module("telefuser.ops.tf_kernel_nvfp4_attention")


def test_attention_adapter_converts_layout(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = {}

    def fake_attention(q, k, v, **kwargs):
        seen["shapes"] = (q.shape, k.shape, v.shape)
        return q

    monkeypatch.setattr(
        nvfp4_attn,
        "tf_kernel",
        SimpleNamespace(FP4_AVAILABLE=True, sageattn3_blackwell=fake_attention),
    )
    q = torch.randn(2, 7, 4, 32, dtype=torch.bfloat16)
    output = nvfp4_attn.tf_kernel_nvfp4_attention(q, q, q)
    assert seen["shapes"] == (torch.Size((2, 4, 7, 32)),) * 3
    assert output.shape == q.shape


def test_attention_adapter_rejects_large_head_dim(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(nvfp4_attn, "tf_kernel", SimpleNamespace(FP4_AVAILABLE=True))
    q = torch.randn(1, 2, 1, 256)
    with pytest.raises(ValueError, match="head_dim"):
        nvfp4_attn.tf_kernel_nvfp4_attention(q, q, q)
