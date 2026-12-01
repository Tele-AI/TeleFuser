"""Tests for TeleFuser's native tf-kernel NVFP4 wrapper."""

from types import SimpleNamespace

import pytest
import torch

from telefuser.ops import tf_kernel_nvfp4_linear as nvfp4


def _fake_tf_kernel() -> SimpleNamespace:
    return SimpleNamespace(FP4_AVAILABLE=True)


def test_activation_quantization_is_cached_per_tensor() -> None:
    calls = 0

    class FakeKernel:
        def scaled_fp4_quant(self, value: torch.Tensor, scale: torch.Tensor):
            nonlocal calls
            calls += 1
            return value, scale

    inputs = torch.randn(2, 16)
    first = nvfp4._quantize_activation(inputs, 16, FakeKernel())
    second = nvfp4._quantize_activation(inputs, 16, FakeKernel())
    assert calls == 1
    assert first is second


def test_nvfp4_requires_native_tf_kernel(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(nvfp4, "tf_kernel", None)
    with pytest.raises(ImportError, match="tf-kernel is required"):
        nvfp4.NVFP4Linear(torch.nn.Linear(16, 8))


def test_nvfp4_selection_and_cpu_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(nvfp4, "tf_kernel", _fake_tf_kernel())
    model = torch.nn.Module()
    model.ff = torch.nn.Sequential(torch.nn.Linear(16, 16), torch.nn.Linear(16, 16))
    model.attn = torch.nn.Linear(16, 16)
    reference = model.ff[0]
    count = nvfp4.replace_linear_layers_with_tf_kernel_nvfp4(
        model, include_names=("ff.",), options=nvfp4.NVFP4GemmOptions(materialize_on_wrap=False)
    )
    assert count == 2
    assert isinstance(model.ff[0], nvfp4.NVFP4Linear)
    assert isinstance(model.ff[1], nvfp4.NVFP4Linear)
    assert isinstance(model.attn, torch.nn.Linear)
    inputs = torch.randn(2, 16)
    torch.testing.assert_close(
        model.ff[0](inputs),
        reference(inputs),
        atol=3e-3,
        rtol=3e-3,
    )


def test_nvfp4_rejects_non_aligned_inner_dimension(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(nvfp4, "tf_kernel", _fake_tf_kernel())
    with pytest.raises(ValueError, match="divisible by 16"):
        nvfp4.NVFP4Linear(torch.nn.Linear(15, 8))
