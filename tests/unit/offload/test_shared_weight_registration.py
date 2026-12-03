"""Test rollback and storage ownership using the actual CUDA registration API."""

import pytest
import torch

from telefuser.core.base_model import BaseModel
from telefuser.core.base_stage import BaseStage
from telefuser.core.config import ModelRuntimeConfig
from telefuser.offload.model_offload import SharedWeightRegistration


def test_stage_discovers_supported_models_by_default() -> None:
    config = ModelRuntimeConfig(device_type="cpu")
    stage = BaseStage("mixed", config)
    stage.model_names = ["dit", "absent", "optional", "linear"]
    stage.dit = BaseModel().eval()
    stage.optional = None
    stage.linear = torch.nn.Linear(1, 1)
    assert stage._replicated_offload_models() == ((stage.dit, config),)

    stage._share_cpu_weights = False
    assert stage._replicated_offload_models() == ()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.cuda is None, reason="Requires CUDA")
def test_partial_registration_failure_keeps_shared_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    model = BaseModel().eval()
    shared = torch.arange(16.0).share_memory_()
    model.left = torch.nn.Parameter(shared[1::2], requires_grad=False)
    model.right = torch.nn.Parameter(shared[2::2], requires_grad=False)
    model.bias = torch.nn.Parameter(torch.ones(7).share_memory_(), requires_grad=False)
    model._retain_shared_cpu_parameters()
    runtime = torch.cuda.cudart()
    real_register = runtime.cudaHostRegister
    calls = []

    def fail_second(address: int, size: int, flags: int):
        calls.append(address)
        if len(calls) == 2:
            # An invalid flag produces a real, recoverable CUDA registration error.
            flags = 0x80000000
        return real_register(address, size, flags)

    monkeypatch.setattr(runtime, "cudaHostRegister", fail_second)
    registration = SharedWeightRegistration()
    try:
        sources = model._shared_cpu_params.values()
        registration.register(sources)
        registration.register(sources)
        assert calls == [shared.data_ptr(), model.bias.data_ptr()]
        assert all(p.is_shared() and not p.is_pinned() for p in model.parameters())
        model.onload_device(torch.device("cuda"))
        torch.testing.assert_close(model.left.cpu(), shared[1::2])
        model.offload_device()
        assert not model._cpu_pinned_param_cache
        assert model.left.data_ptr() == shared[1::2].data_ptr()
        assert model.right.data_ptr() == shared[2::2].data_ptr()
        assert model.right.stride() == (2,)
    finally:
        registration.close()
