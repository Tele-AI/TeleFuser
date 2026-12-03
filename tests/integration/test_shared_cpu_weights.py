"""Shared CPU weight offload for replicated DiT workers."""

from copy import deepcopy

import pytest
import torch
import torch.distributed as dist

try:
    from telefuser.core.base_stage import with_model_offload
    from telefuser.core.config import ModelRuntimeConfig, OffloadConfig, ParallelConfig, WeightOffloadType
    from telefuser.core.module_manager import ModuleManager
    from telefuser.models.qwen_image_dit import QwenImageDiT
    from telefuser.models.wan_video_dit import WanModel
    from telefuser.pipelines.qwen_image.dit_denoising import DitDenoisingStage
    from telefuser.pipelines.wan_video.moe_dit_denoising import MoeDitDenoisingStage
    from telefuser.worker import ParallelWorker
except ImportError as exc:
    pytest.skip(str(exc), allow_module_level=True)


class _ExpertSwitchStage(MoeDitDenoisingStage):
    def check_expert_switches(self, inputs: list[torch.Tensor], expected: list[torch.Tensor]) -> bool:
        experts = (self.dit_high, self.dit_low)
        original = [[p.data_ptr() for p in expert.parameters()] for expert in experts]
        assert all(p.is_shared() for expert in experts for p in expert.parameters())
        for expert, config in self._replicated_offload_models():
            assert all(p.is_pinned() == config.offload_config.pin_cpu_memory for p in expert.parameters())
        for pin_memory in (True, False):
            for index, expert in enumerate(experts):
                expert.onload_device(self.device, non_blocking=pin_memory)
                assert all(p.device == self.device for p in expert.parameters())
                torch.testing.assert_close(expert(*inputs), expected[index])
                expert.counter.add_(1)
                expert.offload_device(pin_memory=pin_memory)
                assert all(p.is_shared() for p in expert.parameters())
                assert [p.data_ptr() for p in expert.parameters()] == original[index]
                assert not expert._cpu_pinned_param_cache

        assert all(expert.counter.item() == 2 for expert in experts)
        dist.barrier()
        return True


@pytest.mark.multi_gpu
@pytest.mark.skipif(torch.version.cuda is None or torch.cuda.device_count() < 2, reason="Requires two CUDA devices")
def test_moe_workers_reuse_shared_cpu_parameters() -> None:
    config = ModelRuntimeConfig(
        device_type="cuda",
        parallel_config=ParallelConfig(device_ids=[0, 1], cfg_degree=2),
        offload_config=OffloadConfig(offload_type=WeightOffloadType.MODEL_CPU_OFFLOAD),
    )
    manager = ModuleManager(device="cpu")
    for index in range(2):
        expert = (
            WanModel(
                dim=24,
                in_dim=4,
                ffn_dim=48,
                out_dim=4,
                text_dim=16,
                freq_dim=16,
                eps=1e-6,
                patch_size=(1, 2, 2),
                num_heads=2,
                num_layers=1,
                has_image_input=False,
            )
            .eval()
            .requires_grad_(False)
        )
        expert.dtype = torch.float32
        expert.head.head.bias.fill_(index)
        expert.register_buffer("counter", torch.tensor(0))
        manager.add_module(expert, "wan_video_dit")

    low_config = deepcopy(config)
    low_config.offload_config.pin_cpu_memory = False
    stage = _ExpertSwitchStage("denoise", manager, config, low_config, scheduler=None)
    inputs = [torch.randn(1, 4, 1, 4, 4), torch.ones(1), torch.randn(1, 2, 16)]
    expected = [deepcopy(model).cuda()(*(tensor.cuda() for tensor in inputs)).cpu() for model in manager.modules]
    worker = ParallelWorker(stage)
    try:
        assert worker.check_expert_switches(inputs, expected, sync=True)
        assert all(model.counter.item() == 0 for model in manager.modules)
    finally:
        worker.close()


class _QwenStage(DitDenoisingStage):
    @with_model_offload(["dit"])
    def denoise(self, *args: torch.Tensor) -> torch.Tensor:
        assert len(self.dit._shared_cpu_params) == len(list(self.dit.parameters()))
        assert all(source.is_pinned() for source in self.dit._shared_cpu_params.values())
        assert not self.dit._cpu_pinned_param_cache
        return self.dit(*args).cpu()


@pytest.mark.multi_gpu
@pytest.mark.skipif(torch.version.cuda is None or torch.cuda.device_count() < 2, reason="Requires two CUDA devices")
def test_qwen_forward_matches_single_device_after_worker_restart() -> None:
    config = ModelRuntimeConfig(
        device_type="cuda",
        parallel_config=ParallelConfig(device_ids=[0, 1], cfg_degree=2),
        offload_config=OffloadConfig(offload_type=WeightOffloadType.MODEL_CPU_OFFLOAD),
    )
    expert = QwenImageDiT(num_layers=1).eval().requires_grad_(False)
    expert.set_attention_config(config.attention_config)
    manager = ModuleManager(device="cpu")
    manager.add_module(expert, "qwen_image_dit")
    stage = _QwenStage("qwen", manager, config, scheduler=None)
    inputs = (torch.randn(1, 16, 4, 4), torch.ones(1), torch.randn(1, 2, 3584), torch.ones(1, 2, dtype=torch.bool))
    expected = deepcopy(expert).cuda()(*(tensor.cuda() for tensor in inputs)).cpu()
    for _ in range(2):
        worker = ParallelWorker(stage)
        try:
            for _ in range(2):
                torch.testing.assert_close(worker.denoise(*inputs, sync=True), expected)
        finally:
            worker.close()
