"""GPU numerical checks for packed Music3 FFNs, odd sequence padding and Sol."""

from __future__ import annotations

from copy import deepcopy

import pytest
import torch

from telefuser.core.base_stage import BaseStage
from telefuser.core.config import AttentionConfig, ModelRuntimeConfig, ParallelConfig
from telefuser.distributed.device_mesh import create_device_mesh_from_config, get_group
from telefuser.models.minimax_music3.acceleration import Music3FlowAdapter
from telefuser.worker import ParallelWorker


class _Music3ParityStage(BaseStage):
    def __init__(self, tp: int, sp: int, sol: bool) -> None:
        from diffusers.models.transformers.transformer_minimax_music3 import MiniMaxMusic3Transformer1DModel

        super().__init__(
            "music3-parity",
            ModelRuntimeConfig(
                parallel_config=ParallelConfig(
                    device_ids=list(range(tp * sp)),
                    tp_degree=tp,
                    sp_ulysses_degree=sp,
                )
            ),
        )
        torch.manual_seed(41)
        source = (
            MiniMaxMusic3Transformer1DModel(
                in_channels=8,
                condition_dim=16,
                num_layers=2,
                num_attention_heads=4,
                attention_head_dim=64,
                ff_inner_dim=256,
                rotary_dim=32,
                fourier_embedding_dim=32,
            )
            .eval()
            .to(torch.bfloat16)
        )
        config = (
            AttentionConfig.sol_attention(dense_timesteps=0, dense_layers=0, tau=-1000, sol_fp8=True)
            if sol
            else AttentionConfig()
        )
        self.reference = Music3FlowAdapter(source, config)
        self.parallel = Music3FlowAdapter(deepcopy(source), config, cuda_graph=True)
        self.empty_cache_after_call = False

    def parallel_models(self) -> None:
        mesh = create_device_mesh_from_config(self.model_runtime_config.parallel_config)
        self.parallel.parallelize(get_group(mesh, "tp"), get_group(mesh, "ulysses"))
        self.parallel.to(self.device)
        self.reference.to(self.device)

    @torch.inference_mode()
    def compare(self, x: torch.Tensor, condition: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        t = torch.tensor([0.25], device=x.device, dtype=x.dtype)
        expected = self.reference(x, t, condition, return_dict=False)[0]
        actual = self.parallel(x, t, condition, return_dict=False)[0]
        return expected.cpu(), actual.cpu()


@pytest.mark.gpu
@pytest.mark.multi_gpu
@pytest.mark.distributed
@pytest.mark.parametrize(
    "tp,sp,sol", [(2, 1, False), (4, 1, False), (1, 2, False), (1, 4, False), (2, 2, False), (2, 2, True)]
)
def test_music3_fm_parallel_matches_unsharded(tp: int, sp: int, sol: bool) -> None:
    if torch.cuda.device_count() < tp * sp:
        pytest.skip(f"requires {tp * sp} CUDA devices")
    pytest.importorskip("diffusers.models.transformers.transformer_minimax_music3")
    torch.manual_seed(43)
    # 258 total tokens including the timestep: deliberately uneven for SP4.
    x = torch.randn(1, 8, 257, dtype=torch.bfloat16)
    condition = torch.randn(1, 257, 16, dtype=torch.bfloat16)
    worker = ParallelWorker(_Music3ParityStage(tp, sp, sol))
    try:
        expected, actual = worker.compare(x, condition, sync=True)
    finally:
        worker.close()
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=3e-2, atol=3e-2)


class _Music3SemanticParityStage(BaseStage):
    def __init__(self, degree: int) -> None:
        from diffusers.models.transformers.minimax_music3_rvq_depth_decoder import MiniMaxMusic3RVQDepthDecoder
        from transformers import Qwen3Config, Qwen3ForCausalLM

        super().__init__(
            "music3-semantic-parity",
            ModelRuntimeConfig(
                parallel_config=ParallelConfig(device_ids=list(range(degree)), tp_degree=degree),
            ),
        )
        torch.manual_seed(47)
        config = Qwen3Config(
            hidden_size=2048,
            intermediate_size=4096,
            num_hidden_layers=2,
            num_attention_heads=16,
            num_key_value_heads=4,
            head_dim=128,
            vocab_size=256,
        )
        config._attn_implementation = "sdpa"
        self.reference_lm = Qwen3ForCausalLM(config).eval().to(torch.bfloat16)
        self.reference_depth = (
            MiniMaxMusic3RVQDepthDecoder(
                hidden_size=2048,
                num_layers=2,
                num_attention_heads=8,
                intermediate_size=3072,
                num_codebooks=4,
                audio_vocab_size=16,
            )
            .eval()
            .to(torch.bfloat16)
        )
        self.parallel_lm = deepcopy(self.reference_lm)
        self.parallel_depth = deepcopy(self.reference_depth)
        self.empty_cache_after_call = False

    def parallel_models(self) -> None:
        from telefuser.models.minimax_music3.acceleration import DepthDecoderGraph, parallelize_semantic

        mesh = create_device_mesh_from_config(self.model_runtime_config.parallel_config)
        parallelize_semantic(self.parallel_lm, self.parallel_depth, get_group(mesh, "tp"))
        for model in (self.reference_lm, self.reference_depth, self.parallel_lm, self.parallel_depth):
            model.to(self.device)
        self.parallel_depth = DepthDecoderGraph(self.parallel_depth)

    @torch.inference_mode()
    def compare(self, ids: torch.Tensor, x: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        expected, actual = [], []
        ref_cache = tp_cache = None
        for tokens in (ids, ids[:, :1], ids[:, 1:2]):
            ref = self.reference_lm.model(input_ids=tokens, past_key_values=ref_cache, use_cache=True)
            tp = self.parallel_lm.model(input_ids=tokens, past_key_values=tp_cache, use_cache=True)
            ref_cache, tp_cache = ref.past_key_values, tp.past_key_values
            expected.append(self.reference_lm.lm_head(ref.last_hidden_state).cpu())
            actual.append(self.parallel_lm.lm_head(tp.last_hidden_state).cpu())
        for length in (2, 3, 4):
            expected.append(self.reference_depth(x[:, :length]).cpu())
            actual.append(self.parallel_depth(x[:, :length]).cpu())
        return expected, actual


@pytest.mark.gpu
@pytest.mark.multi_gpu
@pytest.mark.distributed
@pytest.mark.parametrize("degree", [2, 4])
def test_music3_semantic_tp_matches_unsharded(degree: int) -> None:
    if torch.cuda.device_count() < degree:
        pytest.skip(f"requires {degree} CUDA devices")
    pytest.importorskip("diffusers.models.transformers.minimax_music3_rvq_depth_decoder")
    torch.manual_seed(53)
    ids = torch.randint(0, 256, (2, 7))
    x = torch.randn(2, 4, 2048, dtype=torch.bfloat16)
    worker = ParallelWorker(_Music3SemanticParityStage(degree))
    try:
        expected, actual = worker.compare(ids, x, sync=True)
    finally:
        worker.close()
    for reference, parallel in zip(expected, actual):
        torch.testing.assert_close(parallel, reference, atol=5e-2, rtol=5e-2)
