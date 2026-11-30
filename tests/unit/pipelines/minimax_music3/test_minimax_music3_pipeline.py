"""Public input and stage hand-off contracts; real checkpoint tests run separately."""

import pytest
import torch

from telefuser.pipelines.minimax_music3 import MiniMaxMusic3Pipeline


@pytest.mark.parametrize("duration", [0, -1, 361, float("nan"), float("inf")])
def test_invalid_duration_is_rejected_before_loading_models(duration):
    pipe = MiniMaxMusic3Pipeline(device="cpu", torch_dtype=torch.float32)
    with pytest.raises(ValueError, match="audio_duration"):
        pipe(prompt="acoustic guitar", lyrics="hello", audio_duration=duration)


@pytest.mark.parametrize("prompt,lyrics", [("", "hello"), ("guitar", ""), (" ", "hello")])
def test_missing_music_inputs_are_rejected(prompt, lyrics):
    pipe = MiniMaxMusic3Pipeline(device="cpu", torch_dtype=torch.float32)
    with pytest.raises(ValueError, match="prompt and lyrics"):
        pipe(prompt=prompt, lyrics=lyrics)


def test_stage_failure_is_propagated_without_decoding(monkeypatch):
    pytest.importorskip("diffusers.modular_pipelines.modular_pipeline")
    pipe = MiniMaxMusic3Pipeline(device="cpu", torch_dtype=torch.float32)
    visited = []

    class Semantic:
        def process(self, state):
            visited.append("semantic")
            assert state.get("generator").device.type == "cpu"
            assert state.get("generator").initial_seed() == 7
            raise RuntimeError("semantic failed")

    class Decode:
        def process(self, state):
            visited.append("decode")
            return state

    monkeypatch.setattr(pipe, "_get_stages", lambda: [Semantic(), Decode()])
    with pytest.raises(RuntimeError, match="semantic failed"):
        pipe(prompt="acoustic guitar", lyrics="hello")
    assert visited == ["semantic"]


@pytest.mark.parametrize("feature", ["parallel", "quantization", "attention"])
def test_unsupported_acceleration_is_rejected_explicitly(feature):
    from telefuser.core.config import AttentionConfig, ModelRuntimeConfig, ParallelConfig, QuantConfig, QuantType
    from telefuser.pipelines.minimax_music3 import MiniMaxMusic3PipelineConfig

    runtime = ModelRuntimeConfig()
    if feature == "parallel":
        runtime.parallel_config = ParallelConfig(device_ids=[0, 1], sp_ring_degree=2)
    elif feature == "quantization":
        runtime.quant_config = QuantConfig(enabled=True, quant_type=QuantType.INT8)
    else:
        runtime.attention_config = AttentionConfig.sol_attention()
    pipe = MiniMaxMusic3Pipeline(device="cpu", torch_dtype=torch.float32)
    with pytest.raises(NotImplementedError):
        pipe.init(None, MiniMaxMusic3PipelineConfig(semantic_config=runtime), None)
