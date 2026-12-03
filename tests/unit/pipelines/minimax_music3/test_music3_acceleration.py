"""Numerical equivalence of the Music3 adapters to upstream model blocks."""

import pytest
import torch

from telefuser.core.config import AttentionConfig
from telefuser.models.minimax_music3.acceleration import DepthDecoderGraph, Music3FlowAdapter


def test_flow_adapter_preserves_upstream_computation():
    upstream = pytest.importorskip("diffusers.models.transformers.transformer_minimax_music3")
    torch.manual_seed(17)
    model = upstream.MiniMaxMusic3Transformer1DModel(
        in_channels=4,
        condition_dim=8,
        num_layers=2,
        num_attention_heads=2,
        attention_head_dim=16,
        ff_inner_dim=32,
        rotary_dim=8,
        fourier_embedding_dim=8,
    ).eval()
    x, condition, timestep = torch.randn(1, 4, 19), torch.randn(1, 19, 8), torch.tensor([0.25])
    with torch.no_grad():
        expected = model(x, timestep, condition, return_dict=False)[0]
        adapter = Music3FlowAdapter(model, AttentionConfig())
        actual = adapter(x, timestep, condition, return_dict=False)[0]
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)


def test_depth_graph_cpu_path_preserves_upstream():
    upstream = pytest.importorskip("diffusers.models.transformers.minimax_music3_rvq_depth_decoder")
    torch.manual_seed(23)
    model = upstream.MiniMaxMusic3RVQDepthDecoder(
        hidden_size=32,
        num_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        audio_vocab_size=16,
        num_codebooks=4,
    ).eval()
    adapter = DepthDecoderGraph(model)
    for length in (2, 3, 4):
        x = torch.randn(2, length, 32)
        with torch.no_grad():
            torch.testing.assert_close(adapter(x), model(x), atol=0, rtol=0)
    assert adapter.projection is model.projection
    assert adapter.audio_heads is model.audio_heads
