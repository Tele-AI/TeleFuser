"""Music3 inference adapters; checkpoint architecture stays owned by Diffusers."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from telefuser.core.config import AttentionConfig, AttnImplType
from telefuser.distributed.collectives import all_gather_cat, all_reduce_sum_
from telefuser.distributed.ulysses_comm import ulysses_gather_heads, ulysses_scatter_heads
from telefuser.ops.attention import SparseAttentionState, attention
from telefuser.ops.fp8_attention import merge_fp8_attention_prefix, quantize_fp8_qkv_smoothed


class RowParallelLinear(nn.Module):
    """Reduce row-parallel products before adding the replicated bias once."""

    def __init__(self, linear: nn.Linear, group: dist.ProcessGroup) -> None:
        super().__init__()
        self.group = group
        self.linear = linear
        self.bias = linear.bias
        linear.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self.linear(x)
        all_reduce_sum_([output], group=self.group)
        return output if self.bias is None else output + self.bias


def shard_linear(linear: nn.Linear, group: dist.ProcessGroup, *, row: bool = False, sections: int = 1) -> nn.Module:
    """Shard a Linear, preserving independently packed FFN gate sections."""
    degree, rank = dist.get_world_size(group), dist.get_rank(group)
    dim = 1 if row else 0
    chunks = linear.weight.detach().chunk(sections, dim=dim)
    if any(chunk.shape[dim] % degree for chunk in chunks):
        raise ValueError("Music3 Linear dimensions must divide the TP degree")
    linear.weight = nn.Parameter(
        torch.cat([chunk.chunk(degree, dim=dim)[rank] for chunk in chunks], dim=dim).contiguous()
    )
    if not row and linear.bias is not None:
        linear.bias = nn.Parameter(
            torch.cat([chunk.chunk(degree)[rank] for chunk in linear.bias.chunk(sections)]).contiguous()
        )
    linear.out_features, linear.in_features = linear.weight.shape
    return RowParallelLinear(linear, group) if row else linear


def parallelize_semantic(language_model: nn.Module, decoder: nn.Module, group: dist.ProcessGroup) -> None:
    """TP both global Qwen3 and local RVQ while keeping logits and RNG replicated."""
    degree = dist.get_world_size(group)
    if language_model.config.num_key_value_heads % degree or decoder.config.num_attention_heads % degree:
        raise ValueError("Music3 AR query/KV and local decoder heads must divide the TP degree")
    for block in language_model.model.layers:
        for name in ("q_proj", "k_proj", "v_proj"):
            setattr(block.self_attn, name, shard_linear(getattr(block.self_attn, name), group))
        block.self_attn.o_proj = shard_linear(block.self_attn.o_proj, group, row=True)
        for name in ("gate_proj", "up_proj"):
            setattr(block.mlp, name, shard_linear(getattr(block.mlp, name), group))
        block.mlp.down_proj = shard_linear(block.mlp.down_proj, group, row=True)
    for block in decoder.layers:
        block.attn.heads //= degree
        for name in ("to_q", "to_k", "to_v"):
            setattr(block.attn, name, shard_linear(getattr(block.attn, name), group))
        block.attn.to_out = shard_linear(block.attn.to_out, group, row=True)
        for name in ("gate_proj", "up_proj"):
            setattr(block, name, shard_linear(getattr(block, name), group))
        block.down_proj = shard_linear(block.down_proj, group, row=True)


class _Replay:
    """An owned fixed-shape graph with tensor-only inputs and output."""

    def __init__(self, fn: Callable, inputs: tuple[torch.Tensor, ...]) -> None:
        self.inputs = tuple(x.detach().clone() for x in inputs)
        device = inputs[0].device
        current = torch.cuda.current_stream(device)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            for _ in range(2):
                fn(*self.inputs)
        current.wait_stream(stream)
        current.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = fn(*self.inputs)
        current.wait_stream(stream)

    def run(self, *inputs: torch.Tensor) -> torch.Tensor:
        for target, source in zip(self.inputs, inputs):
            target.copy_(source)
        self.graph.replay()
        return self.output.clone()


class DepthDecoderGraph(nn.Module):
    """Replay the seven bounded RVQ prefix shapes without changing sampling."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.wrapped = model
        self.graphs: dict[tuple, _Replay] = {}

    @property
    def config(self) -> Any:
        return self.wrapped.config

    @property
    def dtype(self) -> torch.dtype:
        return self.wrapped.dtype

    @property
    def device(self) -> torch.device:
        return self.wrapped.device

    @property
    def projection(self) -> nn.Module:
        return self.wrapped.projection

    @property
    def audio_embeddings(self) -> nn.Module:
        return self.wrapped.audio_embeddings

    @property
    def audio_heads(self) -> nn.ModuleList:
        return self.wrapped.audio_heads

    def _apply(self, fn: Any, recurse: bool = True) -> DepthDecoderGraph:
        self.graphs.clear()
        return super()._apply(fn, recurse=recurse)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not x.is_cuda or torch.is_grad_enabled():
            return self.wrapped(x)
        key = (x.shape, x.dtype, x.device)
        if key not in self.graphs:
            if not 2 <= x.shape[1] <= self.config.num_codebooks:
                raise ValueError("RVQ graph only supports the checkpoint's bounded codebook prefixes")
            self.graphs[key] = _Replay(self.wrapped, (x,))
        return self.graphs[key].run(x)


class Music3AttentionProcessor:
    """Ulysses and Sol over valid FM tokens, with a dense timestep query."""

    def __init__(self, owner: Music3FlowAdapter, layer: int) -> None:
        # A weak reference prevents registering the parent recursively as a module.
        from weakref import proxy

        self.owner = proxy(owner)
        self.layer = layer

    def __call__(self, attn: nn.Module, hidden_states: torch.Tensor, rotary_emb: tuple) -> torch.Tensor:
        from diffusers.models.transformers.transformer_minimax_music3 import _apply_partial_rotary_emb

        owner = self.owner
        batch, tokens, _ = hidden_states.shape
        q, k, v = [
            proj(hidden_states).view(batch, tokens, attn.heads, attn.head_dim)
            for proj in (attn.to_q, attn.to_k, attn.to_v)
        ]
        q, k = _apply_partial_rotary_emb(q, rotary_emb), _apply_partial_rotary_emb(k, rotary_emb)
        if owner.sp_group is not None:
            q, k, v = [ulysses_scatter_heads(x, owner.sp_group)() for x in (q, k, v)]
        padded = q.shape[1]
        q, k, v = [x[:, : owner.valid_tokens].contiguous() for x in (q, k, v)]
        state = owner.sparse_state
        if state is not None:
            state.update(numeral_timestep=owner.step, layer_idx=self.layer)
        use_sol = state is not None and not state.should_use_dense()
        if use_sol:
            # SM90 Sol uses D=128. Zero padding must retain the original D=64 scale.
            dense_prefix = (
                F.scaled_dot_product_attention(q[:, :1].transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
                .transpose(1, 2)
                .contiguous()
            )
            head_dim = q.shape[-1]
            q, k, v = [F.pad(x, (0, 128 - head_dim)) for x in (q, k, v)]
            sparse = owner.attention_config.sparse_config
            fp8 = (
                sparse.sol_fp8
                and self.layer >= sparse.sol_fp8_layer_start
                and (sparse.sol_fp8_layer_end is None or self.layer < sparse.sol_fp8_layer_end)
            )
            scales: dict[str, torch.Tensor] = {}
            correction = None
            if fp8:
                q, k, v, qs, ks, vs, correction = quantize_fp8_qkv_smoothed(
                    q, k, v, smoothing=sparse.sol_fp8_smoothing, correct_v_bias=sparse.sol_fp8_v_bias_correction
                )
                scales = dict(q_scale=qs, k_scale=ks, v_scale=vs)
            output = attention(
                q,
                k,
                v,
                attention_config=owner.attention_config,
                sparse_state=state,
                scale=head_dim**-0.5,
                sink_start=0,
                sink_tokens=1,
                **scales,
            )
            if correction is not None:
                output = merge_fp8_attention_prefix(
                    F.pad(dense_prefix, (0, 128 - head_dim)), output.contiguous(), correction
                )
            else:
                output = torch.cat((F.pad(dense_prefix, (0, 128 - head_dim)), output[:, 1:]), dim=1)
            output = output[..., :head_dim].contiguous()
        else:
            output = (
                F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
                .transpose(1, 2)
                .contiguous()
            )
        if owner.sp_group is not None:
            output = F.pad(output, (0, 0, 0, 0, 0, padded - owner.valid_tokens))
            output = ulysses_gather_heads(output, owner.sp_group, num_heads=attn.heads)()
        return attn.to_out[1](attn.to_out[0](output.flatten(2)))


class Music3FlowAdapter(nn.Module):
    """Reuse all upstream FM weights with TP linears and sequence partitioning."""

    def __init__(self, model: nn.Module, attention_config: AttentionConfig, *, cuda_graph: bool = False) -> None:
        super().__init__()
        self.wrapped = model
        self.attention_config = attention_config
        self.sparse_state = (
            SparseAttentionState(attention_config.sparse_config, None)
            if attention_config.attn_impl == AttnImplType.SOL_ATTN
            else None
        )
        self.sp_group: dist.ProcessGroup | None = None
        self.valid_tokens = 0
        self.step = 0
        self.calls = 0
        self.num_steps = 30
        self.processors_ready = False
        self.cuda_graph = cuda_graph
        self.graphs: OrderedDict[tuple, _Replay] = OrderedDict()

    @property
    def config(self) -> Any:
        return self.wrapped.config

    @property
    def dtype(self) -> torch.dtype:
        return self.wrapped.dtype

    @property
    def device(self) -> torch.device:
        return self.wrapped.device

    def parallelize(self, tp_group: dist.ProcessGroup | None, sp_group: dist.ProcessGroup | None) -> None:
        self.sp_group = sp_group
        if tp_group is None:
            if sp_group is not None and self.config.num_attention_heads % dist.get_world_size(sp_group):
                raise ValueError("Music3 FM heads must divide the SP degree")
            return
        degree = dist.get_world_size(tp_group)
        sp_degree = dist.get_world_size(sp_group) if sp_group is not None else 1
        if self.config.num_attention_heads % (degree * sp_degree):
            raise ValueError("Music3 FM heads must divide the product of SP and TP degrees")
        for block in self.wrapped.transformer_blocks:
            block.attn.heads //= degree
            for name in ("to_q", "to_k", "to_v"):
                setattr(block.attn, name, shard_linear(getattr(block.attn, name), tp_group))
            block.attn.to_out[0] = shard_linear(block.attn.to_out[0], tp_group, row=True)
            block.ff_in = shard_linear(block.ff_in, tp_group, sections=2)
            block.ff_out = shard_linear(block.ff_out, tp_group, row=True)

    def _apply(self, fn: Any, recurse: bool = True) -> Music3FlowAdapter:
        self.graphs.clear()
        return super()._apply(fn, recurse=recurse)

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        return_dict: bool = True,
    ) -> Any:
        from diffusers.models.modeling_outputs import Transformer2DModelOutput

        self.step = (self.calls // 2) % self.num_steps
        self.calls += 1
        inputs = hidden_states, timestep, encoder_hidden_states
        if self.cuda_graph and hidden_states.is_cuda and not torch.is_grad_enabled():
            dense_step = self.sparse_state is None or self.step < self.sparse_state.config.dense_timesteps
            key = (hidden_states.shape, hidden_states.dtype, hidden_states.device, dense_step)
            if key not in self.graphs:
                # Bound retained capture buffers across requests with different final chunk lengths.
                if len(self.graphs) == 4:
                    self.graphs.popitem(last=False)
                self.graphs[key] = _Replay(self._forward, inputs)
            self.graphs.move_to_end(key)
            x = self.graphs[key].run(*inputs)
        else:
            x = self._forward(*inputs)
        return Transformer2DModelOutput(sample=x) if return_dict else (x,)

    def _forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        model = self.wrapped
        if not self.processors_ready:
            for index, block in enumerate(model.transformer_blocks):
                block.attn.set_processor(Music3AttentionProcessor(self, index))
            self.processors_ready = True
        x = torch.cat((hidden_states, torch.zeros_like(hidden_states), encoder_hidden_states.transpose(1, 2)), dim=1)
        x = model.preprocess_conv(x) + x
        temb = model.time_embed(model.time_proj(timestep))
        x = torch.cat((temb.unsqueeze(1), model.proj_in(x.transpose(1, 2))), dim=1)
        self.valid_tokens = x.shape[1]
        rope = model.rotary_emb(x.shape[1], x.device)
        if self.sp_group is not None:
            degree, rank = dist.get_world_size(self.sp_group), dist.get_rank(self.sp_group)
            padding = -x.shape[1] % degree
            x = F.pad(x, (0, 0, 0, padding)).chunk(degree, dim=1)[rank].contiguous()
            rope = tuple(F.pad(r, (0, 0, 0, padding)).chunk(degree)[rank].contiguous() for r in rope)
        for block in model.transformer_blocks:
            x = block(x, rope)
        if self.sp_group is not None:
            x = all_gather_cat(x, dim=1, group=self.sp_group)[:, : self.valid_tokens]
        x = model.proj_out(x[:, 1:]).transpose(1, 2)
        x = model.postprocess_conv(x) + x
        return x
