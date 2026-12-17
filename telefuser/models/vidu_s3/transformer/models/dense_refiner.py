# Adapted from shengshu-ai/Vidu-S3 @ c03189aacaf4aed85d3cb26ef35ddae150c3086f.
# See telefuser/models/vidu_s3/LICENSE and NOTICE for upstream terms.
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import NamedTuple

import torch
import torch.distributed as dist
from torch import Tensor, nn

from telefuser.core.base_model import BaseModel
from telefuser.distributed.vidu_s3 import gather_sequence, sequence_counts, split_sequence
from telefuser.ops.vidu_s3.rope import RotaryPhases, temporal_rotary, video_rotary

from ..base import ViduS3AvatarRefinerRequest, ViduS3EditingRefinerRequest, ViduS3RefinerOutput
from ..modules.layers import TimestepEmbedding
from ..modules.refiner import FinalLayer, LatentUpscaler, RMSNorm, RefinerBlock
from .weights import load_weights, resolve_checkpoint

TensorKey = tuple[torch.Size, torch.dtype, torch.device]
ForwardKey = tuple[TensorKey, TensorKey | None]
Positions = tuple[Tensor | int, RotaryPhases, RotaryPhases | None]


class RefinerGraph(NamedTuple):
    key: ForwardKey
    graph: torch.cuda.CUDAGraph
    state: Tensor
    audio_ref: Tensor | None
    positions: Positions  # Keep the capture's read-only inputs alive.
    velocity: Tensor


class ViduS3DenseRefiner(BaseModel):
    """A learned 2x upscaler followed by one t=0.5 refinement step."""

    KIND = "refiner"
    ALLOWED_GEMM_BACKENDS = frozenset({"int8", "bf16"})
    DEFAULT_GEMM_BACKEND = "int8"
    num_chunks = 0

    def __init__(
        self,
        *,
        path: str | Path | None = None,
        subfolder: str | None = None,
        device: str | int | torch.device | None = None,
        dtype: str | torch.dtype = "bf16",
        gemm_backend: str | None = None,
        task: str = "avatar",
        cp_group: dist.ProcessGroup | None = None,
    ) -> None:
        super().__init__()
        if task not in ("avatar", "editing"):
            raise ValueError(f"Unknown task: {task!r}")
        gemm_backend = self.DEFAULT_GEMM_BACKEND if gemm_backend is None else gemm_backend
        if gemm_backend not in self.ALLOWED_GEMM_BACKENDS:
            raise ValueError(f"Refiner gemm_backend must be 'int8' or 'bf16', got {gemm_backend!r}")
        if dtype != torch.bfloat16 and not (isinstance(dtype, str) and dtype.lower() == "bf16"):
            raise ValueError("Refiner requires BF16 activations")
        if device is None:
            device = "cuda"
        self.device = torch.device("cuda", device) if isinstance(device, int) else torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("Refiner requires a CUDA device")
        self.task, self.gemm_backend, self.dtype = task, gemm_backend, torch.bfloat16
        self.cp_group = cp_group

        if path is None:
            raise ValueError("Refiner requires a checkpoint path")
        config, self.path = resolve_checkpoint(path, subfolder)
        hidden, heads = config["hidden_size"], config["num_attention_heads"]
        depth, ffn = config["num_layers"], config["ffn_hidden_size"]
        avatar = task == "avatar"
        channels = config["video_channels"]
        dac_channels = config["dac_channels"] if avatar else 0
        if heads <= 0 or hidden <= 0 or hidden % (16 * heads) or depth <= 0:
            raise ValueError("The network needs positive depth and a head dimension divisible by 16")
        self.num_heads = heads
        cp_size = dist.get_world_size(cp_group) if cp_group is not None else 1
        if heads % cp_size:
            raise ValueError("Attention heads must be divisible by the CP group size")
        if cp_size == 1:
            self.cp_group = cp_group = None
        elif dist.get_backend(cp_group) != dist.Backend.NCCL:
            raise ValueError("Refiner requires an NCCL CP group")
        quantized_cp_rank = dist.get_rank(cp_group) if gemm_backend == "int8" and cp_group is not None else None
        self.rope_interpolate_factor = config["rope_interpolate_factor"] if avatar else 1.0
        if not math.isfinite(self.rope_interpolate_factor) or self.rope_interpolate_factor <= 0:
            raise ValueError("rope_interpolate_factor must be positive and finite")
        with torch.device("meta"):
            self.patch_embed = nn.Sequential(nn.Linear(channels, hidden, dtype=torch.bfloat16), RMSNorm(hidden))
            self.a_embed = (
                nn.Sequential(nn.Linear(dac_channels, hidden, dtype=torch.bfloat16), RMSNorm(hidden))
                if avatar
                else None
            )
            self.timestep_embed = TimestepEmbedding(hidden, dtype=torch.bfloat16)
            self.vidu_blocks = nn.ModuleList(
                RefinerBlock(
                    hidden,
                    heads,
                    ffn,
                    avatar=avatar,
                    quantized=gemm_backend == "int8",
                    cp_group=cp_group,
                    quantized_cp_rank=quantized_cp_rank,
                )
                for _ in range(depth)
            )
            self.final_layer = FinalLayer(hidden, channels)
            self.upscaler = LatentUpscaler(channels, config["upscaler_channels"], config["upscaler_blocks"]).float()
        load_weights(self, self.path)
        with torch.no_grad(), torch.autocast("cpu", enabled=False):
            embeddings = tuple(
                self.timestep_embed(torch.tensor([time], dtype=self.dtype, device="cpu")) for time in (0.0, 0.5)
            )
            for block in self.vidu_blocks:
                block.precompute_adaln(embeddings)
            self.final_layer.precompute_adaln(embeddings)
        self.timestep_embed = None
        self.to(device=self.device).eval().requires_grad_(False)
        self.forward_graphs: dict[bool, RefinerGraph] = {}
        self.graph_geometry: torch.Size | None = None
        self.graph_capture_stream: torch.cuda.Stream | None = None
        self.graph_replay_stream: torch.cuda.Stream | None = None
        self.reset()

    @classmethod
    def from_config(cls, config: dict, task: str = "avatar") -> ViduS3DenseRefiner:
        options = dict(config)
        for key in ("role", "variant"):
            options.pop(key, None)
        return cls(task=task, **options)

    @torch.inference_mode()
    def infer(self, request: ViduS3AvatarRefinerRequest | ViduS3EditingRefinerRequest) -> ViduS3RefinerOutput:
        avatar = self.task == "avatar"
        video = request.video_latent
        channels = self.patch_embed[0].in_features
        if video.ndim != 5 or video.shape[:2] != (1, channels):
            raise ValueError(f"video_latent must have shape [1,{channels},T,h,w]")
        frames, height, width = video.shape[2:]
        previous = self.previous_lr
        first = previous is None
        start, seed = request.latent_start, request.seed
        if start != self.next_start:
            raise ValueError(f"Expected latent_start={self.next_start}, got {start!r}")
        if avatar:
            body = frames - int(first)
            if not 1 <= body <= 3:
                raise ValueError(
                    "Avatar needs an LR head plus 1–3 body frames on its first call; later calls take 1–3 body frames"
                )
        elif frames != 1:
            raise ValueError("Editing requires one LR frame per call")
        reference = request.reference_latent
        prefix = int(avatar or not first)
        if prefix:
            shape = (1, channels, 1, 2 * height, 2 * width)
            if reference is None or reference.shape != shape:
                raise ValueError(f"{self.task} refiner requires an HR reference_latent shaped {shape}")
        elif reference is not None:
            raise ValueError("The first Editing chunk must have reference_latent=None")
        dac = audio = None
        if avatar:
            dac = request.audio_ref
            count, dac_channels = round(25 * body / 3), self.a_embed[0].in_features
            if dac is None or dac.shape != (1, dac_channels, count):
                raise ValueError(f"Avatar requires DAC audio_ref shaped [1,{dac_channels},{count}]")
            dac = dac.to(self.device, self.dtype)
            audio = dac if self.dac_tail is None else torch.cat((self.dac_tail, dac), dim=-1)

        video = video.to(self.device, torch.float32)
        window = video if first else torch.cat((previous, video), dim=2)
        first_new = start + int(avatar and first)
        with torch.autocast(self.device.type, enabled=False):
            state = self.upscaler(window)
            if reference is not None:
                state[:, :, :1] = reference.to(self.device, torch.float32)
            new = state[:, :, prefix:]
            for offset in range(new.shape[2]):
                # Keep the existing per-frame seed convention independent of chunk boundaries.
                key = f"astra-windowed-refiner-v1:{seed}:{first_new + offset}".encode("ascii")
                noise_seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "little") % 2**63
                generator = torch.Generator(device=self.device).manual_seed(noise_seed)
                frame = new[0, :, offset]
                noise = torch.randn(frame.shape, generator=generator, device=self.device, dtype=torch.float32)
                frame.copy_(0.5 * frame + 0.5 * noise)
            velocity = self.forward_cuda_graph(state, audio, first=first)
            new.sub_(0.5 * velocity[:, :, prefix:])
        self.previous_lr = video[:, :, -1:].clone()
        self.dac_tail = None if dac is None else dac[..., -2:].clone()
        self.next_start = start + frames
        return ViduS3RefinerOutput(state if avatar and first else new)

    def prepare_positions(self, state: Tensor, audio_ref: Tensor | None) -> Positions:
        _, _, frames, height, width = state.shape
        avatar = self.task == "avatar"
        head_dim = self.patch_embed[0].out_features // self.num_heads
        video_rope = video_rotary(((frames, height, width),), 0, head_dim, state.device, mode="exp")
        if not avatar:
            counts = sequence_counts(frames * height * width, self.cp_group)
            rank = dist.get_rank(self.cp_group) if self.cp_group is not None else 0
            start = sum(counts[:rank])
            boundary = (frames - 1) * height * width
            if start >= boundary or start + counts[rank] <= boundary:
                return int(start >= boundary), video_rope, None
        selector = torch.arange(frames, device=state.device) >= (1 if avatar else frames - 1)
        selector = selector.repeat_interleave(height * width).long()
        selector = split_sequence(selector, self.cp_group)
        audio_rope = None
        if avatar:
            audio_rope = temporal_rotary(
                0,
                audio_ref.shape[-1],
                head_dim // 4,
                state.device,
                mode="exp",
                interpolation=self.rope_interpolate_factor,
            )
        return selector, video_rope, audio_rope

    def forward_with_positions(self, state: Tensor, audio_ref: Tensor | None, positions: Positions) -> Tensor:
        batch, _, frames, height, width = state.shape
        selector, video_rope, audio_rope = positions
        video = state.permute(2, 3, 4, 0, 1).flatten(0, 2).to(self.dtype)
        video = self.patch_embed(split_sequence(video, self.cp_group).transpose(0, 1))
        audio = None
        if self.task == "avatar":
            audio = audio_ref.permute(2, 0, 1).to(self.dtype)
            audio = self.a_embed(split_sequence(audio, self.cp_group).transpose(0, 1))
        for block in self.vidu_blocks:
            video, audio = block(video, audio, selector, video_rope, audio_rope)
        velocity = self.final_layer(video, selector).transpose(0, 1)
        velocity = gather_sequence(velocity, sequence_counts(frames * height * width, self.cp_group), self.cp_group)
        return velocity.reshape(frames, height, width, batch, -1).permute(3, 4, 0, 1, 2).float()

    def forward_cuda_graph(self, state: Tensor, audio_ref: Tensor | None, *, first: bool) -> Tensor:
        # CP peers must have the same request sequence. Their
        # replicated geometries choose capture/replay in the same order.
        geometry = state.shape[-2:]
        if geometry != self.graph_geometry:
            self.clear_cuda_graphs()
            self.graph_geometry = geometry
        key = (
            (state.shape, state.dtype, state.device),
            (None if audio_ref is None else (audio_ref.shape, audio_ref.dtype, audio_ref.device)),
        )
        entry = self.forward_graphs.get(first)
        if entry is not None and entry.key != key:
            # Retire the old variant only after its replay and consumer finish.
            torch.cuda.synchronize(state.device)
            del self.forward_graphs[first]
            entry = None

        caller = torch.cuda.current_stream(state.device)
        last = self.graph_replay_stream
        if last is not None and caller != last:
            # infer is serial; the previous Euler update was enqueued on last.
            caller.wait_stream(last)
        if entry is None:
            staged_state = torch.empty_like(state)
            staged_audio = None if audio_ref is None else torch.empty_like(audio_ref)
        else:
            staged_state, staged_audio = entry.state, entry.audio_ref
        staged_state.copy_(state)
        if audio_ref is not None:
            assert staged_audio is not None
            staged_audio.copy_(audio_ref)

        if entry is None:
            entry = self.capture_forward(staged_state, staged_audio, key, caller)
            self.forward_graphs[first] = entry
        # Capture only records the work. Replay even on this variant's first call.
        entry.graph.replay()
        self.graph_replay_stream = caller
        # The caller consumes this before any other replay; it never escapes infer.
        return entry.velocity

    def capture_forward(
        self,
        state: Tensor,
        audio_ref: Tensor | None,
        key: ForwardKey,
        caller: torch.cuda.Stream,
    ) -> RefinerGraph:
        positions = self.prepare_positions(state, audio_ref)
        if self.graph_capture_stream is None:
            self.graph_capture_stream = torch.cuda.Stream(device=state.device)
        stream = self.graph_capture_stream
        stream.wait_stream(caller)
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.forward_with_positions(state, audio_ref, positions)
        caller.wait_stream(stream)

        # Variants share scratch memory: their inputs are independent, and each
        # replay and its velocity consumer finish before the next replay runs.
        other = next(iter(self.forward_graphs.values()), None)
        pool = None if other is None else other.graph.pool()
        with torch.cuda.device(state.device):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool, stream=stream):
                velocity = self.forward_with_positions(state, audio_ref, positions)
        return RefinerGraph(key, graph, state, audio_ref, positions, velocity)

    def clear_cuda_graphs(self) -> None:
        if self.graph_replay_stream is not None:
            torch.cuda.synchronize(self.graph_replay_stream.device)
        self.forward_graphs.clear()
        self.graph_geometry = None
        self.graph_replay_stream = None

    def reset(self) -> None:
        self.previous_lr = self.dac_tail = None
        self.next_start = 0

    def release(self) -> None:
        self.clear_cuda_graphs()
        self.graph_capture_stream = None
        self.patch_embed = self.a_embed = self.timestep_embed = None
        self.vidu_blocks = self.final_layer = self.upscaler = None
        self.path = None
        self.reset()
