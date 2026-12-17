"""Stage ownership for conditioning, causal DiTs, and video VAEs."""

from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist

from telefuser.core.base_stage import BaseStage
from telefuser.core.config import ModelRuntimeConfig, WeightOffloadType
from telefuser.core.module_manager import ModuleManager
from telefuser.ops.vidu_s3.attention import attention_scope
from telefuser.utils.profiler import ProfilingContext4Debug

from .media import _build_avatar_audio


class ViduS3Stage(BaseStage):
    """Models and causal caches stay inside their TeleFuser stage/worker."""

    def __init__(self, name: str, manager: ModuleManager, runtime: ModelRuntimeConfig, roles: tuple[str, ...]) -> None:
        super().__init__(name, runtime)
        if runtime.offload_config.offload_type != WeightOffloadType.NO_CPU_OFFLOAD:
            raise ValueError("Vidu S3 causal stages require resident state; CPU offload is not implemented")
        self.roles = roles
        for role in roles:
            setattr(self, role, manager.fetch_module(f"vidu_s3_{role}"))
        self.model_names = list(roles)
        self.group = None

    def parallel_models(self) -> None:
        self.group = dist.group.WORLD if dist.is_initialized() and dist.get_world_size() > 1 else None

    def model(self, role: str) -> Any:
        return getattr(self, role).materialize(self.device, self.group)

    def close(self) -> None:
        for role in self.roles:
            getattr(self, role).release()

    def reset(self) -> None:
        for role in self.roles:
            backend = getattr(self, role).backend
            if backend is None:
                continue
            if hasattr(backend, "reset"):
                backend.reset()
            if hasattr(backend, "streaming_decode_finish"):
                backend.streaming_decode_finish()
            if hasattr(backend, "streaming_encode_finish"):
                backend.streaming_encode_finish()


class ViduS3TextStage(ViduS3Stage):
    def __init__(self, manager: ModuleManager, runtime: ModelRuntimeConfig) -> None:
        super().__init__("vidu_s3_text", manager, runtime, ("text",))

    @torch.inference_mode()
    def process(self, prompts: list[str]) -> list[tuple[torch.Tensor, torch.Tensor]]:
        hidden, mask = self.model("text").encode(prompts, return_attention_mask=True)
        return [
            (hidden[i : i + 1, : int(mask[i].sum())].cpu(), mask[i : i + 1, : int(mask[i].sum())].cpu())
            for i in range(len(prompts))
        ]


class ViduS3AudioStage(ViduS3Stage):
    def __init__(self, manager: ModuleManager, runtime: ModelRuntimeConfig) -> None:
        super().__init__("vidu_s3_audio", manager, runtime, ("audio", "speech"))

    @torch.inference_mode()
    def process(self, waveform: torch.Tensor, duration: float) -> tuple[torch.Tensor, torch.Tensor]:
        features = _build_avatar_audio(waveform, duration, self.model("audio"), self.model("speech"), self.device)
        return features[:, :64].cpu(), features[:, 64:].cpu()


class ViduS3VAEStage(ViduS3Stage):
    def __init__(self, manager: ModuleManager, runtime: ModelRuntimeConfig) -> None:
        super().__init__("vidu_s3_vae", manager, runtime, ("video_encoder", "video_decoder"))

    @torch.inference_mode()
    def process(self, operation: str, pixels: torch.Tensor) -> Any:
        if operation == "encode_image":
            return self.model("video_encoder").encode_single_image(pixels.to(self.device)).transpose(1, 2).cpu()
        if operation == "encode_video":
            return self.model("video_encoder").encode_only(pixels.to(self.device)).transpose(1, 2).cpu()
        if operation == "decode":
            vae = self.model("video_decoder")
            frames = vae.streaming_decode_chunk(pixels[0].to(self.device))
            reference = vae.encode_single_image(frames[-1:]).transpose(1, 2)
            return frames.cpu(), reference.cpu()
        raise ValueError(f"Unknown Vidu S3 VAE operation: {operation}")


class ViduS3DenoisingStage(ViduS3Stage):
    def __init__(self, manager: ModuleManager, runtime: ModelRuntimeConfig, role: str, task: str) -> None:
        if role not in ("backbone", "refiner"):
            raise ValueError("Denoising stage must own backbone or refiner")
        super().__init__(f"vidu_s3_{role}", manager, runtime, (role,))
        self.role, self.task = role, task

    @ProfilingContext4Debug("vidu_s3_denoise")
    @torch.inference_mode()
    def process(self, fields: dict[str, Any]) -> torch.Tensor:
        from telefuser.models.vidu_s3.transformer.base import (
            ViduS3AvatarBackboneRequest,
            ViduS3AvatarRefinerRequest,
            ViduS3EditingBackboneRequest,
            ViduS3EditingRefinerRequest,
        )

        request_types = {
            ("avatar", "backbone"): ViduS3AvatarBackboneRequest,
            ("avatar", "refiner"): ViduS3AvatarRefinerRequest,
            ("editing", "backbone"): ViduS3EditingBackboneRequest,
            ("editing", "refiner"): ViduS3EditingRefinerRequest,
        }
        with attention_scope(self.model_runtime_config.attention_config):
            return self.model(self.role).infer(request_types[self.task, self.role](**fields)).video_latent.cpu()
