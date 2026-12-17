"""Native Vidu S3 pipeline composed from TeleFuser-managed causal stages."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from telefuser.core.base_pipeline import BasePipeline
from telefuser.core.config import ModelRuntimeConfig
from telefuser.core.module_manager import ModuleManager
from telefuser.models.vidu_s3.loader import ViduS3Component
from telefuser.worker import ParallelWorker

from .media import frames_for_duration, load_audio, load_editing_reference, load_image, resolve_resolution
from .stages import ViduS3AudioStage, ViduS3DenoisingStage, ViduS3TextStage, ViduS3VAEStage
from .timeline import parse_prompt_timeline


@dataclass
class ViduS3PipelineConfig:
    task: str = "avatar"
    variant: str = "mini"
    gemm_backend: str | None = None
    text_config: ModelRuntimeConfig = field(default_factory=ModelRuntimeConfig)
    audio_config: ModelRuntimeConfig = field(default_factory=ModelRuntimeConfig)
    vae_config: ModelRuntimeConfig = field(default_factory=ModelRuntimeConfig)
    backbone_config: ModelRuntimeConfig = field(default_factory=ModelRuntimeConfig)
    refiner_config: ModelRuntimeConfig = field(default_factory=ModelRuntimeConfig)

    def __post_init__(self) -> None:
        if self.task not in ("avatar", "editing") or self.variant not in ("mini", "pro"):
            raise ValueError("Vidu S3 requires task avatar/editing and variant mini/pro")
        if self.gemm_backend is None:
            self.gemm_backend = "int8" if self.variant == "mini" else "w4a8"
        allowed = ("int8", "bf16") if self.variant == "mini" else ("w4a8", "bf16")
        if self.gemm_backend not in allowed:
            raise ValueError(f"{self.variant} supports GEMM backends {allowed}")
        for runtime in (
            self.text_config,
            self.audio_config,
            self.vae_config,
            self.backbone_config,
            self.refiner_config,
        ):
            if runtime.quant_config.enabled:
                raise ValueError("Vidu S3 consumes exported packed weights; online quantization is not implemented")
            if runtime.feature_cache_config.enabled:
                raise ValueError("AdaTaylor feature caching is not implemented for Vidu S3 causal state")
        parallel = self.backbone_config.parallel_config
        if self.variant == "pro" and parallel.world_size not in (1, 4):
            raise ValueError("Vidu S3 Pro supports one device or TP4")


@dataclass
class ViduS3Chunk:
    video: torch.Tensor
    audio: torch.Tensor | None
    index: int
    start_frame: int
    runtime_metrics: dict[str, float]
    fps: int = 24
    audio_sample_rate: int = 48000


@dataclass
class ViduS3Generation:
    video: torch.Tensor
    audio: torch.Tensor | None
    runtime_metrics: list[dict[str, float]]
    fps: int = 24
    audio_sample_rate: int = 48000


class ViduS3Pipeline(BasePipeline):
    """Generate and yield decoded chunks without invoking the upstream engine."""

    clear_memory_after_call = False

    def __init__(self, device: str = "cuda", torch_dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__(device=device, torch_dtype=torch_dtype)
        self.config: ViduS3PipelineConfig | None = None
        self._stages: list[Any] = []
        self._request_lock = threading.Lock()

    @classmethod
    def from_pretrained(
        cls, model_root: str | Path, config: ViduS3PipelineConfig | None = None, device: str = "cuda"
    ) -> ViduS3Pipeline:
        config = config or ViduS3PipelineConfig()
        root = Path(model_root)
        if not root.is_dir():
            raise FileNotFoundError(root)
        manager = ModuleManager(device="cpu", torch_dtype=torch.bfloat16)
        roles = ["text", "video_encoder", "video_decoder", "backbone", "refiner"]
        if config.task == "avatar":
            roles.extend(("audio", "speech"))
        for role in roles:
            manager.add_module(
                ViduS3Component(root, role, config.task, config.variant, config.gemm_backend),
                name=f"vidu_s3_{role}",
                path=str(root),
            )
        pipe = cls(device=device)
        pipe.init(manager, config)
        return pipe

    def init(self, module_manager: ModuleManager, config: ViduS3PipelineConfig) -> None:
        self.config = config
        candidates = [
            ("text_stage", ViduS3TextStage(module_manager, config.text_config)),
            ("vae_stage", ViduS3VAEStage(module_manager, config.vae_config)),
            ("backbone_stage", ViduS3DenoisingStage(module_manager, config.backbone_config, "backbone", config.task)),
            ("refiner_stage", ViduS3DenoisingStage(module_manager, config.refiner_config, "refiner", config.task)),
        ]
        if config.task == "avatar":
            candidates.append(("audio_stage", ViduS3AudioStage(module_manager, config.audio_config)))
        try:
            for name, stage in candidates:
                if not dist.is_initialized() and stage.model_runtime_config.parallel_config.world_size > 1:
                    stage = ParallelWorker(stage)
                else:
                    stage.parallel_models()
                setattr(self, name, stage)
                self._stages.append(stage)
        except BaseException:
            self.stop()
            raise
        self._model_info = module_manager.get_model_info()

    def _get_stages(self) -> list[Any]:
        return self._stages

    def stop(self) -> None:
        for stage in reversed(self._stages):
            stage.close()
        self._stages.clear()

    @staticmethod
    def _call(stage: Any, *args: Any, method: str = "process", **kwargs: Any) -> Any:
        result = getattr(stage, method)(*args, **kwargs)
        return result() if callable(result) else result

    @torch.inference_mode()
    def __call__(self, prompt: str, **kwargs: Any) -> ViduS3Generation:
        chunks = list(self.stream(prompt, **kwargs))
        if not chunks:
            raise RuntimeError("Vidu S3 generated no chunks")
        audio = [chunk.audio for chunk in chunks if chunk.audio is not None]
        return ViduS3Generation(
            torch.cat([chunk.video for chunk in chunks]),
            torch.cat(audio, dim=-1) if audio else None,
            [chunk.runtime_metrics for chunk in chunks],
        )

    def stream(
        self,
        prompt: str,
        *,
        image: str | Path | None = None,
        audio: str | Path | None = None,
        video: str | Path | None = None,
        reference_images: tuple[str | Path, ...] = (),
        duration: float | None = None,
        resolution: str = "512",
        seed: int = 42,
    ) -> Iterator[ViduS3Chunk]:
        if self.config is None or not self._stages:
            raise RuntimeError("Initialize ViduS3Pipeline before generation")
        if not self._request_lock.acquire(blocking=False):
            raise RuntimeError("Vidu S3 pipeline already has an active causal session")
        try:
            with torch.inference_mode():
                yield from self._stream(prompt, image, audio, video, reference_images, duration, resolution, seed)
        finally:
            try:
                for stage in self._stages:
                    self._call(stage, method="reset")
            finally:
                self._request_lock.release()

    def _stream(
        self,
        prompt: str,
        image: Any,
        audio: Any,
        video: Any,
        reference_images: tuple,
        duration: float,
        resolution: str,
        seed: int,
    ) -> Iterator[ViduS3Chunk]:
        avatar = self.config.task == "avatar"
        request_started = time.perf_counter()
        if not prompt or not prompt.strip():
            raise ValueError("A nonempty prompt or prompt timeline is required")
        prepared_at = time.perf_counter()
        waveform = audio_ref = speech = None
        references = ()
        if avatar:
            if image is None or audio is None or video is not None or reference_images:
                raise ValueError("Avatar requires image and audio; video/reference_images are Editing inputs")
            expected = frames_for_duration(duration)
            if duration < 0.5:
                raise ValueError("Avatar requires at least 0.5 seconds")
            height, width = resolve_resolution(resolution, image)
            waveform = load_audio(audio)
            if waveform.shape[-1] < round(48000 * duration):
                raise ValueError("Avatar audio must cover duration without padding")
            waveform = waveform[..., : round(48000 * duration)]
            source = self._call(self.vae_stage, "encode_image", load_image(image, height, width))
            feedback = self._call(self.vae_stage, "encode_image", load_image(image, height * 2, width * 2))
            audio_ref, speech = self._call(self.audio_stage, waveform, duration)
            count = 1 + round(duration * 2)
        else:
            from .media import load_editing_video

            if video is None or image is not None or audio is not None or len(reference_images) > 2:
                raise ValueError("Editing requires video and at most two reference images")
            frame_limit = max(1, round(duration * 24)) if duration is not None else None
            pixels = load_editing_video(Path(video), resolution, frame_limit)
            expected, height, width = pixels.shape[-3:]
            target = max(9, expected)
            target += (1 - target) % 4
            if target != expected:
                pixels = torch.cat((pixels, pixels[:, :, -1:].expand(-1, -1, target - expected, -1, -1)), dim=2)
            source = self._call(self.vae_stage, "encode_video", pixels)
            references = tuple(
                self._call(self.vae_stage, "encode_image", load_editing_reference(Path(p), resolution))
                for p in reference_images
            )
            feedback = None
            count = source.shape[2]
            duration = expected / 24
        timeline = parse_prompt_timeline(prompt, duration)
        if not avatar and len(timeline) != 1:
            raise ValueError("Editing supports one static prompt")
        encoded = self._call(self.text_stage, [segment.prompt for segment in timeline])
        prepared_seconds = time.perf_counter() - prepared_at
        previous_caption = -1
        emitted = latent_start = 0
        head = None
        prefill_seconds = 0.0
        for index in range(count):
            started = time.perf_counter()
            at = max(0, index - 1) * 0.5 if avatar else 0.0
            caption = next((i for i, s in enumerate(timeline) if s.start <= at < s.end), None)
            if caption is None:
                raise ValueError(f"Prompt timeline does not cover {at} seconds")
            hidden, mask = encoded[caption] if caption != previous_caption else (None, None)
            previous_caption = caption
            fields = dict(prompt=hidden, prompt_mask=mask, seed=seed, mode="prefill" if index == 0 else "decode")
            if avatar:
                fields.update(
                    audio_ref=audio_ref,
                    speech_cond=speech,
                    resolution=(height, width),
                    duration=duration,
                    cond_video_latent=source,
                    cache_references=True,
                )
            else:
                # On decode the checkpoint owns its causal source cursor.
                fields.update(
                    source_latent=source,
                    reference_latents=references or (source[:, :, :1],),
                    video_latent_size=(height // 16, width // 16),
                )
            low = self._call(self.backbone_stage, fields)
            backbone_seconds = time.perf_counter() - started
            if avatar and index == 0:
                head = low
                prefill_seconds = backbone_seconds
                continue
            window = torch.cat((head, low), dim=2) if head is not None else low
            head = None
            fields = dict(video_latent=window, reference_latent=feedback, latent_start=latent_start, seed=seed)
            if avatar:
                left = 8 + (index - 1) * 25
                fields["audio_ref"] = audio_ref[..., left : left + 25]
            refine_at = time.perf_counter()
            refined = self._call(self.refiner_stage, fields)
            refine_seconds = time.perf_counter() - refine_at
            decode_at = time.perf_counter()
            frames, feedback = self._call(self.vae_stage, "decode", refined)
            decode_seconds = time.perf_counter() - decode_at
            wanted = 1 + 4 * (refined.shape[2] - 1) if latent_start == 0 else 4 * refined.shape[2]
            if len(frames) != wanted:
                raise RuntimeError(f"Causal VAE returned {len(frames)} frames, expected {wanted}")
            frames = frames[: max(0, expected - emitted)]
            latent_start += window.shape[2]
            if not len(frames):
                break
            wave = None
            if waveform is not None:
                aligned = torch.nn.functional.pad(waveform, (2000, 0))
                wave = aligned[..., emitted * 2000 : (emitted + len(frames)) * 2000]
            metrics = {
                "conditioning_seconds": prepared_seconds if emitted == 0 else 0.0,
                "backbone_prefill_seconds": prefill_seconds if emitted == 0 else 0.0,
                "backbone_seconds": backbone_seconds,
                "refiner_seconds": refine_seconds,
                "decode_seconds": decode_seconds,
                "chunk_seconds": time.perf_counter() - started,
                "first_chunk_seconds": time.perf_counter() - request_started if emitted == 0 else 0.0,
            }
            yield ViduS3Chunk(frames, wave, index - 1 if avatar else index, emitted, metrics)
            emitted += len(frames)
