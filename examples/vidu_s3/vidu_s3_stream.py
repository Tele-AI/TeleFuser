"""Vidu S3 server-push entrypoint using the native TeleFuser pipeline."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from typing import Any

import numpy as np

from telefuser.pipelines.vidu_s3 import ViduS3Pipeline


class ViduS3ServerPushService:
    """Retain one causal pipeline and yield frames as they are generated."""

    def __init__(self, gpu_num: int = 1, gpu_ids: list[str] | None = None) -> None:
        self.gpu_num, self.gpu_ids = gpu_num, gpu_ids
        self.pipeline: ViduS3Pipeline | None = None
        self._started = False

    def start(self) -> None:
        # The model root and task arrive in the existing stream request config.
        self._started = True

    def stop(self) -> None:
        if self.pipeline is not None:
            self.pipeline.stop()
            self.pipeline = None
        self._started = False

    async def serve(self, request: dict[str, Any]) -> AsyncGenerator[dict, None]:
        from examples.vidu_s3.common import pipeline_config

        if not self._started:
            raise RuntimeError("Start Vidu S3 service before serving")
        if self.pipeline is not None:
            raise RuntimeError("Vidu S3 worker accepts one active session")
        config = pipeline_config(
            request.get("task", "avatar"),
            request.get("variant", "mini"),
            self.gpu_num,
            self.gpu_ids,
            request.get("attn_impl", "TORCH_SDPA"),
            request.get("gemm_backend"),
        )
        pipe = ViduS3Pipeline.from_pretrained(request["model_root"], config)
        self.pipeline = pipe
        stream = pipe.stream(
            request["prompt"],
            image=request.get("image"),
            audio=request.get("audio"),
            video=request.get("video"),
            reference_images=tuple(request.get("reference_images", ())),
            duration=(
                float(request["duration_s"])
                if request.get("duration_s") is not None
                else (1.0 if request.get("task", "avatar") == "avatar" else None)
            ),
            resolution=request.get("resolution", "512"),
            seed=int(request.get("seed", 42)),
        )
        try:
            for chunk in stream:
                pixels = ((chunk.video.float().clamp(-1, 1) + 1) * 127.5).round().byte()
                pixels = pixels.permute(0, 2, 3, 1).contiguous()
                height, width = pixels.shape[1:3]
                payload = {
                    "type": "chunk",
                    "index": chunk.index,
                    "frames_rgb24": pixels.numpy().tobytes(),
                    "frame_width": width,
                    "frame_height": height,
                    "frame_count": len(pixels),
                    "num_frames": len(pixels),
                    "fps": chunk.fps,
                    "start_frame": chunk.start_frame,
                    "runtime_metrics": chunk.runtime_metrics,
                }
                if chunk.audio is not None:
                    samples = chunk.audio[0].clamp(-1, 1).T.contiguous().numpy()
                    payload.update(
                        audio_pcm16=(samples * 32767).astype(np.int16).tobytes(),
                        audio_sample_rate=48000,
                        audio_channels=2,
                    )
                yield payload
        finally:
            stream.close()
            pipe.stop()
            self.pipeline = None


def get_service(gpu_num: int = 1, gpu_ids: list[str] | None = None) -> ViduS3ServerPushService:
    return ViduS3ServerPushService(gpu_num, gpu_ids)
