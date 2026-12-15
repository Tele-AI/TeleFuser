"""TeleFuser server-push adapter for the official Vidu S3 offline example."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import AsyncGenerator
from pathlib import Path

import av

VIDU_S3_ROOT = Path(os.environ.get("VIDU_S3_ROOT", "")).expanduser()
DEFAULT_FPS = 24
DEFAULT_CHUNK_FRAMES = 12


def _required_root() -> Path:
    if not VIDU_S3_ROOT.is_dir():
        raise RuntimeError("Set VIDU_S3_ROOT to a checkout of https://github.com/shengshu-ai/Vidu-S3")
    return VIDU_S3_ROOT


def _decode(path: Path) -> tuple[list[bytes], int, int, float]:
    container = av.open(str(path))
    try:
        stream = container.streams.video[0]
        frames = [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
        if not frames:
            raise RuntimeError(f"Vidu S3 produced no video frames: {path}")
        height, width = frames[0].shape[:2]
        return [frame.tobytes() for frame in frames], width, height, float(stream.average_rate or DEFAULT_FPS)
    finally:
        container.close()


class ViduS3ServerPushService:
    """Run an official Vidu S3 example and publish RGB chunks."""

    def __init__(self, gpu_num: int = 8, gpu_ids: list[str] | None = None) -> None:
        self.gpu_num = int(gpu_num)
        self.gpu_ids = gpu_ids
        self._started = False

    def start(self) -> None:
        _required_root()
        if self.gpu_num != 8:
            raise ValueError("The official Vidu S3 offline runtime requires 8 GPUs: 4 backbone + 4 refiner")
        self._started = True

    def stop(self) -> None:
        self._started = False

    async def serve(self, request: dict) -> AsyncGenerator[dict, None]:
        if not self._started:
            raise RuntimeError("Vidu S3 service has not been started")
        task = request.get("task", "avatar")
        if task not in {"avatar", "editing"}:
            raise ValueError("Vidu S3 task must be 'avatar' or 'editing'")
        output_path = request.get("output_path")
        output = Path(output_path or tempfile.mktemp(prefix="vidu-s3-", suffix=".mp4"))
        command = [sys.executable, "-m", "engine.apps.offline_inference", task,
                   "--variant", request.get("variant", "pro"), "--output", str(output)]
        if request.get("model_root"):
            command.extend(["--model-root", str(request["model_root"])])
        if request.get("duration_s") is not None:
            command.extend(["--duration", str(request["duration_s"])])
        if request.get("prompt"):
            command.extend(["--prompt", str(request["prompt"])])
        for key in ("image", "audio", "video", "reference_image", "prompt_file"):
            values = request.get(key)
            if values is None:
                continue
            values = values if isinstance(values, (list, tuple)) else [values]
            flag = "--reference-image" if key == "reference_image" else f"--{key.replace('_', '-')}"
            for value in values:
                command.extend([flag, str(value)])
        started = time.perf_counter()
        try:
            await asyncio.to_thread(subprocess.run, command, cwd=str(_required_root()), check=True,
                                    env={**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(map(str, self.gpu_ids or range(8)))})
            frames, width, height, fps = await asyncio.to_thread(_decode, output)
            chunk_frames = max(1, int(request.get("chunk_frames", DEFAULT_CHUNK_FRAMES)))
            for index in range(0, len(frames), chunk_frames):
                chunk = frames[index:index + chunk_frames]
                yield {"type": "chunk", "index": index // chunk_frames,
                       "frames_rgb24": b"".join(chunk), "frame_width": width,
                       "frame_height": height, "frame_count": len(chunk), "num_frames": len(chunk),
                       "fps": fps, "resolution": f"{width}x{height}",
                       "elapsed_s": time.perf_counter() - started}
        finally:
            if output_path is None:
                output.unlink(missing_ok=True)


def get_service(gpu_num: int = 8, gpu_ids: list[str] | None = None) -> ViduS3ServerPushService:
    return ViduS3ServerPushService(gpu_num=gpu_num, gpu_ids=gpu_ids)
