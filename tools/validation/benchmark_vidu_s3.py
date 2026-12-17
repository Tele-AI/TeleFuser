"""Benchmark native TeleFuser Vidu S3 and compare packed output to BF16."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from examples.vidu_s3.common import pipeline_config
from telefuser.pipelines.vidu_s3 import ViduS3Pipeline
from telefuser.pipelines.vidu_s3.media import frames_from_video, save_video


def compare_frames(reference: np.ndarray, candidate: np.ndarray) -> dict[str, float | int | None]:
    """Compute full-reference metrics after enforcing matching frame geometry."""
    if reference.shape != candidate.shape or reference.ndim != 4:
        raise ValueError(f"Expected aligned [T,H,W,C] videos; got {reference.shape} and {candidate.shape}")
    if reference.dtype != np.uint8 or candidate.dtype != np.uint8:
        raise ValueError("Video comparison inputs must be uint8 RGB frames")
    identical = np.array_equal(reference, candidate)
    psnr = None if identical else float(peak_signal_noise_ratio(reference, candidate, data_range=255))
    ssim_values = [structural_similarity(a, b, channel_axis=-1, data_range=255) for a, b in zip(reference, candidate)]
    return {
        "frames": len(reference),
        "psnr_db": psnr,
        "identical": identical,
        "ssim": float(np.mean(ssim_values)),
        "temporal_delta_l1": float(np.abs(np.diff(candidate.astype(np.float32), axis=0)).mean())
        if len(candidate) > 1
        else 0.0,
    }


def _synchronize() -> None:
    if torch.cuda.is_available():
        for device in range(torch.cuda.device_count()):
            torch.cuda.synchronize(device)


def run_variant(args: argparse.Namespace, gemm_backend: str, output: Path) -> tuple[np.ndarray, dict[str, Any]]:
    config = pipeline_config(
        args.task,
        args.variant,
        1 if args.stage_placement else args.gpu_num,
        attn_impl=args.attn_impl,
        gemm_backend=gemm_backend,
    )
    if args.stage_placement:
        if args.gpu_num != 4:
            raise ValueError("Stage placement requires four GPUs")
        for runtime, device in (
            (config.text_config, 0),
            (config.audio_config, 0),
            (config.backbone_config, 1),
            (config.refiner_config, 2),
            (config.vae_config, 3),
        ):
            runtime.device_id = device
    load_started = time.perf_counter()
    pipeline = ViduS3Pipeline.from_pretrained(args.model_root, config)
    _synchronize()
    load_seconds = time.perf_counter() - load_started
    chunk_facts: list[dict[str, float]] = []
    frames: list[torch.Tensor] = []
    try:
        inputs = dict(
            image=args.image,
            audio=args.audio,
            video=args.video,
            reference_images=tuple(args.reference_image),
            duration=args.duration,
            resolution=args.resolution,
            seed=args.seed,
        )
        for _ in range(args.warmup):
            for _chunk in pipeline.stream(args.prompt, **inputs):
                pass
        _synchronize()
        for device in range(torch.cuda.device_count()):
            torch.cuda.reset_peak_memory_stats(device)
        generation_started = time.perf_counter()
        stream = pipeline.stream(
            args.prompt,
            image=args.image,
            audio=args.audio,
            video=args.video,
            reference_images=tuple(args.reference_image),
            duration=args.duration,
            resolution=args.resolution,
            seed=args.seed,
        )
        for chunk in stream:
            _synchronize()
            chunk_facts.append(dict(chunk.runtime_metrics))
            frames.append(chunk.video)
        _synchronize()
        generation_seconds = time.perf_counter() - generation_started
        if not frames:
            raise RuntimeError("Vidu S3 emitted no frames")
        video = torch.cat(frames)
        rgb = frames_from_video(video.permute(1, 0, 2, 3).unsqueeze(0))
        save_video(rgb, output)
        frame_count = len(video)
        report = {
            "gemm_backend": gemm_backend,
            "refiner_gemm_backend": "int8",
            "load_seconds": load_seconds,
            "generation_seconds": generation_seconds,
            "frames": frame_count,
            "generated_fps": frame_count / generation_seconds,
            "memory": [
                {
                    "device": i,
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(i),
                    "peak_reserved_bytes": torch.cuda.max_memory_reserved(i),
                }
                for i in range(torch.cuda.device_count())
            ],
            "chunks": chunk_facts,
            "output": str(output),
        }
        return rgb, report
    finally:
        pipeline.stop()
        del pipeline
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--task", choices=("avatar", "editing"), required=True)
    parser.add_argument("--variant", choices=("mini", "pro"), default="mini")
    parser.add_argument("--gpu-num", type=int, choices=(1, 4), default=1)
    parser.add_argument(
        "--stage-placement", action="store_true", help="Place text/audio, backbone, refiner and VAE on separate GPUs"
    )
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--attn-impl", default="TORCH_SDPA")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--audio", type=Path)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--reference-image", type=Path, action="append", default=[])
    parser.add_argument("--duration", type=float)
    parser.add_argument("--resolution", default="512")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.task == "avatar" and args.duration is None:
        args.duration = 0.5
    packed = "int8" if args.variant == "mini" else "w4a8"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    bf16, bf16_report = run_variant(args, "bf16", args.output_dir / "bf16.mp4")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    candidate, packed_report = run_variant(args, packed, args.output_dir / f"{packed}.mp4")
    report = {
        "workload": {
            "task": args.task,
            "variant": args.variant,
            "gpu_num": args.gpu_num,
            "attention": args.attn_impl,
            "prompt": args.prompt,
            "seed": args.seed,
            "resolution": args.resolution,
            "duration_seconds": args.duration,
        },
        "bf16": bf16_report,
        "packed": packed_report,
        "quality_vs_bf16": compare_frames(bf16, candidate),
    }
    result = json.dumps(report, indent=2, allow_nan=False) + "\n"
    (args.output_dir / "benchmark.json").write_text(result, encoding="utf-8")
    print(result, end="")


if __name__ == "__main__":
    main()
