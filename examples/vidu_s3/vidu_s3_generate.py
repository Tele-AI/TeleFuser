"""Native Avatar/Editing CLI, including the official sample inputs."""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from examples.vidu_s3.common import pipeline_config
from telefuser.pipelines.vidu_s3 import ViduS3Pipeline
from telefuser.pipelines.vidu_s3.media import frames_from_video, save_video


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("avatar", "editing"), required=True)
    parser.add_argument("--variant", choices=("mini", "pro"), default="mini")
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--official-assets", type=Path, help="Official Vidu-S3 assets directory")
    parser.add_argument("--prompt")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--audio", type=Path)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--reference-image", type=Path, action="append", default=[])
    parser.add_argument("--duration", type=float)
    parser.add_argument("--resolution", default="512")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu-num", type=int, default=1)
    parser.add_argument("--attn-impl", default="TORCH_SDPA")
    parser.add_argument("--gemm-backend", choices=("bf16", "int8", "w4a8"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.official_assets:
        assets = args.official_assets
        if any((args.prompt, args.image, args.audio, args.video, args.reference_image)):
            parser.error("Choose official assets or explicit custom inputs")
        if args.task == "avatar":
            args.image, args.audio = assets / "avatar_example_image.png", assets / "avatar_example_audio.wav"
            args.prompt = (assets / "avatar_example_prompt.json").read_text()
        else:
            args.video = assets / "editing_example_source.mp4"
            args.reference_image = [assets / "editing_example_subject.webp", assets / "editing_example_background.png"]
            args.prompt = (assets / "editing_example_prompt.txt").read_text()
    if not args.prompt:
        parser.error("Provide --prompt or --official-assets")
    if args.task == "avatar" and args.duration is None:
        args.duration = 1.0
    config = pipeline_config(
        args.task, args.variant, args.gpu_num, attn_impl=args.attn_impl, gemm_backend=args.gemm_backend
    )
    pipe = ViduS3Pipeline.from_pretrained(args.model_root, config)
    try:
        result = pipe(
            args.prompt,
            image=args.image,
            audio=args.audio,
            video=args.video,
            reference_images=tuple(args.reference_image),
            duration=args.duration,
            resolution=args.resolution,
            seed=args.seed,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        video_frames = frames_from_video(result.video.permute(1, 0, 2, 3).unsqueeze(0))
        if result.audio is not None:
            import soundfile as sf

            with tempfile.TemporaryDirectory(prefix="vidu-s3-mux-", dir=args.output.parent) as directory:
                directory = Path(directory)
                video_path, audio_path = directory / "video.mp4", directory / "audio.wav"
                save_video(video_frames, video_path)
                sf.write(audio_path, result.audio[0].T.numpy(), 48000, subtype="PCM_16")
                subprocess.run(
                    [
                        "ffmpeg",
                        "-v",
                        "error",
                        "-y",
                        "-i",
                        str(video_path),
                        "-i",
                        str(audio_path),
                        "-map",
                        "0:v:0",
                        "-map",
                        "1:a:0",
                        "-c:v",
                        "copy",
                        "-c:a",
                        "aac",
                        "-shortest",
                        str(args.output),
                    ],
                    check=True,
                )
        else:
            save_video(video_frames, args.output)
        args.output.with_suffix(".json").write_text(
            json.dumps({"chunks": result.runtime_metrics, "frames": len(result.video)}, indent=2)
        )
    finally:
        pipe.stop()


if __name__ == "__main__":
    main()
