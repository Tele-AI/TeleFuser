"""Record official Music3 example runs with matched precision, inputs and SDPA settings.

Run from a TeleFuser checkout. Artifacts are written outside the source tree by default.
This benchmarks the published Diffusers path, not the native SGLang serving stack.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import torch

from telefuser.core.config import AttentionConfig, ModelRuntimeConfig, ParallelConfig, QuantConfig
from telefuser.pipelines.minimax_music3 import MiniMaxMusic3Pipeline, MiniMaxMusic3PipelineConfig
from telefuser.worker import ParallelWorker

# Spawn restores the parent's argv before importing this module. Configure the
# same backend in every rank without adding framework settings or environment variables.
_backend_parser = argparse.ArgumentParser(add_help=False)
_backend_parser.add_argument("--sdpa_backend", choices=("flash", "auto"), default="flash")
_backend_args, _ = _backend_parser.parse_known_args()
torch.backends.cuda.enable_cudnn_sdp(_backend_args.sdpa_backend == "auto")
torch.backends.cudnn.deterministic = _backend_args.sdpa_backend == "flash"

PROMPT = (
    "A warm acoustic pop song with intimate female vocals, fingerpicked guitar, soft piano, "
    "and a gradual emotional build into a wide final chorus."
)
LYRICS = "[Verse]\nMorning light filtering through the pine\n[Chorus]\nSoftly the world begins to breathe"


def load_pipeline(args: argparse.Namespace) -> Any:
    if args.implementation == "official":
        from diffusers import MiniMaxMusic3ModularPipeline

        pipe = MiniMaxMusic3ModularPipeline.from_pretrained(args.model_root)
        pipe.load_components(pretrained_model_name_or_path=args.model_root, torch_dtype=torch.bfloat16)
        pipe.to("cuda:0")
        return pipe
    config = MiniMaxMusic3PipelineConfig(
        depth_cuda_graph=args.cuda_graph,
        flow_cuda_graph=args.cuda_graph,
        semantic_config=ModelRuntimeConfig(quant_config=QuantConfig(enabled=args.fp8)),
        denoise_config=ModelRuntimeConfig(quant_config=QuantConfig(enabled=args.fp8)),
    )
    if args.tp_degree > 1:
        config.semantic_config.parallel_config = ParallelConfig(
            device_ids=list(range(args.tp_degree)),
            tp_degree=args.tp_degree,
            worker_intra_op_threads=8,
        )
    if args.tp_degree * args.sp_degree > 1:
        config.denoise_config.parallel_config = ParallelConfig(
            device_ids=list(range(args.tp_degree * args.sp_degree)),
            tp_degree=args.tp_degree,
            sp_ulysses_degree=args.sp_degree,
            worker_intra_op_threads=8,
        )
    if args.sol:
        config.denoise_config.attention_config = AttentionConfig.sol_attention(
            dense_timesteps=1,
            dense_layers=1,
            tau=1.0,
            sol_fp8=args.fp8,
        )
    return MiniMaxMusic3Pipeline.from_pretrained(args.model_root, config)


def main() -> None:
    import soundfile as sf

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_root", required=True)
    parser.add_argument("--implementation", choices=("official", "telefuser"), default="telefuser")
    parser.add_argument("--output_dir", type=Path, default=Path("/tmp/music3-benchmark"))
    parser.add_argument("--tp_degree", type=int, default=1)
    parser.add_argument("--sp_degree", type=int, default=1)
    parser.add_argument("--fp8", action="store_true")
    parser.add_argument("--sol", action="store_true")
    parser.add_argument("--cuda_graph", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--audio_duration", type=float, default=60.0)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--sdpa_backend", choices=("flash", "auto"), default="flash")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("runs must be positive")
    if args.implementation == "official" and (args.fp8 or args.sol or args.tp_degree != 1 or args.sp_degree != 1):
        parser.error("The official Diffusers reference uses single-device BF16 SDPA")
    if args.implementation == "official":
        args.cuda_graph = False
    torch.set_num_threads(8)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pipe = load_pipeline(args)
    inputs = dict(prompt=PROMPT, lyrics=LYRICS, audio_duration=args.audio_duration, num_inference_steps=30)
    metadata = dict(vars(args), output_dir=str(args.output_dir), torch=torch.__version__, inputs=inputs, seed=7)
    (args.output_dir / "config.json").write_text(json.dumps(metadata, indent=2))
    records = []
    try:
        for index in range(args.runs + 1):
            workers = (
                [stage for stage in pipe._get_stages() if isinstance(stage, ParallelWorker)]
                if isinstance(pipe, MiniMaxMusic3Pipeline)
                else []
            )
            for worker in workers:
                worker.reset_device_memory_peak(sync=True)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            with torch.inference_mode():
                if args.implementation == "official":
                    audio = pipe(
                        **inputs,
                        generator=torch.Generator(device="cpu").manual_seed(7),
                        output_type="pt",
                        output="audios",
                    ).cpu()
                else:
                    audio = pipe(**inputs, seed=7)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            if not torch.isfinite(audio).all() or audio.std() <= 1e-4:
                raise RuntimeError("Generated audio is non-finite or silent")
            path = args.output_dir / f"run-{index}.wav"
            sf.write(path, audio[0].T.numpy(), pipe.sampling_rate, subtype="PCM_16")
            record = dict(
                run=index,
                warmup=index == 0,
                latency_s=elapsed,
                samples=audio.shape[-1],
                duration_s=audio.shape[-1] / pipe.sampling_rate,
                sampling_rate=pipe.sampling_rate,
                parent_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                worker_memory={worker.name: worker.device_memory_snapshots(sync=True) for worker in workers},
                wav_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                file=str(path),
            )
            records.append(record)
            (args.output_dir / "runs.json").write_text(json.dumps(records, indent=2))
            print(json.dumps(record), flush=True)
    finally:
        if isinstance(pipe, MiniMaxMusic3Pipeline):
            pipe.close()


if __name__ == "__main__":
    main()
