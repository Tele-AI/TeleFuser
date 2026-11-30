"""Run the official MiniMax Music3 lyric/caption example through TeleFuser stages."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch

from telefuser.core.config import ModelRuntimeConfig
from telefuser.pipelines.minimax_music3 import MiniMaxMusic3Pipeline, MiniMaxMusic3PipelineConfig

PPL_CONFIG = dict(
    model_root="MiniMaxAI/MiniMax-Music3",
    prompt="A warm acoustic pop song with intimate female vocals, fingerpicked guitar, soft piano, "
    "and a gradual emotional build into a wide final chorus.",
    lyrics="[Verse]\nMorning light filtering through the pine\n[Chorus]\nSoftly the world begins to breathe",
    audio_duration=60.0,
    num_inference_steps=30,
    seed=7,
    output_path="work_dirs/minimax_music3.wav",
)


def get_pipeline(model_root: str = PPL_CONFIG["model_root"], gpu_num: int = 1) -> MiniMaxMusic3Pipeline:
    if gpu_num not in (1, 2):
        raise ValueError("gpu_num must be 1 or 2; two GPUs place AR on GPU0 and synthesis on GPU1")
    config = MiniMaxMusic3PipelineConfig(
        semantic_config=ModelRuntimeConfig(device_id=0),
        denoise_config=ModelRuntimeConfig(device_id=gpu_num - 1),
        decode_config=ModelRuntimeConfig(device_id=gpu_num - 1),
    )
    return MiniMaxMusic3Pipeline.from_pretrained(model_root, config)


def run(
    pipeline: MiniMaxMusic3Pipeline,
    prompt: str = PPL_CONFIG["prompt"],
    lyrics: str = PPL_CONFIG["lyrics"],
    audio_duration: float = PPL_CONFIG["audio_duration"],
    num_inference_steps: int = PPL_CONFIG["num_inference_steps"],
    seed: int = PPL_CONFIG["seed"],
) -> torch.Tensor:
    return pipeline(
        prompt=prompt, lyrics=lyrics, audio_duration=audio_duration, num_inference_steps=num_inference_steps, seed=seed
    )


def run_with_file(pipeline: MiniMaxMusic3Pipeline, output_path: str = PPL_CONFIG["output_path"], **kwargs: Any) -> str:
    import soundfile as sf

    audio = run(pipeline, **kwargs)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, audio[0].T.numpy(), pipeline.sampling_rate, subtype="PCM_16")
    return str(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name, value in PPL_CONFIG.items():
        parser.add_argument("--" + name, default=value, type=type(value))
    parser.add_argument("--gpu_num", type=int, default=1)
    args = vars(parser.parse_args())
    pipe = get_pipeline(args.pop("model_root"), args.pop("gpu_num"))
    print(run_with_file(pipe, **args))
