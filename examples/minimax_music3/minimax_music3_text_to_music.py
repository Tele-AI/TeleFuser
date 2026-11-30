"""Run the official MiniMax Music3 lyric/caption example through TeleFuser stages."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch

from telefuser.core.config import AttentionConfig, ModelRuntimeConfig, ParallelConfig, QuantConfig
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


def get_pipeline(
    model_root: str = PPL_CONFIG["model_root"],
    gpu_num: int = 1,
    *,
    tp_degree: int = 1,
    sp_degree: int = 1,
    fp8: bool = False,
    sol: bool = False,
    depth_cuda_graph: bool = True,
    flow_cuda_graph: bool = True,
) -> MiniMaxMusic3Pipeline:
    if tp_degree not in (1, 2, 4) or sp_degree not in (1, 2, 4) or tp_degree * sp_degree > 4:
        raise ValueError("Supported topologies are TP1/2/4, SP2/4 and SP2*TP2")
    world = tp_degree * sp_degree
    if gpu_num < world or gpu_num not in (1, 2, 4):
        raise ValueError("gpu_num must be 1, 2 or 4 and cover the requested SP*TP topology")
    synthesis_device = gpu_num - 1 if world == 1 else 0
    config = MiniMaxMusic3PipelineConfig(
        depth_cuda_graph=depth_cuda_graph,
        flow_cuda_graph=flow_cuda_graph,
        semantic_config=ModelRuntimeConfig(device_id=0, quant_config=QuantConfig(enabled=fp8)),
        denoise_config=ModelRuntimeConfig(device_id=synthesis_device, quant_config=QuantConfig(enabled=fp8)),
        decode_config=ModelRuntimeConfig(device_id=synthesis_device),
    )
    if tp_degree > 1:
        config.semantic_config.parallel_config = ParallelConfig(
            device_ids=list(range(tp_degree)), tp_degree=tp_degree, worker_intra_op_threads=8
        )
    if world > 1:
        config.denoise_config.parallel_config = ParallelConfig(
            device_ids=list(range(world)),
            tp_degree=tp_degree,
            sp_ulysses_degree=sp_degree,
            worker_intra_op_threads=8,
        )
    if sol:
        config.denoise_config.attention_config = AttentionConfig.sol_attention(
            dense_timesteps=1,
            dense_layers=1,
            sol_fp8=fp8,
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
    torch.set_num_threads(8)
    parser = argparse.ArgumentParser(description=__doc__)
    for name, value in PPL_CONFIG.items():
        parser.add_argument("--" + name, default=value, type=type(value))
    parser.add_argument("--gpu_num", type=int, default=1)
    parser.add_argument("--tp_degree", type=int, default=1)
    parser.add_argument("--sp_degree", type=int, default=1)
    parser.add_argument("--fp8", action="store_true")
    parser.add_argument("--sol", action="store_true")
    parser.add_argument("--depth_cuda_graph", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--flow_cuda_graph", action=argparse.BooleanOptionalAction, default=True)
    args = vars(parser.parse_args())
    options = {
        name: args.pop(name)
        for name in (
            "model_root",
            "gpu_num",
            "tp_degree",
            "sp_degree",
            "fp8",
            "sol",
            "depth_cuda_graph",
            "flow_cuda_graph",
        )
    }
    pipe = get_pipeline(**options)
    try:
        print(run_with_file(pipe, **args))
    finally:
        pipe.close()
