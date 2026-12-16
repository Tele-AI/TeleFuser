"""Vidu S3 example configuration using existing TeleFuser runtime fields."""

from __future__ import annotations

from telefuser.core.config import AttentionConfig, AttnImplType
from telefuser.pipelines.vidu_s3 import ViduS3PipelineConfig


def pipeline_config(
    task: str,
    variant: str,
    gpu_num: int = 1,
    gpu_ids: list[str] | None = None,
    attn_impl: str = "TORCH_SDPA",
    gemm_backend: str | None = None,
) -> ViduS3PipelineConfig:
    if gpu_num not in (1, 4):
        raise ValueError("The Vidu S3 example supports one GPU or four-GPU stage workers")
    ids = [int(str(item).removeprefix("cuda:")) for item in (gpu_ids or list(range(gpu_num)))]
    if len(ids) != gpu_num or len(set(ids)) != gpu_num:
        raise ValueError("GPU assignment must contain gpu_num distinct IDs")
    config = ViduS3PipelineConfig(task=task, variant=variant, gemm_backend=gemm_backend)
    for runtime in (
        config.text_config,
        config.audio_config,
        config.vae_config,
        config.backbone_config,
        config.refiner_config,
    ):
        runtime.device_type = "cuda"
        runtime.device_id = ids[0]
        runtime.attention_config = AttentionConfig.dense_attention(AttnImplType[attn_impl])
    if gpu_num > 1:
        for runtime in (config.backbone_config, config.refiner_config, config.vae_config):
            runtime.parallel_config.device_ids = ids
            runtime.parallel_config.sp_ulysses_degree = gpu_num
        if variant == "pro":
            config.backbone_config.parallel_config.sp_ulysses_degree = 1
            config.backbone_config.parallel_config.tp_degree = gpu_num
    return config
