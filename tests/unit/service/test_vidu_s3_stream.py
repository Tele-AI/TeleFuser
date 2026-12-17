from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from examples.vidu_s3.common import pipeline_config
from telefuser.core.config import ModelRuntimeConfig
from telefuser.pipelines.vidu_s3 import ViduS3Pipeline, ViduS3PipelineConfig
from tools.validation.benchmark_vidu_s3 import compare_frames

MODULE_PATH = Path(__file__).parents[3] / "examples" / "vidu_s3" / "vidu_s3_stream.py"


def _module():
    spec = importlib.util.spec_from_file_location("vidu_s3_stream", MODULE_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_pipeline_config_validates_model_backend_and_task():
    assert ViduS3PipelineConfig(task="avatar", variant="mini").gemm_backend == "int8"
    assert ViduS3PipelineConfig(task="editing", variant="pro").gemm_backend == "w4a8"
    with pytest.raises(ValueError, match="task avatar/editing"):
        ViduS3PipelineConfig(task="t2v")
    with pytest.raises(ValueError, match="supports one device or TP4"):
        runtime = ModelRuntimeConfig()
        runtime.parallel_config.device_ids = [0, 1, 2]
        runtime.parallel_config.tp_degree = 3
        ViduS3PipelineConfig(variant="pro", backbone_config=runtime)


def test_example_config_uses_existing_runtime_fields():
    config = pipeline_config("avatar", "mini", gpu_num=1)
    assert config.backbone_config.device_type == "cuda"
    assert config.backbone_config.device_id == 0
    assert config.backbone_config.attention_config.attn_impl.name == "TORCH_SDPA"
    with pytest.raises(ValueError, match="one GPU or four-GPU"):
        pipeline_config("avatar", "mini", gpu_num=2)


def test_native_pipeline_exposes_framework_contract():
    pipeline = ViduS3Pipeline()
    assert isinstance(pipeline, ViduS3Pipeline)
    assert hasattr(pipeline, "init")
    assert hasattr(pipeline, "stream")
    assert hasattr(pipeline, "enable_metrics")


def test_loader_selects_requested_backbone_checkpoint_format(tmp_path, monkeypatch):
    from telefuser.models.vidu_s3.loader import ViduS3Component

    seen = {}

    def build(config, task):
        seen.update(config)
        return object()

    import telefuser.models.vidu_s3.transformer as transformer

    monkeypatch.setattr(transformer, "build_vidu_s3_model", build)
    component = ViduS3Component(tmp_path, "backbone", "avatar", "mini", "bf16")
    component.materialize(__import__("torch").device("cpu"))
    assert seen["path"].endswith("avatar-mini/backbone/bf16")


def test_stream_service_uses_native_pipeline():
    module = _module()
    service = module.get_service()
    assert isinstance(service, module.ViduS3ServerPushService)
    assert service.pipeline is None
    service.start()
    service.stop()


def test_quality_comparison_requires_aligned_rgb_videos():
    reference = __import__("numpy").zeros((2, 8, 8, 3), dtype="uint8")
    result = compare_frames(reference, reference.copy())
    assert result["frames"] == 2
    assert result["psnr_db"] is None
    assert result["identical"] is True
    assert result["ssim"] == 1.0
    with pytest.raises(ValueError, match="aligned"):
        compare_frames(reference, reference[:1])
