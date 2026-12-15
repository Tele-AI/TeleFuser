from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

MODULE_PATH = Path(__file__).parents[3] / "examples" / "vidu_s3" / "vidu_s3_stream.py"


def _module():
    spec = importlib.util.spec_from_file_location("vidu_s3_stream", MODULE_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_service_requires_official_checkout(monkeypatch, tmp_path):
    module = _module()
    monkeypatch.setattr(module, "VIDU_S3_ROOT", tmp_path / "missing")
    with pytest.raises(RuntimeError, match="VIDU_S3_ROOT"):
        module.ViduS3ServerPushService().start()


def test_service_requires_eight_gpus(monkeypatch, tmp_path):
    module = _module()
    monkeypatch.setattr(module, "VIDU_S3_ROOT", tmp_path)
    with pytest.raises(ValueError, match="8 GPUs"):
        module.ViduS3ServerPushService(gpu_num=1).start()


def test_get_service_matches_stream_contract():
    module = _module()
    service = module.get_service()
    assert hasattr(service, "start")
    assert hasattr(service, "stop")
    assert hasattr(service, "serve")
