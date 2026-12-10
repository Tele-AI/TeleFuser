"""Tests for the run manifest emitter (pure stdlib, no AIPerf/GPU needed).

The manifest module is deliberately dependency-free, so these tests load it
standalone from its file path. That both keeps the tests runnable without the
AIPerf runtime and verifies the zero-dependency property itself.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

_MODULE_PATH = Path(__file__).resolve().parent.parent / "telefuser_aiperf" / "manifest.py"
_spec = importlib.util.spec_from_file_location("_telefuser_aiperf_manifest", _MODULE_PATH)
manifest = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(manifest)

MANIFEST_VERSION = manifest.MANIFEST_VERSION
ManifestPayloadError = manifest.ManifestPayloadError
build_manifest = manifest.build_manifest
canonical_dumps = manifest.canonical_dumps
digest_manifest = manifest.digest_manifest
validate_payload_free = manifest.validate_payload_free
write_manifest = manifest.write_manifest


def _minimal_manifest() -> dict:
    return build_manifest(
        benchmark={"name": "telefuser_aiperf_video", "contract_version": "v1"},
        build={"repository": "https://github.com/Tele-AI/TeleFuser", "commit": "e6c2f77"},
        model={"model": "Wan2.1-I2V-14B-480P"},
        environment={"accelerator": "cpu"},
        workload={"requests": 4},
        measurement={"aggregation": "mean over completed requests"},
        metrics=[{"name": "end_to_end_latency", "unit": "s", "value": 1.5}],
        outcome={"status": "completed"},
    )


def test_build_fills_version_and_timestamp() -> None:
    manifest = _minimal_manifest()
    assert manifest["manifest_version"] == MANIFEST_VERSION
    assert "generated_at" in manifest["measurement"]
    assert manifest["measurement"]["generated_at"].endswith("+00:00")


def test_canonical_form_is_stable_across_key_order() -> None:
    a = {"b": 1, "a": {"d": 2, "c": 3}}
    b = {"a": {"c": 3, "d": 2}, "b": 1}
    assert canonical_dumps(a) == canonical_dumps(b)
    assert digest_manifest(a) == digest_manifest(b)


def test_digest_changes_when_content_changes() -> None:
    first = _minimal_manifest()
    second = _minimal_manifest()
    second["outcome"]["status"] = "partial"
    assert digest_manifest(first) != digest_manifest(second)


def test_write_manifest_roundtrip(tmp_path: Path) -> None:
    manifest = _minimal_manifest()
    target = tmp_path / "runs" / "manifest.json"
    digest = write_manifest(manifest, target)
    loaded = json.loads(target.read_text(encoding="utf-8"))
    assert digest == digest_manifest(loaded)
    assert loaded["benchmark"]["name"] == "telefuser_aiperf_video"


def test_payload_free_guard_rejects_prompts(tmp_path: Path) -> None:
    manifest = _minimal_manifest()
    manifest["workload"]["prompt"] = "a cat surfing a wave"
    with pytest.raises(ManifestPayloadError):
        write_manifest(manifest, tmp_path / "m.json")


def test_payload_free_guard_rejects_credentials_nested() -> None:
    manifest = _minimal_manifest()
    manifest["environment"]["runtime"] = {"api_key": "sk-nope"}
    with pytest.raises(ManifestPayloadError):
        validate_payload_free(manifest)


def test_payload_free_guard_checks_keys_not_values() -> None:
    # Values may legitimately mention media (e.g. artifact paths); the guard
    # targets payload-carrying *keys*.
    manifest = _minimal_manifest()
    manifest["artifacts"] = [{"path": "out.mp4", "sha256": "0" * 64, "role": "generated_video"}]
    validate_payload_free(manifest)  # must not raise
    manifest["artifacts"][0]["video_digest"] = "0" * 64  # forbidden key
    with pytest.raises(ManifestPayloadError):
        validate_payload_free(manifest)


def test_metric_counts_are_not_payloads() -> None:
    manifest = _minimal_manifest()
    manifest["metrics"].append({"name": "tokens_total", "unit": "1", "value": 4096})
    validate_payload_free(manifest)  # must not raise


def test_streaming_metrics_are_separate_phases() -> None:
    manifest = _minimal_manifest()
    manifest["metrics"] = [
        {"name": "queue_time", "unit": "s", "value": 0.4, "phase": "queue"},
        {"name": "time_to_first_output", "unit": "s", "value": 3.1, "phase": "first_output"},
        {"name": "end_to_end_latency", "unit": "s", "value": 6.9, "phase": "end_to_end"},
    ]
    names = {m["name"] for m in manifest["metrics"]}
    assert names == {"queue_time", "time_to_first_output", "end_to_end_latency"}


def test_example_manifest_is_payload_free() -> None:
    example_path = Path(__file__).resolve().parent.parent / "manifests" / "example-run-manifest.json"
    if not example_path.exists():  # pragma: no cover - sdist layouts
        pytest.skip("example manifest not present")
    manifest = json.loads(example_path.read_text(encoding="utf-8"))
    validate_payload_free(manifest)
