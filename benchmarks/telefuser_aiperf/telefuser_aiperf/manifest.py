"""Machine-readable run manifest for benchmark results.

A run manifest records *what was measured* the same way a benchmark contract
records *what to test*: the immutable build under test, model and serving
configuration references, accelerator/runtime versions, workload dimensions,
the measurement window, metric names with units and aggregation semantics,
the outcome, and artifact digests.

The manifest is deliberately payload-free: no prompts, no input or generated
media, no credentials, no customer identifiers. :func:`validate_payload_free`
enforces this on every write so a manifest can be shared and reviewed without
leaking benchmark inputs.

This module is pure standard library on purpose: emitting and validating a
manifest must not require the AIPerf runner, a GPU, or any TeleFuser runtime
dependency.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MANIFEST_VERSION = "v1"

#: Keys that must never appear in a manifest. The list covers benchmark
#: payloads (prompts, media), credentials and customer identifiers.
_FORBIDDEN_KEY_FRAGMENTS = (
    "prompt",
    "negative_prompt",
    "image",
    "video",
    "audio",
    "media",
    "credential",
    "secret",
    "password",
    "token",
    "api_key",
    "customer",
)

#: Metric names that distinguish streaming latency phases. Contracts may emit
#: any subset; the point is that queue time, time to first output and
#: end-to-end completion are recorded separately instead of merged into one
#: latency number.
STREAMING_METRIC_NAMES = (
    "queue_time",
    "time_to_first_output",
    "end_to_end_latency",
)


class ManifestPayloadError(ValueError):
    """Raised when a manifest contains payload-like or sensitive keys."""


def utc_now_iso() -> str:
    """Current UTC time as an ISO-8601 string (second precision)."""

    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def canonical_dumps(obj: Any) -> str:
    """Stable JSON serialization used for digests (sorted keys, no spaces)."""

    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def digest_bytes(data: bytes) -> str:
    """SHA-256 hex digest of raw bytes."""

    return hashlib.sha256(data).hexdigest()


def digest_artifact(path: str | Path) -> str:
    """SHA-256 hex digest of a file on disk (streamed, large-file safe)."""

    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def validate_payload_free(manifest: dict[str, Any]) -> None:
    """Recursively reject manifests that carry payload-like or sensitive keys.

    Raises :class:`ManifestPayloadError` naming the offending key. Key matching
    is case-insensitive substring matching against
    :data:`_FORBIDDEN_KEY_FRAGMENTS`, so e.g. ``system_prompt_id`` is rejected
    while ``prompt_tokens_total`` — a metric *count*, not a payload — is a
    false positive callers may allow by renaming the metric (e.g.
    ``tokens_prompt_total``).
    """

    def _walk(node: Any, trail: str) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                key_str = str(key)
                lowered = key_str.lower()
                for fragment in _FORBIDDEN_KEY_FRAGMENTS:
                    if fragment in lowered:
                        raise ManifestPayloadError(
                            f"forbidden key {trail}{key_str!r} "
                            f"(manifests must be payload-free: {fragment!r})"
                        )
                _walk(value, f"{trail}{key_str}.")
        elif isinstance(node, list):
            for index, value in enumerate(node):
                _walk(value, f"{trail}{index}.")

    _walk(manifest, "")


def build_manifest(
    *,
    benchmark: dict[str, Any],
    build: dict[str, Any],
    model: dict[str, Any],
    environment: dict[str, Any],
    workload: dict[str, Any],
    measurement: dict[str, Any],
    metrics: list[dict[str, Any]],
    outcome: dict[str, Any],
    artifacts: list[dict[str, Any]] | None = None,
    notes: str | None = None,
) -> dict[str, Any]:
    """Assemble a manifest dict with required sections and defaults filled in.

    Sections map one-to-one to the JSON schema in ``schemas/run-manifest-v1.schema.json``.
    ``measurement`` gains a ``generated_at`` UTC timestamp automatically unless
    the caller supplies one explicitly.
    """

    manifest: dict[str, Any] = {
        "manifest_version": MANIFEST_VERSION,
        "benchmark": benchmark,
        "build": build,
        "model": model,
        "environment": environment,
        "workload": workload,
        "measurement": measurement,
        "metrics": metrics,
        "outcome": outcome,
    }
    if artifacts:
        manifest["artifacts"] = artifacts
    if notes is not None:
        manifest["notes"] = notes
    manifest["measurement"].setdefault("generated_at", utc_now_iso())
    validate_payload_free(manifest)
    return manifest


def digest_manifest(manifest: dict[str, Any]) -> str:
    """SHA-256 digest over the canonical form of a manifest (no file needed)."""

    return digest_bytes(canonical_dumps(manifest).encode("utf-8"))


def write_manifest(manifest: dict[str, Any], path: str | Path) -> str:
    """Validate and write a manifest as human-readable JSON.

    Returns the manifest digest so callers can record/receipt it alongside
    the file. Writing is refused (with :class:`ManifestPayloadError`) if the
    manifest carries payload-like keys.
    """

    validate_payload_free(manifest)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return digest_manifest(manifest)


__all__ = [
    "MANIFEST_VERSION",
    "ManifestPayloadError",
    "STREAMING_METRIC_NAMES",
    "build_manifest",
    "canonical_dumps",
    "digest_artifact",
    "digest_bytes",
    "digest_manifest",
    "utc_now_iso",
    "validate_payload_free",
    "write_manifest",
]
