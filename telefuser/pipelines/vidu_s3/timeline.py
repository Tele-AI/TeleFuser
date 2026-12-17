# Ported from Vidu-S3 c03189a; see telefuser/models/vidu_s3/LICENSE.
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PromptSegment:
    start: float
    end: float
    prompt: str


@dataclass(frozen=True)
class AvatarReferenceChange:
    start: float
    images: tuple[Path, ...]


def load_avatar_reference_timeline(path: Path, duration: float) -> tuple[AvatarReferenceChange, ...]:
    items = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(items, list):
        raise ValueError("Avatar reference timeline must be a JSON array")

    changes = []
    previous_start = -1.0
    for index, item in enumerate(items):
        if not isinstance(item, dict) or item.keys() != {"start", "images"}:
            raise ValueError(f"Avatar reference timeline entry {index} needs start and images")
        start, images = item["start"], item["images"]
        if type(start) not in (int, float) or not math.isfinite(start) or start < 0 or start <= previous_start:
            raise ValueError(f"Avatar reference timeline entry {index} must have a nonnegative, increasing start time")
        if (
            not isinstance(images, list)
            or len(images) > 3
            or any(not isinstance(image, str) or not image.strip() for image in images)
        ):
            raise ValueError(f"Avatar reference timeline entry {index} needs up to three image paths")
        previous_start = start
        if start < duration:
            paths = tuple((path.parent / image).resolve() for image in images)
            for image in paths:
                if not image.is_file():
                    raise ValueError(f"Avatar reference image not found: {image}")
            changes.append(AvatarReferenceChange(float(start), paths))
    return tuple(changes)


def parse_prompt_timeline(
    prompt: str | list | dict,
    duration: float | None = None,
) -> list[PromptSegment]:
    """Parse a prompt timeline JSON into chronological segments.

    Accepted shapes::

        [{"time_range": [0.0, 5.0], "prompt": "..."}, ...]
        [{"time_range": [0, 5], "Style": "...", ...}, ...]
        [{"start": 0, "end": 5, "prompt": "..."}, ...]
        [[0, 5, "..."], ...]
        {"start": 0, "end": 5, "prompt": "..."}
        "plain prompt"  ->  one segment covering ``duration``

    A dict with ``time_range`` uses its ``prompt`` string when ``prompt`` is
    the only other key; otherwise the remaining fields are JSON-encoded to keep
    compatibility with legacy structured captions.
    """
    data = _load(prompt)
    segments = _parse(data, duration)
    return _validate(segments, duration)


def _load(prompt: str | list | dict):
    if not isinstance(prompt, str):
        return prompt
    text = prompt.strip()
    if not text.startswith(("[", "{")):
        return text
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError("prompt is not valid timeline JSON") from exc


def _parse(data, duration: float | None) -> list[PromptSegment]:
    if isinstance(data, str):
        return [PromptSegment(0.0, duration or 1.0, data)]
    if isinstance(data, dict):
        if "time_range" not in data and not {"start", "end", "prompt"} <= data.keys():
            return [PromptSegment(0.0, duration or 1.0, json.dumps(data, ensure_ascii=False))]
        data = [data]
    if not isinstance(data, list) or not data:
        raise ValueError("prompt timeline must be a non-empty JSON list")

    segments = []
    for index, item in enumerate(data):
        if isinstance(item, dict):
            item = dict(item)
            if {"start", "end", "prompt"} <= item.keys():
                start, end, text = item["start"], item["end"], item["prompt"]
            elif "time_range" in item:
                start, end = item.pop("time_range")
                text = item["prompt"] if set(item) == {"prompt"} else json.dumps(item, ensure_ascii=False)
            else:
                raise ValueError(f"prompt timeline item {index} needs start/end/prompt or time_range")
        elif isinstance(item, (list, tuple)) and len(item) == 3:
            start, end, text = item
        else:
            raise ValueError(f"prompt timeline item {index} has unsupported shape")
        segments.append(PromptSegment(float(start), float(end), str(text)))
    return segments


def _validate(segments: list[PromptSegment], duration: float | None) -> list[PromptSegment]:
    previous_end = None
    for index, segment in enumerate(segments):
        if not math.isfinite(segment.start) or not math.isfinite(segment.end):
            raise ValueError(f"prompt timeline item {index} has non-finite times")
        if segment.start < 0 or segment.end <= segment.start:
            raise ValueError(f"prompt timeline item {index} has invalid range [{segment.start}, {segment.end}]")
        if previous_end is not None and segment.start < previous_end - 1e-6:
            raise ValueError(f"prompt timeline item {index} overlaps the previous segment")
        previous_end = segment.end

    if duration is not None:
        duration = float(duration)
        if duration <= 0:
            raise ValueError("duration must be positive")
        if segments[-1].end < duration:
            tail = segments[-1]
            segments[-1] = PromptSegment(tail.start, duration, tail.prompt)
        segments = [PromptSegment(s.start, min(s.end, duration), s.prompt) for s in segments if s.start < duration]
        if not segments:
            raise ValueError(f"prompt timeline has no segment within {duration}s")
    return segments
