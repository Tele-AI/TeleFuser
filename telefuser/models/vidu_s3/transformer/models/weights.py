# Adapted from shengshu-ai/Vidu-S3 @ c03189aacaf4aed85d3cb26ef35ddae150c3086f.
# See telefuser/models/vidu_s3/LICENSE and NOTICE for upstream terms.
"""Load final tensors from a safetensors file or a standard HF shard index."""

from __future__ import annotations

import json
from collections.abc import Collection
from pathlib import Path

from huggingface_hub import snapshot_download
from safetensors import safe_open
from torch import nn


def resolve_checkpoint(path: str | Path, subfolder: str | None = None) -> tuple[dict, Path]:
    root = Path(path).expanduser()
    folder = Path(subfolder or "")
    if folder.is_absolute() or ".." in folder.parts:
        raise ValueError("subfolder must be relative to the model directory")
    if root.is_file():
        if subfolder:
            raise ValueError("subfolder cannot be used with a checkpoint file")
        checkpoint = root
    else:
        if not root.is_dir():
            if (
                isinstance(path, Path)
                or root.is_absolute()
                or str(path).startswith(".")
                or root.suffix in (".json", ".safetensors")
            ):
                raise FileNotFoundError(root)
            root = Path(
                snapshot_download(
                    repo_id=str(path),
                    allow_patterns=[
                        (folder / name).as_posix()
                        for name in (
                            "config.json",
                            "export_manifest.json",
                            "model*.safetensors",
                            "model.safetensors.index.json",
                        )
                    ],
                )
            )
        directory = root / folder
        index = directory / "model.safetensors.index.json"
        checkpoint = index if index.is_file() else directory / "model.safetensors"
    # Do not resolve Hub symlinks: config.json is beside the link, not the blob.
    config_path = checkpoint.with_name("config.json")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Expected a JSON object in {config_path}")
    return config, checkpoint


def load_weights(
    model: nn.Module, path: Path, *, tp_rank: int = 0, tp_size: int = 1, unused_checkpoint_keys: Collection[str] = ()
) -> None:
    """Read shared tensors or this rank's leading-axis slice; never quantize or repack."""
    expected = model.state_dict()
    rank_keys = set()
    for prefix, module in model.named_modules():
        partition = getattr(module, "tp_partition", None)
        if partition is not None:
            rank_keys.update(
                f"{prefix}.{name}"
                for name in module.state_dict()
                if not (partition == "column" and name == "inv_smooth")
            )
    if path.name.endswith(".safetensors.index.json"):
        weight_map = json.loads(path.read_text(encoding="utf-8"))["weight_map"]
        shards = {}
        for name, filename in weight_map.items():
            if Path(filename).name != filename:
                raise ValueError(f"Invalid shard filename: {filename!r}")
            shards.setdefault(path.parent / filename, []).append(name)
    else:
        shards = {path: None}
    state = {}
    for filename, names in shards.items():
        with safe_open(str(filename), framework="pt", device="cpu") as source:
            if names is not None and set(source.keys()) != set(names):
                raise ValueError(f"{filename}: shard keys do not match the HF index")
            for name in source.keys() if names is None else names:
                if name not in expected:
                    if name in unused_checkpoint_keys:
                        continue
                    raise ValueError(f"Unexpected weight: {name}")
                target = expected[name]
                view = source.get_slice(name)
                shape = tuple(view.get_shape())
                stored_shape = (tp_size, *target.shape) if name in rank_keys else tuple(target.shape)
                if shape != stored_shape:
                    raise ValueError(f"{name}: expected stored shape {stored_shape}, got {shape}")
                if name in rank_keys:
                    value = view[tp_rank]
                else:
                    value = source.get_tensor(name)
                if value.dtype != target.dtype:
                    raise ValueError(f"{name}: expected {target.dtype}, got {value.dtype}")
                state[name] = value
    model.load_state_dict(state, strict=True, assign=True)
