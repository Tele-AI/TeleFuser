# Adapted from shengshu-ai/Vidu-S3 @ c03189aacaf4aed85d3cb26ef35ddae150c3086f.
# See telefuser/models/vidu_s3/LICENSE and NOTICE for upstream terms.
from __future__ import annotations

from .backbone.dense import ViduS3AvatarMiniBackbone, ViduS3EditingMiniBackbone
from .backbone.moe import ViduS3AvatarProBackbone, ViduS3EditingProBackbone
from .models.dense_backbone import ViduS3DenseBackbone
from .models.dense_refiner import ViduS3DenseRefiner
from .models.moe_backbone import ViduS3MoEBackbone
from .refiner.dense import ViduS3AvatarRefiner, ViduS3EditingRefiner

TASKS = ("avatar", "editing")
BACKBONES = {
    ("pro", "avatar"): ViduS3AvatarProBackbone,
    ("pro", "editing"): ViduS3EditingProBackbone,
    ("mini", "avatar"): ViduS3AvatarMiniBackbone,
    ("mini", "editing"): ViduS3EditingMiniBackbone,
}
REFINERS = {"avatar": ViduS3AvatarRefiner, "editing": ViduS3EditingRefiner}
MODELS = {"pro": ViduS3MoEBackbone, "mini": ViduS3DenseBackbone}


def build_vidu_s3_processor(config: dict, task: str = "avatar"):
    if task not in TASKS:
        raise ValueError(f"unknown task: {task!r}")
    role = config.get("role", "backbone")
    if role == "refiner":
        if "variant" in config:
            raise ValueError("refiner does not take a variant")
        return REFINERS[task].from_config(config, task=task)
    if role != "backbone":
        raise ValueError(f"unknown role: {role!r}")
    variant = config.get("variant", "pro")
    processor = BACKBONES.get((variant, task))
    if processor is None:
        raise ValueError(f"unknown backbone variant: {variant!r}")
    return processor.from_config(config, task=task)


def build_vidu_s3_model(config: dict, task: str = "avatar"):
    if task not in TASKS:
        raise ValueError(f"unknown task: {task!r}")
    role = config.get("role", "backbone")
    if role == "refiner":
        if "variant" in config:
            raise ValueError("refiner does not take a variant")
        return ViduS3DenseRefiner.from_config(config, task=task)
    if role != "backbone":
        raise ValueError(f"unknown role: {role!r}")
    variant = config.get("variant", "pro")
    model = MODELS.get(variant)
    if model is None:
        raise ValueError(f"unknown backbone variant: {variant!r}")
    return model.from_config(config, task=task)
