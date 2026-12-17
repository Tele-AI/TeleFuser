# Adapted from shengshu-ai/Vidu-S3 @ c03189aacaf4aed85d3cb26ef35ddae150c3086f.
# See telefuser/models/vidu_s3/LICENSE and NOTICE for upstream terms.
from .backbone.dense import ViduS3AvatarMiniBackbone, ViduS3EditingMiniBackbone
from .backbone.moe import ViduS3AvatarProBackbone, ViduS3EditingProBackbone
from .base import (
    ViduS3AvatarBackboneRequest,
    ViduS3AvatarRefinerRequest,
    ViduS3BackboneOutput,
    ViduS3EditingBackboneRequest,
    ViduS3EditingRefinerRequest,
    ViduS3RefinerOutput,
)
from .factory import build_vidu_s3_model, build_vidu_s3_processor
from .models.dense_backbone import ViduS3DenseBackbone
from .models.dense_refiner import ViduS3DenseRefiner
from .models.moe_backbone import ViduS3MoEBackbone
from .refiner.dense import ViduS3AvatarRefiner, ViduS3EditingRefiner

__all__ = [
    "ViduS3AvatarBackboneRequest",
    "ViduS3AvatarMiniBackbone",
    "ViduS3AvatarProBackbone",
    "ViduS3AvatarRefiner",
    "ViduS3AvatarRefinerRequest",
    "ViduS3BackboneOutput",
    "ViduS3DenseBackbone",
    "ViduS3DenseRefiner",
    "ViduS3EditingBackboneRequest",
    "ViduS3EditingMiniBackbone",
    "ViduS3EditingProBackbone",
    "ViduS3EditingRefiner",
    "ViduS3EditingRefinerRequest",
    "ViduS3MoEBackbone",
    "ViduS3RefinerOutput",
    "build_vidu_s3_model",
    "build_vidu_s3_processor",
]
