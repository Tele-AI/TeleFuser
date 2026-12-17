# Adapted from shengshu-ai/Vidu-S3 @ c03189aacaf4aed85d3cb26ef35ddae150c3086f.
# See telefuser/models/vidu_s3/LICENSE and NOTICE for upstream terms.
from __future__ import annotations

from ..models.dense_backbone import ViduS3DenseBackbone
from .base import ViduS3BackboneProcessor


class ViduS3AvatarMiniBackbone(ViduS3BackboneProcessor):
    MODEL_CLS = ViduS3DenseBackbone


class ViduS3EditingMiniBackbone(ViduS3BackboneProcessor):
    MODEL_CLS = ViduS3DenseBackbone
