# Adapted from shengshu-ai/Vidu-S3 @ c03189aacaf4aed85d3cb26ef35ddae150c3086f.
# See telefuser/models/vidu_s3/LICENSE and NOTICE for upstream terms.
from __future__ import annotations

from ..models.dense_refiner import ViduS3DenseRefiner
from .base import ViduS3RefinerProcessor


class ViduS3AvatarRefiner(ViduS3RefinerProcessor):
    MODEL_CLS = ViduS3DenseRefiner


class ViduS3EditingRefiner(ViduS3RefinerProcessor):
    MODEL_CLS = ViduS3DenseRefiner
