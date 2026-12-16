# Adapted from shengshu-ai/Vidu-S3 @ c03189aacaf4aed85d3cb26ef35ddae150c3086f.
# See telefuser/models/vidu_s3/LICENSE and NOTICE for upstream terms.
from __future__ import annotations


class ViduS3RefinerProcessor:
    MODEL_CLS = None

    def __init__(self, config: dict, task: str = "avatar") -> None:
        self.task = task
        self.config = dict(config)
        self.model = self.MODEL_CLS.from_config(config, task=task)

    @classmethod
    def from_config(cls, config: dict, task: str = "avatar"):
        return cls(config, task)

    def prefill_refine(self, request):
        self.model.reset()
        return self.model.infer(request)

    def refine_chunk(self, request):
        return self.model.infer(request)

    def clear_cache(self) -> None:
        self.model.reset()

    def release(self) -> None:
        self.model.release()
