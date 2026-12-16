# Adapted from shengshu-ai/Vidu-S3 @ c03189aacaf4aed85d3cb26ef35ddae150c3086f.
# See telefuser/models/vidu_s3/LICENSE and NOTICE for upstream terms.
from __future__ import annotations

from dataclasses import replace

from torch import Tensor

from ..base import ViduS3AvatarBackboneRequest


class ViduS3BackboneProcessor:
    MODEL_CLS = None

    def __init__(self, config: dict, task: str = "avatar") -> None:
        self.task = task
        self.config = dict(config)
        self.model = self.MODEL_CLS.from_config(config, task=task)
        self.references: list[tuple[str, Tensor]] = []

    @classmethod
    def from_config(cls, config: dict, task: str = "avatar"):
        return cls(config, task)

    def request_with_mode(self, request, mode: str):
        changes = {"mode": mode}
        if isinstance(request, ViduS3AvatarBackboneRequest):
            changes["references"] = tuple(latent for _, latent in self.references)
        return replace(request, **changes)

    def prefill(self, request):
        self.model.reset()
        return self.model.infer(self.request_with_mode(request, "prefill"))

    def decode(self, request):
        return self.model.infer(self.request_with_mode(request, "decode"))

    def append_reference(self, ref_id: str, ref_latent: Tensor) -> None:
        self.references.append((ref_id, ref_latent))

    def pop_reference(self, ref_id: str) -> Tensor:
        for index, (existing, latent) in enumerate(self.references):
            if existing == ref_id:
                return self.references.pop(index)[1]
        raise KeyError(ref_id)

    def replace_references(self, references: list[tuple[str, Tensor]]) -> None:
        self.references = list(references)

    def clear_cache(self) -> None:
        self.references.clear()
        self.model.reset()

    def release(self) -> None:
        self.model.release()
