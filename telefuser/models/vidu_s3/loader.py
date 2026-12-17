"""Lazy ModuleManager components; no external engine or subprocess is used."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from telefuser.core.base_model import BaseModel


class ViduS3Component(BaseModel):
    """Defer checkpoint allocation until the owning BaseStage enters its worker."""

    def __init__(self, model_root: str | Path, role: str, task: str, variant: str, gemm_backend: str) -> None:
        super().__init__()
        self.model_root = Path(model_root)
        self.role, self.task, self.variant, self.gemm_backend = role, task, variant, gemm_backend
        self.backend: Any = None

    def materialize(self, device: torch.device, group: Any = None) -> Any:
        if self.backend is not None:
            return self.backend
        root = self.model_root
        if self.role in ("backbone", "refiner"):
            from .transformer import build_vidu_s3_model

            options: dict[str, Any] = {"role": self.role, "device": device, "dtype": "bf16"}
            if self.role == "backbone":
                weight_format = "bf16" if self.gemm_backend == "bf16" else "quantized"
                options.update(
                    path=str(root / f"{self.task}-{self.variant}/backbone/{weight_format}"),
                    variant=self.variant,
                    gemm_backend=self.gemm_backend,
                )
                options["tp_group" if self.variant == "pro" else "cp_group"] = group
            else:
                options.update(
                    path=str(root / f"refiner/{self.task}/quantized"),
                    cp_group=group,
                    # The public refiner export contains packed INT8 weights.
                    gemm_backend="int8",
                )
            backend = build_vidu_s3_model(options, task=self.task)
        elif self.role == "text":
            from .text_encoder import T5GemmaTextEncoder

            backend = T5GemmaTextEncoder(str(root / "local/text_encoder"), device=str(device), dtype="bf16")
        elif self.role in ("video_encoder", "video_decoder"):
            from .video_vae.wvae import WVAEProcessor

            decoder = self.role == "video_decoder"
            backend = WVAEProcessor(
                str(root / "local/video_vae/Wan2.2_VAE.pth"),
                encoder_only=not decoder,
                parallel=group is not None,
                use_light_decoder=decoder,
                decoder_only=False,
                dtype="bf16",
                studentPath=str(root / "lightvae/decoder.safetensors") if decoder else None,
                pruning_rate=0.75 if decoder else None,
                use_ema=True,
            )
            backend.initialize(device=device)
        elif self.role == "audio":
            from .audio_vae import DacAudioVAE

            backend = DacAudioVAE.from_config({"path": str(root / "audio_vae"), "device": str(device), "dtype": "fp32"})
        elif self.role == "speech":
            from .wav2vec import Wav2Vec2Encoder

            backend = Wav2Vec2Encoder(str(root / "local/wav2vec"), device=str(device), dtype="bf16")
        else:
            raise ValueError(f"Unknown Vidu S3 component: {self.role}")
        self.backend = backend
        return backend

    def release(self) -> None:
        backend, self.backend = self.backend, None
        if backend is not None:
            backend.release()
