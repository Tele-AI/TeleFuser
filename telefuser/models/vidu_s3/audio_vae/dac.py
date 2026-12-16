# Adapted from shengshu-ai/Vidu-S3 @ c03189aacaf4aed85d3cb26ef35ddae150c3086f.
# See telefuser/models/vidu_s3/LICENSE and NOTICE for upstream terms.
# Portions of this implementation are adapted from Descript Audio Codec (DAC).
# Copyright (c) 2023-present, Descript. See LICENSE.DAC-MIT.
# See LICENSE and NOTICE for licensing and model-weight provenance.

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def _snake(x: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    shape = x.shape
    x = x.reshape(shape[0], shape[1], -1)
    x = x + (alpha + 1e-9).reciprocal() * torch.sin(alpha * x).pow(2)
    return x.reshape(shape)


class Snake1d(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _snake(x, self.alpha)


def _conv(*args, **kwargs) -> nn.Conv1d:
    # Checkpoint stores weight_g / weight_v, so these layers need legacy weight_norm.
    return nn.utils.weight_norm(nn.Conv1d(*args, **kwargs))


def _conv_t(*args, **kwargs) -> nn.ConvTranspose1d:
    return nn.utils.weight_norm(nn.ConvTranspose1d(*args, **kwargs))


class ResidualUnit(nn.Module):
    def __init__(self, dim: int, dilation: int = 1):
        super().__init__()
        pad = ((7 - 1) * dilation) // 2
        self.block = nn.Sequential(
            Snake1d(dim),
            _conv(dim, dim, kernel_size=7, dilation=dilation, padding=pad),
            Snake1d(dim),
            _conv(dim, dim, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.block(x)
        pad = (x.shape[-1] - y.shape[-1]) // 2
        if pad > 0:
            x = x[..., pad:-pad]
        return x + y


class EncoderBlock(nn.Module):
    def __init__(self, dim: int, stride: int):
        super().__init__()
        self.block = nn.Sequential(
            ResidualUnit(dim // 2, dilation=1),
            ResidualUnit(dim // 2, dilation=3),
            ResidualUnit(dim // 2, dilation=9),
            Snake1d(dim // 2),
            _conv(
                dim // 2,
                dim,
                kernel_size=2 * stride,
                stride=stride,
                padding=math.ceil(stride / 2),
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Encoder(nn.Module):
    def __init__(self, d_model: int, strides: list[int], d_latent: int):
        super().__init__()
        block = [_conv(1, d_model, kernel_size=7, padding=3)]
        for stride in strides:
            d_model *= 2
            block.append(EncoderBlock(d_model, stride))
        block += [Snake1d(d_model), _conv(d_model, d_latent, kernel_size=3, padding=1)]
        self.block = nn.Sequential(*block)
        self.enc_dim = d_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DecoderBlock(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, stride: int):
        super().__init__()
        self.block = nn.Sequential(
            Snake1d(input_dim),
            _conv_t(
                input_dim,
                output_dim,
                kernel_size=2 * stride,
                stride=stride,
                padding=math.ceil(stride / 2),
            ),
            ResidualUnit(output_dim, dilation=1),
            ResidualUnit(output_dim, dilation=3),
            ResidualUnit(output_dim, dilation=9),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Decoder(nn.Module):
    def __init__(self, input_channel: int, channels: int, rates: list[int], d_out: int):
        super().__init__()
        layers = [_conv(input_channel, channels, kernel_size=7, padding=3)]
        for i, stride in enumerate(rates):
            layers.append(DecoderBlock(channels // 2**i, channels // 2 ** (i + 1), stride))
        layers += [
            Snake1d(channels // 2 ** len(rates)),
            _conv(channels // 2 ** len(rates), d_out, kernel_size=7, padding=3),
            nn.Tanh(),
        ]
        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class DACEncoderWrapper(nn.Module):
    def __init__(
        self,
        in_channels: int = 2,
        latent_dim: int = 128,
        d_model: int = 128,
        strides: list[int] = (4, 5, 6, 8),
    ):
        super().__init__()
        encoder_out_dim = d_model * 2 ** len(strides)
        self.encoder = Encoder(d_model=d_model, strides=list(strides), d_latent=encoder_out_dim)
        if in_channels != 1:
            # The first conv was exported with parametrized weight_norm.
            self.encoder.block[0] = nn.utils.parametrizations.weight_norm(
                nn.Conv1d(in_channels, d_model, kernel_size=7, padding=3)
            )
        self.proj_out = nn.Conv1d(self.encoder.enc_dim, latent_dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj_out(self.encoder(x))


class DACDecoderWrapper(nn.Module):
    def __init__(
        self,
        latent_dim: int = 64,
        out_channels: int = 2,
        channels: int = 1536,
        rates: list[int] = (8, 6, 5, 4),
    ):
        super().__init__()
        self.decoder = Decoder(
            input_channel=latent_dim,
            channels=channels,
            rates=list(rates),
            d_out=out_channels,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(x)


class DacAudioVAE(nn.Module):
    """48 kHz DAC audio VAE for avatar audio conditioning.

    ``encode``: waveform ``[C, L]`` / ``[B, C, L]`` -> normalized latents
    ``[B, 64, L / 960]``. ``decode`` reverses both the projection and the
    latent normalization. The caller owns padding and chunking; like the
    reference implementation, this class does not pad its input.
    """

    def __init__(
        self,
        path: str,
        device: str | int | list[int] = "cuda",
        dtype: str | torch.dtype = "fp32",
        subfolder: str | None = None,
    ) -> None:
        super().__init__()
        if isinstance(device, (list, tuple)):
            device = device[0]
        self.device = torch.device("cuda", device) if isinstance(device, int) else torch.device(device)
        self.dtype = _DTYPES[dtype.lower()] if isinstance(dtype, str) else dtype

        config_path, weights_path = _resolve_assets(path, subfolder)
        config = json.loads(config_path.read_text(encoding="utf-8"))
        self.sample_rate = int(config.get("sample_rate", 48000))
        self.downsampling_ratio = int(config.get("downsampling_ratio", 960))
        self.io_channels = int(config.get("io_channels", 2))
        self.latent_dim = int(config.get("latent_dim", 64))
        self.norm_latents = bool(config.get("norm_latents", False))

        self.encoder = DACEncoderWrapper(**config["encoder"])
        self.decoder = DACDecoderWrapper(**config["decoder"])
        self.load_state_dict(load_file(str(weights_path)), strict=True)

        if self.norm_latents:
            mean, var = config.get("latents_mean"), config.get("latents_var")
            if not mean or not var:
                raise ValueError("norm_latents requires latents_mean and latents_var")
            self.register_buffer("latents_mean", torch.tensor(mean, dtype=torch.float32), persistent=False)
            self.register_buffer("latents_std", torch.tensor(var, dtype=torch.float32).sqrt(), persistent=False)

        self.to(self.device, self.dtype)
        self.eval().requires_grad_(False)

    @classmethod
    def from_config(cls, config: dict) -> DacAudioVAE:
        config = dict(config)
        path = config.pop("path")
        return cls(path, **config)

    @torch.inference_mode()
    def encode(self, audio: torch.Tensor) -> torch.Tensor:
        if audio.ndim == 2:
            audio = audio.unsqueeze(0)
        if audio.ndim != 3:
            raise ValueError(f"audio must be [C, L] or [B, C, L], got {tuple(audio.shape)}")
        if audio.shape[1] != self.io_channels:
            raise ValueError(f"audio must have {self.io_channels} channels, got {audio.shape[1]}")
        latents = self.encoder(audio.to(self.device, self.dtype)).chunk(2, dim=1)[0]
        if self.norm_latents:
            latents = (latents - self.latents_mean.view(1, -1, 1)) / self.latents_std.view(1, -1, 1)
        return latents

    @torch.inference_mode()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        if latents.ndim == 2:
            latents = latents.unsqueeze(0)
        if latents.ndim != 3:
            raise ValueError(f"latents must be [64, T] or [B, 64, T], got {tuple(latents.shape)}")
        latents = latents.to(self.device, self.dtype)
        if self.norm_latents:
            latents = latents * self.latents_std.view(1, -1, 1) + self.latents_mean.view(1, -1, 1)
        return self.decoder(latents)

    def release(self) -> None:
        self.encoder = None
        self.decoder = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _resolve_assets(path: str, subfolder: str | None) -> tuple[Path, Path]:
    candidate = Path(path).expanduser()
    if candidate.is_file():
        return candidate.parent / "config.json", candidate
    if candidate.is_dir():
        config_path = candidate / "config.json"
        weights_path = candidate / "model.safetensors"
        if not weights_path.is_file():
            raise FileNotFoundError(f"audio VAE checkpoint not found under {candidate}")
        return config_path, weights_path
    kwargs = {"subfolder": subfolder} if subfolder else {}
    return (
        Path(hf_hub_download(str(path), "config.json", **kwargs)),
        Path(hf_hub_download(str(path), "model.safetensors", **kwargs)),
    )
