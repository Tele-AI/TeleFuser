# Adapted from shengshu-ai/Vidu-S3 @ c03189aacaf4aed85d3cb26ef35ddae150c3086f.
# See telefuser/models/vidu_s3/LICENSE and NOTICE for upstream terms.
from __future__ import annotations

import gc
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from .light_wan2_2 import LightWan2_2_VAE
from .wan2_2 import Wan2_2_VAE


def resolve_wvae_torch_dtype(dtype) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        return dtype
    name = str(dtype).lower()
    if name in ("bf16", "bfloat16"):
        return torch.bfloat16
    if name in ("fp16", "float16", "half"):
        return torch.float16
    if name in ("fp32", "float32", "float"):
        return torch.float32
    raise ValueError(f"Unsupported WVAE dtype={dtype!r}; expected fp16/bf16/fp32")


class WVAEProcessor:
    """Multi-rank Wan2.2 VAE: encode, streaming decode, optional LightVAE decoder.

    The ranks form one SP group (the default process group); ``parallel=True``
    makes the VAE all-gather latents/frames across it.
    """

    def __init__(
        self,
        modelPath: str,
        *,
        encoder_only: bool = False,
        parallel: bool = True,
        use_light_decoder: bool = False,
        studentPath: str | None = None,
        pruning_rate: float | None = None,
        use_ema: bool = True,
        decoder_only: bool | None = None,
        dtype=None,
        single_frame_conv2d: bool = False,
    ) -> None:
        self.modelPath = Path(modelPath)
        self.encoder_only = encoder_only
        self.use_light_decoder = use_light_decoder
        self.studentPath = Path(studentPath) if studentPath is not None else None
        self.pruning_rate = pruning_rate
        self.use_ema = use_ema
        self.decoder_only = (not encoder_only) if decoder_only is None else decoder_only
        self.dtype = resolve_wvae_torch_dtype(dtype if dtype is not None else "fp16")
        self.single_frame_conv2d = bool(single_frame_conv2d)
        if self.use_light_decoder:
            if encoder_only:
                raise ValueError("use_light_decoder needs encoder_only=False")
            if self.studentPath is None or self.pruning_rate is None:
                raise ValueError("use_light_decoder needs studentPath and pruning_rate")
        self.model = None
        self.device = None
        self.parallel = parallel
        self._host_px = None

    def _build_model(self, dtype: torch.dtype, dev: torch.device, parallel: bool):
        if self.use_light_decoder:
            return LightWan2_2_VAE(
                vae_path=str(self.modelPath),
                student_ckpt=str(self.studentPath),
                pruning_rate=self.pruning_rate,
                use_ema=self.use_ema,
                decoder_only=self.decoder_only,
                dtype=dtype,
                device=dev,
                parallel=parallel,
                use_2d_split=False,
                use_tiling=True,
                single_frame_conv2d=self.single_frame_conv2d,
            ).to(dev)
        return Wan2_2_VAE(
            vae_path=str(self.modelPath),
            encoder_only=self.encoder_only,
            dtype=dtype,
            device=dev,
            parallel=parallel,
            use_2d_split=False,
            use_tiling=True,
            single_frame_conv2d=self.single_frame_conv2d,
        ).to(dev)

    def initialize(self, dtype=None, *, device: str | torch.device = "cuda:0") -> None:
        if dtype is not None:
            self.dtype = resolve_wvae_torch_dtype(dtype)
        if self.parallel and not dist.is_initialized():
            raise RuntimeError("Parallel VAE requires a process group owned by a TeleFuser worker")
        self.device = str(device)
        self.model = self._build_model(self.dtype, torch.device(self.device), self.parallel)

    def sleep(self) -> None:
        start = time.time()
        self.model.to(torch.device("cpu"))
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        print(f"WVAE sleep: {time.time() - start:.2f}s")

    def resume(self) -> None:
        start = time.time()
        torch.cuda.empty_cache()
        self.model.to(self.device)
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        print(f"WVAE resume: {time.time() - start:.2f}s")

    def encode_only(self, data):
        latent = self.model.encode(data)
        if torch.is_tensor(latent) and latent.ndim == 5:
            return latent.permute(0, 2, 1, 3, 4).contiguous()
        if torch.is_tensor(latent) and latent.ndim == 4:
            return latent.permute(1, 0, 2, 3).contiguous()
        return latent

    @torch.no_grad()
    def encode_single_image(self, image: torch.Tensor) -> torch.Tensor:
        if self.use_light_decoder and self.decoder_only:
            raise RuntimeError("feedback image encoding needs decoder_only=False")
        if image.ndim == 4:
            image = image.unsqueeze(2)
        if image.ndim != 5 or image.shape[:3] != (1, 3, 1):
            raise ValueError("image must be [1,3,H,W] or [1,3,1,H,W]")
        encoder = self.model.model
        previous = getattr(encoder, "_single_image_encode", False)
        encoder._single_image_encode = True
        try:
            return self.encode_only(image)
        finally:
            encoder._single_image_encode = previous
            encoder.clear_encoder_cache()

    def streaming_decode_chunk(self, latent_chunk, repeat_first_frame=False, user_resolution=None):
        target_hw = None
        if user_resolution is not None:
            width, height = (int(v) for v in user_resolution)
            if width <= 0 or height <= 0 or width % 2 or height % 2:
                raise ValueError("user_resolution must be positive even [W, H]")
            target_hw = (height, width)
        frames = self.model.streaming_decode_chunk(latent_chunk.to(self.device), repeat_first_frame=repeat_first_frame)
        if target_hw is not None and frames.shape[-2:] != target_hw:
            frames = F.interpolate(frames, size=target_hw, mode="bilinear", align_corners=False)
        return frames

    def diff_to_uint8_pixels(self, diff, *, out: memoryview | None = None):
        px = 0.5 * (diff + 1)
        px = px.mul(255).add_(0.5).clamp_(0, 255).to(torch.uint8)
        px = px.permute(0, 2, 3, 1).contiguous()
        n = px.numel()
        if self._host_px is None or self._host_px.numel() < n:
            self._host_px = torch.empty(n, dtype=torch.uint8, device="cpu", pin_memory=True)
        self._host_px[:n].copy_(px.view(-1), non_blocking=True)
        torch.cuda.current_stream().synchronize()
        view = np.frombuffer(self._host_px.numpy(), dtype=np.uint8)[:n]
        if out is not None:
            out[:] = view
            return None
        return torch.from_numpy(view.reshape(tuple(px.shape))).clone().numpy()

    def streaming_decode_finish(self) -> None:
        self.model.streaming_decode_finish()
        if self._host_px is not None:
            torch.cuda.current_stream().synchronize()
            self._host_px = None

    def release(self) -> None:
        torch.cuda.synchronize()
        del self.model
        self.model = None
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
