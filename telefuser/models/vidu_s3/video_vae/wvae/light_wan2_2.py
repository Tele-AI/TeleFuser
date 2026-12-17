# Adapted from shengshu-ai/Vidu-S3 @ c03189aacaf4aed85d3cb26ef35ddae150c3086f.
# See telefuser/models/vidu_s3/LICENSE and NOTICE for upstream terms.
import logging

import torch
import torch.nn as nn

from .wan2_2 import CausalConv3d, Decoder3d, Wan2_2_VAE

logger = logging.getLogger(__name__)


class LightWan2_2_VAE(Wan2_2_VAE):
    """Wan2.2 VAE whose decoder is a distilled pruned student (LightVAE).

    Inherits the full-featured wrapper (dist split / tiling / streaming decode)
    from :class:`Wan2_2_VAE`; only the decoder weights differ, so every decode
    entry point works unchanged.
    """

    def __init__(
        self,
        vae_path=None,
        student_ckpt=None,
        pruning_rate: float = 0.5,
        use_ema: bool = True,
        decoder_only: bool = True,
        z_dim: int = 48,
        c_dim: int = 160,
        dec_dim: int = 256,
        dim_mult=[1, 2, 4, 4],
        num_res_blocks: int = 2,
        temperal_downsample=[False, True, True],
        dtype=torch.float,
        **kwargs,
    ):
        kwargs["encoder_only"] = True
        super().__init__(
            z_dim=z_dim,
            c_dim=c_dim,
            vae_path=vae_path,
            dim_mult=dim_mult,
            temperal_downsample=temperal_downsample,
            dtype=dtype,
            **kwargs,
        )
        if student_ckpt is None:
            raise ValueError("LightWan2_2_VAE requires student_ckpt (the distilled decoder checkpoint).")

        self.pruning_rate = float(pruning_rate)
        pruned_dim = max(1, int(round(dec_dim * (1.0 - self.pruning_rate))))

        decoder = Decoder3d(
            pruned_dim,
            z_dim,
            dim_mult,
            num_res_blocks,
            [],
            self.model.temperal_upsample,
            0.0,
        )
        conv2 = CausalConv3d(z_dim, z_dim, 1)
        self.model.decoder = decoder
        self.model.conv2 = conv2

        loaded, total = self._load_student_decoder(student_ckpt, use_ema)
        self.model.decoder = self.model.decoder.to(device=self.device, dtype=self.dtype)
        self.model.conv2 = self.model.conv2.to(device=self.device, dtype=self.dtype)
        # The decode path runs under autocast but NOT no_grad; it relies on the
        # VAE params having requires_grad=False (set for the teacher in
        # `_video_vae`). These freshly-built student modules default to
        # requires_grad=True, which would build an autograd graph whose
        # activations are retained by the streaming causal cache across chunks
        # -> monotonic GPU growth / OOM. Match the teacher: eval + no grad.
        self.model.decoder.eval().requires_grad_(False)
        self.model.conv2.eval().requires_grad_(False)

        logger.info(
            "LightWan2_2_VAE: pruning_rate=%.3f dec_dim=%d->%d, loaded %d/%d decode tensors (%s) from %s",
            self.pruning_rate,
            dec_dim,
            pruned_dim,
            loaded,
            total,
            "EMA" if use_ema else "raw",
            student_ckpt,
        )
        if loaded != total:
            raise RuntimeError(
                f"LightWan2_2_VAE: only loaded {loaded}/{total} student decode tensors from "
                f"{student_ckpt}. Check pruning_rate={self.pruning_rate} matches the checkpoint."
            )

        self.decoder_only = bool(decoder_only)
        if self.decoder_only:
            self.model.encoder = nn.Identity()
            self.model.conv1 = nn.Identity()

    @staticmethod
    def _extract_state_dict(ckpt_path: str) -> dict:
        if ckpt_path.endswith(".safetensors"):
            from safetensors.torch import load_file

            return load_file(ckpt_path)
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        return raw["state_dict"] if isinstance(raw, dict) and "state_dict" in raw else raw

    @torch.no_grad()
    def _load_student_decoder(self, ckpt_path: str, use_ema: bool) -> tuple[int, int]:
        """Load ``decoder.*`` and ``conv2.*`` from the distilled Lightning ckpt.

        Keys in the ckpt are ``ae.student.<name>`` (raw) or, under the EMA
        callback, ``model_ema.<"ae.student."+name with all dots removed>``.
        """
        sd = self._extract_state_dict(ckpt_path)
        loaded, total = 0, 0
        for module, prefix in ((self.model.decoder, "decoder"), (self.model.conv2, "conv2")):
            tgt = module.state_dict()
            new_sd = {}
            for key, ref in tgt.items():
                total += 1
                full = f"ae.student.{prefix}.{key}"
                src = ("model_ema." + full.replace(".", "")) if use_ema else full
                if src in sd and sd[src].shape == ref.shape:
                    new_sd[key] = sd[src]
                    loaded += 1
                else:
                    new_sd[key] = ref
            module.load_state_dict(new_sd, strict=True)
        return loaded, total
