# Adapted from shengshu-ai/Vidu-S3 @ c03189aacaf4aed85d3cb26ef35ddae150c3086f.
# See telefuser/models/vidu_s3/LICENSE and NOTICE for upstream terms.
# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
# Adapted from https://github.com/Wan-Video/Wan2.2/blob/main/wan/modules/vae2_2.py
# Licensed under Apache-2.0; see ../LICENSE.Apache-2.0 and ../NOTICE.
# Modified by Shengshu Vidu S team for safetensors loading, distributed/tiled
# processing, streaming VAE processing and inference optimizations.
import logging
import zipfile
from contextlib import nullcontext
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from safetensors import safe_open
from safetensors.torch import load_file

from .base import BaseVaeModule

CACHE_T = 2
# Maximum per-rank area including the halo before switching to tiled encoding.
_IMAGE_CHUNK_MAX_PIXELS = 1376 * 224


@dataclass
class DecoderOutput:
    sample: torch.Tensor
    posterior: torch.Tensor | None = None


class CausalConv3d(nn.Conv3d):
    """
    Causal 3d convolusion.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._padding = (
            self.padding[2],
            self.padding[2],
            self.padding[1],
            self.padding[1],
            2 * self.padding[0],
            0,
        )
        self.padding = (0, 0, 0)

    def forward(self, x, cache_x=None):
        if (
            getattr(self, "_single_image_conv2d", False)
            and cache_x is None
            and x.shape[2] == 1
            and self.stride[0] == self.dilation[0] == 1
            and self._padding[4] == self.kernel_size[0] - 1
        ):
            # The earlier temporal kernel planes multiply only causal zero padding.
            return F.conv2d(
                x[:, :, 0],
                self.weight[:, :, -1],
                self.bias,
                self.stride[1:],
                (self._padding[2], self._padding[0]),
                self.dilation[1:],
                self.groups,
            ).unsqueeze(2)
        padding = list(self._padding)
        if cache_x is not None and self._padding[4] > 0:
            cache_x = cache_x.to(x.device)
            x = torch.cat([cache_x, x], dim=2)
            padding[4] -= cache_x.shape[2]
        x = F.pad(x, padding)

        return super().forward(x)


class RMS_norm(nn.Module):
    def __init__(self, dim, channel_first=True, images=True, bias=False):
        super().__init__()
        broadcastable_dims = (1, 1, 1) if not images else (1, 1)
        shape = (dim, *broadcastable_dims) if channel_first else (dim,)

        self.channel_first = channel_first
        self.scale = dim**0.5
        self.gamma = nn.Parameter(torch.ones(shape))
        self.bias = nn.Parameter(torch.zeros(shape)) if bias else 0.0

    def forward(self, x):
        return F.normalize(x, dim=(1 if self.channel_first else -1)) * self.scale * self.gamma + self.bias


class Upsample(nn.Upsample):
    def forward(self, x):
        """
        Fix bfloat16 support for nearest neighbor interpolation.
        """
        return super().forward(x.float()).type_as(x)


class Resample(nn.Module):
    def __init__(self, dim, mode):
        assert mode in (
            "none",
            "upsample2d",
            "upsample3d",
            "downsample2d",
            "downsample3d",
        )
        super().__init__()
        self.dim = dim
        self.mode = mode

        if mode == "upsample2d":
            self.resample = nn.Sequential(
                Upsample(scale_factor=(2.0, 2.0), mode="nearest-exact"),
                nn.Conv2d(dim, dim, 3, padding=1),
            )
        elif mode == "upsample3d":
            self.resample = nn.Sequential(
                Upsample(scale_factor=(2.0, 2.0), mode="nearest-exact"),
                nn.Conv2d(dim, dim, 3, padding=1),
            )
            self.time_conv = CausalConv3d(dim, dim * 2, (3, 1, 1), padding=(1, 0, 0))
        elif mode == "downsample2d":
            self.resample = nn.Sequential(nn.ZeroPad2d((0, 1, 0, 1)), nn.Conv2d(dim, dim, 3, stride=(2, 2)))
        elif mode == "downsample3d":
            self.resample = nn.Sequential(nn.ZeroPad2d((0, 1, 0, 1)), nn.Conv2d(dim, dim, 3, stride=(2, 2)))
            self.time_conv = CausalConv3d(dim, dim, (3, 1, 1), stride=(2, 1, 1), padding=(0, 0, 0))
        else:
            self.resample = nn.Identity()

    def forward(self, x, feat_cache=None, feat_idx=[0]):
        b, c, t, h, w = x.size()
        if self.mode == "upsample3d":
            if feat_cache is not None:
                idx = feat_idx[0]
                if feat_cache[idx] is None:
                    feat_cache[idx] = "Rep"
                    feat_idx[0] += 1
                else:
                    cache_x = x[:, :, -CACHE_T:, :, :].clone()
                    if cache_x.shape[2] < 2 and feat_cache[idx] is not None and feat_cache[idx] != "Rep":
                        cache_x = torch.cat(
                            [
                                feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device),
                                cache_x,
                            ],
                            dim=2,
                        )
                    if cache_x.shape[2] < 2 and feat_cache[idx] is not None and feat_cache[idx] == "Rep":
                        cache_x = torch.cat(
                            [torch.zeros_like(cache_x).to(cache_x.device), cache_x],
                            dim=2,
                        )
                    if feat_cache[idx] == "Rep":
                        x = self.time_conv(x)
                    else:
                        x = self.time_conv(x, feat_cache[idx])
                    feat_cache[idx] = cache_x
                    feat_idx[0] += 1
                    x = x.reshape(b, 2, c, t, h, w)
                    x = torch.stack((x[:, 0, :, :, :, :], x[:, 1, :, :, :, :]), 3)
                    x = x.reshape(b, c, t * 2, h, w)
        t = x.shape[2]
        x = rearrange(x, "b c t h w -> (b t) c h w")
        x = self.resample(x)
        x = rearrange(x, "(b t) c h w -> b c t h w", t=t)

        if self.mode == "downsample3d":
            if feat_cache is not None:
                idx = feat_idx[0]
                if feat_cache[idx] is None:
                    feat_cache[idx] = x.clone()
                    feat_idx[0] += 1
                else:
                    cache_x = x[:, :, -1:, :, :].clone()
                    x = self.time_conv(torch.cat([feat_cache[idx][:, :, -1:, :, :], x], 2))
                    feat_cache[idx] = cache_x
                    feat_idx[0] += 1
        return x

    def init_weight(self, conv):
        conv_weight = conv.weight.detach().clone()
        nn.init.zeros_(conv_weight)
        c1, c2, t, h, w = conv_weight.size()
        one_matrix = torch.eye(c1, c2)
        init_matrix = one_matrix
        nn.init.zeros_(conv_weight)
        conv_weight.data[:, :, 1, 0, 0] = init_matrix
        conv.weight = nn.Parameter(conv_weight)
        nn.init.zeros_(conv.bias.data)

    def init_weight2(self, conv):
        conv_weight = conv.weight.data.detach().clone()
        nn.init.zeros_(conv_weight)
        c1, c2, t, h, w = conv_weight.size()
        init_matrix = torch.eye(c1 // 2, c2)
        conv_weight[: c1 // 2, :, -1, 0, 0] = init_matrix
        conv_weight[c1 // 2 :, :, -1, 0, 0] = init_matrix
        conv.weight = nn.Parameter(conv_weight)
        nn.init.zeros_(conv.bias.data)


class ResidualBlock(nn.Module):
    def __init__(self, in_dim, out_dim, dropout=0.0):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim

        self.residual = nn.Sequential(
            RMS_norm(in_dim, images=False),
            nn.SiLU(),
            CausalConv3d(in_dim, out_dim, 3, padding=1),
            RMS_norm(out_dim, images=False),
            nn.SiLU(),
            nn.Dropout(dropout),
            CausalConv3d(out_dim, out_dim, 3, padding=1),
        )
        self.shortcut = CausalConv3d(in_dim, out_dim, 1) if in_dim != out_dim else nn.Identity()

    def forward(self, x, feat_cache=None, feat_idx=[0]):
        h = self.shortcut(x)
        for layer in self.residual:
            if isinstance(layer, CausalConv3d) and feat_cache is not None:
                idx = feat_idx[0]
                cache_x = x[:, :, -CACHE_T:, :, :].clone()
                if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                    cache_x = torch.cat(
                        [
                            feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device),
                            cache_x,
                        ],
                        dim=2,
                    )
                x = layer(x, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
            else:
                x = layer(x)
        return x + h


class AttentionBlock(nn.Module):
    """
    Causal self-attention with a single head.
    """

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

        self.norm = RMS_norm(dim)
        self.to_qkv = nn.Conv2d(dim, dim * 3, 1)
        self.proj = nn.Conv2d(dim, dim, 1)

        nn.init.zeros_(self.proj.weight)

    def forward(self, x):
        identity = x
        b, c, t, h, w = x.size()
        x = rearrange(x, "b c t h w -> (b t) c h w")
        x = self.norm(x)
        q, k, v = self.to_qkv(x).reshape(b * t, 1, c * 3, -1).permute(0, 1, 3, 2).contiguous().chunk(3, dim=-1)

        try:
            x = F.scaled_dot_product_attention(q, k, v)
        except RuntimeError:
            with torch.nn.attention.sdpa_kernel(backends=[torch.nn.attention.SDPBackend.MATH], set_priority=False):
                x = F.scaled_dot_product_attention(q, k, v)
        x = x.squeeze(1).permute(0, 2, 1).reshape(b * t, c, h, w)

        x = self.proj(x)
        x = rearrange(x, "(b t) c h w-> b c t h w", t=t)
        return x + identity


def patchify(x: torch.Tensor, patch_size: int) -> torch.Tensor:
    if patch_size == 1:
        return x

    if x.dim() == 4:
        x = rearrange(x, "b c (h q) (w r) -> b (c r q) h w", q=patch_size, r=patch_size)
    elif x.dim() == 5:
        x = rearrange(
            x,
            "b c f (h q) (w r) -> b (c r q) f h w",
            q=patch_size,
            r=patch_size,
        )
    else:
        raise ValueError(f"Invalid input shape: {x.shape}")

    return x


def unpatchify(x: torch.Tensor, patch_size: int) -> torch.Tensor:
    if patch_size == 1:
        return x

    if x.dim() == 4:
        x = rearrange(x, "b (c r q) h w -> b c (h q) (w r)", q=patch_size, r=patch_size)
    elif x.dim() == 5:
        x = rearrange(
            x,
            "b (c r q) f h w -> b c f (h q) (w r)",
            q=patch_size,
            r=patch_size,
        )
    return x


class AvgDown3D(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        factor_t,
        factor_s=1,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = self.factor_t * self.factor_s * self.factor_s

        assert in_channels * self.factor % out_channels == 0
        self.group_size = in_channels * self.factor // out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pad_t = (self.factor_t - x.shape[2] % self.factor_t) % self.factor_t
        pad = (0, 0, 0, 0, pad_t, 0)
        x = F.pad(x, pad)
        B, C, T, H, W = x.shape
        x = x.view(
            B,
            C,
            T // self.factor_t,
            self.factor_t,
            H // self.factor_s,
            self.factor_s,
            W // self.factor_s,
            self.factor_s,
        )
        x = x.permute(0, 1, 3, 5, 7, 2, 4, 6).contiguous()
        x = x.view(
            B,
            C * self.factor,
            T // self.factor_t,
            H // self.factor_s,
            W // self.factor_s,
        )
        x = x.view(
            B,
            self.out_channels,
            self.group_size,
            T // self.factor_t,
            H // self.factor_s,
            W // self.factor_s,
        )
        x = x.mean(dim=2)
        return x


class DupUp3D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        factor_t,
        factor_s=1,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = self.factor_t * self.factor_s * self.factor_s

        assert out_channels * self.factor % in_channels == 0
        self.repeats = out_channels * self.factor // in_channels

    def forward(self, x: torch.Tensor, first_chunk=False) -> torch.Tensor:
        x = x.repeat_interleave(self.repeats, dim=1)
        x = x.view(
            x.size(0),
            self.out_channels,
            self.factor_t,
            self.factor_s,
            self.factor_s,
            x.size(2),
            x.size(3),
            x.size(4),
        )
        x = x.permute(0, 1, 5, 2, 6, 3, 7, 4).contiguous()
        x = x.view(
            x.size(0),
            self.out_channels,
            x.size(2) * self.factor_t,
            x.size(4) * self.factor_s,
            x.size(6) * self.factor_s,
        )
        if first_chunk:
            x = x[:, :, self.factor_t - 1 :, :, :]
        return x


class Down_ResidualBlock(nn.Module):
    def __init__(self, in_dim, out_dim, dropout, mult, temperal_downsample=False, down_flag=False):
        super().__init__()

        self.avg_shortcut = AvgDown3D(
            in_dim,
            out_dim,
            factor_t=2 if temperal_downsample else 1,
            factor_s=2 if down_flag else 1,
        )

        downsamples = []
        for _ in range(mult):
            downsamples.append(ResidualBlock(in_dim, out_dim, dropout))
            in_dim = out_dim

        if down_flag:
            mode = "downsample3d" if temperal_downsample else "downsample2d"
            downsamples.append(Resample(out_dim, mode=mode))

        self.downsamples = nn.Sequential(*downsamples)

    def forward(self, x, feat_cache=None, feat_idx=[0]):
        x_copy = x.clone()
        for module in self.downsamples:
            x = module(x, feat_cache, feat_idx)

        return x + self.avg_shortcut(x_copy)


class Up_ResidualBlock(nn.Module):
    def __init__(self, in_dim, out_dim, dropout, mult, temperal_upsample=False, up_flag=False):
        super().__init__()
        if up_flag:
            self.avg_shortcut = DupUp3D(
                in_dim,
                out_dim,
                factor_t=2 if temperal_upsample else 1,
                factor_s=2 if up_flag else 1,
            )
        else:
            self.avg_shortcut = None

        upsamples = []
        for _ in range(mult):
            upsamples.append(ResidualBlock(in_dim, out_dim, dropout))
            in_dim = out_dim

        if up_flag:
            mode = "upsample3d" if temperal_upsample else "upsample2d"
            upsamples.append(Resample(out_dim, mode=mode))

        self.upsamples = nn.Sequential(*upsamples)

    def forward(self, x, feat_cache=None, feat_idx=[0], first_chunk=False):
        x_main = x.clone()
        for module in self.upsamples:
            x_main = module(x_main, feat_cache, feat_idx)
        if self.avg_shortcut is not None:
            x_shortcut = self.avg_shortcut(x, first_chunk)
            return x_main + x_shortcut
        else:
            return x_main


class Encoder3d(nn.Module):
    def __init__(
        self,
        dim=128,
        z_dim=4,
        dim_mult=[1, 2, 4, 4],
        num_res_blocks=2,
        attn_scales=[],
        temperal_downsample=[True, True, False],
        dropout=0.0,
    ):
        super().__init__()
        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = dim_mult
        self.num_res_blocks = num_res_blocks
        self.attn_scales = attn_scales
        self.temperal_downsample = temperal_downsample

        dims = [dim * u for u in [1] + dim_mult]
        scale = 1.0

        self.conv1 = CausalConv3d(12, dims[0], 3, padding=1)

        downsamples = []
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            t_down_flag = temperal_downsample[i] if i < len(temperal_downsample) else False
            downsamples.append(
                Down_ResidualBlock(
                    in_dim=in_dim,
                    out_dim=out_dim,
                    dropout=dropout,
                    mult=num_res_blocks,
                    temperal_downsample=t_down_flag,
                    down_flag=i != len(dim_mult) - 1,
                )
            )
            scale /= 2.0
        self.downsamples = nn.Sequential(*downsamples)

        self.middle = nn.Sequential(
            ResidualBlock(out_dim, out_dim, dropout),
            AttentionBlock(out_dim),
            ResidualBlock(out_dim, out_dim, dropout),
        )

        self.head = nn.Sequential(
            RMS_norm(out_dim, images=False),
            nn.SiLU(),
            CausalConv3d(out_dim, z_dim, 3, padding=1),
        )

    def forward(self, x, feat_cache=None, feat_idx=[0]):
        if feat_cache is not None:
            idx = feat_idx[0]
            cache_x = x[:, :, -CACHE_T:, :, :].clone()
            if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                cache_x = torch.cat(
                    [
                        feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device),
                        cache_x,
                    ],
                    dim=2,
                )
            x = self.conv1(x, feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv1(x)

        for layer in self.downsamples:
            if feat_cache is not None:
                x = layer(x, feat_cache, feat_idx)
            else:
                x = layer(x)

        for layer in self.middle:
            if isinstance(layer, ResidualBlock) and feat_cache is not None:
                x = layer(x, feat_cache, feat_idx)
            else:
                x = layer(x)

        for layer in self.head:
            if isinstance(layer, CausalConv3d) and feat_cache is not None:
                idx = feat_idx[0]
                cache_x = x[:, :, -CACHE_T:, :, :].clone()
                if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                    cache_x = torch.cat(
                        [
                            feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device),
                            cache_x,
                        ],
                        dim=2,
                    )
                x = layer(x, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
            else:
                x = layer(x)

        return x


class Decoder3d(nn.Module):
    def __init__(
        self,
        dim=128,
        z_dim=4,
        dim_mult=[1, 2, 4, 4],
        num_res_blocks=2,
        attn_scales=[],
        temperal_upsample=[False, True, True],
        dropout=0.0,
    ):
        super().__init__()
        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = dim_mult
        self.num_res_blocks = num_res_blocks
        self.attn_scales = attn_scales
        self.temperal_upsample = temperal_upsample

        dims = [dim * u for u in [dim_mult[-1]] + dim_mult[::-1]]
        self.conv1 = CausalConv3d(z_dim, dims[0], 3, padding=1)

        self.middle = nn.Sequential(
            ResidualBlock(dims[0], dims[0], dropout),
            AttentionBlock(dims[0]),
            ResidualBlock(dims[0], dims[0], dropout),
        )

        upsamples = []
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            t_up_flag = temperal_upsample[i] if i < len(temperal_upsample) else False
            upsamples.append(
                Up_ResidualBlock(
                    in_dim=in_dim,
                    out_dim=out_dim,
                    dropout=dropout,
                    mult=num_res_blocks + 1,
                    temperal_upsample=t_up_flag,
                    up_flag=i != len(dim_mult) - 1,
                )
            )
        self.upsamples = nn.Sequential(*upsamples)

        self.head = nn.Sequential(
            RMS_norm(out_dim, images=False),
            nn.SiLU(),
            CausalConv3d(out_dim, 12, 3, padding=1),
        )

    def forward(self, x, feat_cache=None, feat_idx=[0], first_chunk=False):
        if feat_cache is not None:
            idx = feat_idx[0]
            cache_x = x[:, :, -CACHE_T:, :, :].clone()
            if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                cache_x = torch.cat(
                    [
                        feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device),
                        cache_x,
                    ],
                    dim=2,
                )
            x = self.conv1(x, feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv1(x)

        for layer in self.middle:
            if isinstance(layer, ResidualBlock) and feat_cache is not None:
                x = layer(x, feat_cache, feat_idx)
            else:
                x = layer(x)

        for layer in self.upsamples:
            if feat_cache is not None:
                x = layer(x, feat_cache, feat_idx, first_chunk)
            else:
                x = layer(x)

        for layer in self.head:
            if isinstance(layer, CausalConv3d) and feat_cache is not None:
                idx = feat_idx[0]
                cache_x = x[:, :, -CACHE_T:, :, :].clone()
                if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                    cache_x = torch.cat(
                        [
                            feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device),
                            cache_x,
                        ],
                        dim=2,
                    )
                x = layer(x, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
            else:
                x = layer(x)
        return x


def count_conv3d(model):
    count = 0
    for m in model.modules():
        if isinstance(m, CausalConv3d):
            count += 1
    return count


class WanVAE_(nn.Module):
    def __init__(
        self,
        dim=160,
        dec_dim=256,
        z_dim=16,
        dim_mult=[1, 2, 4, 4],
        num_res_blocks=2,
        attn_scales=[],
        temperal_downsample=[True, True, False],
        dropout=0.0,
        encoder_only=False,
        single_frame_conv2d=False,
    ):
        super().__init__()
        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = dim_mult
        self.num_res_blocks = num_res_blocks
        self.attn_scales = attn_scales
        self.temperal_downsample = temperal_downsample
        self.temperal_upsample = temperal_downsample[::-1]
        self.single_frame_conv2d = bool(single_frame_conv2d)

        self.encoder = Encoder3d(
            dim,
            z_dim * 2,
            dim_mult,
            num_res_blocks,
            attn_scales,
            self.temperal_downsample,
            dropout,
        )
        self.conv1 = CausalConv3d(z_dim * 2, z_dim * 2, 1)
        self.conv2 = None
        self.decoder = None
        if not encoder_only:
            self.conv2 = CausalConv3d(z_dim, z_dim, 1)
            self.decoder = Decoder3d(
                dec_dim,
                z_dim,
                dim_mult,
                num_res_blocks,
                attn_scales,
                self.temperal_upsample,
                dropout,
            )

    def forward(self, x, scale=[0, 1]):
        mu = self.encode(x, scale)
        x_recon = self.decode(mu, scale)
        return x_recon, mu

    def encode(self, x, scale):
        if not self.single_frame_conv2d or x.shape[2] != 1 or not getattr(self, "_single_image_encode", False):
            return self._encode(x, scale)
        convs = [layer for layer in self.encoder.modules() if isinstance(layer, CausalConv3d)]
        for layer in convs:
            layer._single_image_conv2d = True
        try:
            return self._encode(x, scale)
        finally:
            for layer in convs:
                layer._single_image_conv2d = False
            self.clear_encoder_cache()

    def _encode(self, x, scale):
        self.clear_encoder_cache()
        x = patchify(x, patch_size=2)
        t = x.shape[2]
        iter_ = 1 + (t - 1) // 4
        for i in range(iter_):
            self._enc_conv_idx = [0]
            if i == 0:
                out = self.encoder(
                    x[:, :, :1, :, :],
                    feat_cache=self._enc_feat_map,
                    feat_idx=self._enc_conv_idx,
                )
            else:
                out_ = self.encoder(
                    x[:, :, 1 + 4 * (i - 1) : 1 + 4 * i, :, :],
                    feat_cache=self._enc_feat_map,
                    feat_idx=self._enc_conv_idx,
                )
                out = torch.cat([out, out_], 2)
        mu, log_var = self.conv1(out).chunk(2, dim=1)
        if isinstance(scale[0], torch.Tensor):
            mu = (mu - scale[0].view(1, self.z_dim, 1, 1, 1)) * scale[1].view(1, self.z_dim, 1, 1, 1)
        else:
            mu = (mu - scale[0]) * scale[1]
        self.clear_encoder_cache()
        return mu

    def decode(self, z, scale):
        if self.decoder is None:
            raise RuntimeError("decode is unavailable with encoder_only=True")
        self.clear_decoder_cache()
        if isinstance(scale[0], torch.Tensor):
            z = z / scale[1].view(1, self.z_dim, 1, 1, 1) + scale[0].view(1, self.z_dim, 1, 1, 1)
        else:
            z = z / scale[1] + scale[0]
        iter_ = z.shape[2]
        x = self.conv2(z)
        for i in range(iter_):
            self._conv_idx = [0]
            if i == 0:
                out = self.decoder(
                    x[:, :, i : i + 1, :, :],
                    feat_cache=self._feat_map,
                    feat_idx=self._conv_idx,
                    first_chunk=True,
                )
            else:
                out_ = self.decoder(
                    x[:, :, i : i + 1, :, :],
                    feat_cache=self._feat_map,
                    feat_idx=self._conv_idx,
                )
                out = torch.cat([out, out_], 2)
        out = unpatchify(out, patch_size=2)
        self.clear_decoder_cache()
        return out

    def reparameterize(self, mu, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return eps * std + mu

    def sample(self, imgs, deterministic=False):
        mu, log_var = self.encode(imgs)
        if deterministic:
            return mu
        std = torch.exp(0.5 * log_var.clamp(-30.0, 20.0))
        return mu + std * torch.randn_like(std)

    def clear_cache(self):
        self.clear_encoder_cache()
        self.clear_decoder_cache()

    def clear_decoder_cache(self):
        self._conv_num = 0 if self.decoder is None else count_conv3d(self.decoder)
        self._conv_idx = [0]
        self._feat_map = [None] * self._conv_num

    def clear_encoder_cache(self):
        self._enc_conv_num = count_conv3d(self.encoder)
        self._enc_conv_idx = [0]
        self._enc_feat_map = [None] * self._enc_conv_num

    def decode_streaming_init(self, scale):
        """Initialize streaming decode: clear cache, store scale."""
        if self.decoder is None:
            raise RuntimeError("decode is unavailable with encoder_only=True")
        self.clear_decoder_cache()
        self._stream_scale = scale
        self._stream_first_frame = True

    def decode_streaming_chunk(self, z_chunk, repeat_first_frame=False):
        """Decode one temporal chunk, keeping feat_cache across calls.

        Args:
            z_chunk: [1, Cz, Tz_chunk, Hz, Wz] in normalised latent space.
            repeat_first_frame: If True, repeat the first latent frame's single
                pixel output to match the temporal factor (e.g. 1 -> 4 frames)
                so that every chunk produces a uniform frame count.
        Returns:
            Decoded pixel tensor [1, 3, T_out, H, W].
        """
        scale = self._stream_scale
        if isinstance(scale[0], torch.Tensor):
            z_chunk = z_chunk / scale[1].view(1, self.z_dim, 1, 1, 1) + scale[0].view(1, self.z_dim, 1, 1, 1)
        else:
            z_chunk = z_chunk / scale[1] + scale[0]
        x = self.conv2(z_chunk)
        chunk_outs = []
        for i in range(x.shape[2]):
            self._conv_idx = [0]
            first = self._stream_first_frame and i == 0
            out_i = self.decoder(
                x[:, :, i : i + 1, :, :],
                feat_cache=self._feat_map,
                feat_idx=self._conv_idx,
                first_chunk=first,
            )
            if first:
                self._stream_first_frame = False
                if repeat_first_frame:
                    t_factor = 2 ** sum(1 for u in self.temperal_upsample if u)
                    out_i = out_i.repeat(1, 1, t_factor, 1, 1)
            chunk_outs.append(out_i)
        return unpatchify(torch.cat(chunk_outs, dim=2), patch_size=2)

    def decode_streaming_finish(self):
        """End streaming decode session and release cache."""
        self.clear_decoder_cache()
        self._stream_scale = None
        self._stream_first_frame = True

    def encode_streaming_init(self, scale):
        """Initialize streaming encode: clear cache, store scale.

        Mirrors :meth:`decode_streaming_init`. The encoder is already causal and
        chunked internally (see :meth:`encode`); streaming just keeps the
        ``_enc_feat_map`` alive across calls instead of clearing it per video.
        """
        self.clear_encoder_cache()
        self._enc_stream_scale = scale
        self._enc_stream_started = False

    def encode_streaming_chunk(self, x_chunk):
        """Encode one temporal chunk, keeping enc feat_cache across calls.

        Args:
            x_chunk: [1, 3, T_chunk, H, W]. T_chunk must be 1 for the first
                chunk of a session and 4 for every chunk after it, matching the
                slicing in :meth:`encode`.
        Returns:
            [1, Cz, 1, Hz, Wz] normalised latent for this chunk.

        ``conv1`` is a 1x1x1 CausalConv3d with zero padding, so applying it per
        chunk is identical to applying it once to the concatenated encoder
        output -- which is what makes streaming bit-exact with :meth:`encode`.
        """
        expected = 1 if not self._enc_stream_started else 4
        if x_chunk.shape[2] != expected:
            raise ValueError(
                f"streaming encode expects {expected} frame(s) for this chunk "
                f"({'first' if expected == 1 else 'subsequent'}), got "
                f"{x_chunk.shape[2]}. Feeding the wrong count silently shifts "
                "the whole latent timeline."
            )
        self._enc_stream_started = True

        x = patchify(x_chunk, patch_size=2)
        self._enc_conv_idx = [0]
        out = self.encoder(
            x,
            feat_cache=self._enc_feat_map,
            feat_idx=self._enc_conv_idx,
        )
        mu, log_var = self.conv1(out).chunk(2, dim=1)
        scale = self._enc_stream_scale
        if isinstance(scale[0], torch.Tensor):
            mu = (mu - scale[0].view(1, self.z_dim, 1, 1, 1)) * scale[1].view(1, self.z_dim, 1, 1, 1)
        else:
            mu = (mu - scale[0]) * scale[1]
        return mu

    def encode_streaming_finish(self):
        """End streaming encode session and release cache."""
        self.clear_encoder_cache()
        self._enc_stream_scale = None
        self._enc_stream_started = False

    def encode_video(self, x, scale=[0, 1]):
        assert x.ndim == 5
        assert x.shape[2] % 3 == 0
        x = x.transpose(1, 2)
        y = x.mul(2).sub_(1)
        y, mu, log_var = self.sample(y, scale=scale)
        return y.transpose(1, 2).to(x), mu, log_var

    def decode_video(self, x, scale=[0, 1]):
        assert x.ndim == 5
        assert x.shape[2] % self.z_dim == 0
        x = x.transpose(1, 2)
        y = x
        y = self.decode(y, scale).clamp_(-1, 1)
        y = y.mul_(0.5).add_(0.5).clamp_(0, 1)
        return y.transpose(1, 2).to(x)


def _video_vae(pretrained_path=None, z_dim=16, dim=160, device="cpu", dtype=None, encoder_only=False, **kwargs):
    cfg = dict(
        dim=dim,
        z_dim=z_dim,
        dim_mult=[1, 2, 4, 4],
        num_res_blocks=2,
        attn_scales=[],
        temperal_downsample=[True, True, True],
        dropout=0.0,
        encoder_only=encoder_only,
    )
    cfg.update(**kwargs)

    with torch.device("meta"):
        model = WanVAE_(**cfg)

    print(f"loading {pretrained_path}")
    if encoder_only and pretrained_path.endswith(".safetensors"):
        with safe_open(pretrained_path, framework="pt", device="cpu") as checkpoint:
            state_dict = {
                key: checkpoint.get_tensor(key)
                for key in checkpoint.keys()
                if not key.startswith(("decoder.", "conv2."))
            }
    elif pretrained_path.endswith(".safetensors"):
        state_dict = load_file(pretrained_path)
    else:
        state_dict = torch.load(pretrained_path, map_location="cpu", mmap=zipfile.is_zipfile(pretrained_path))
        if encoder_only:
            state_dict = {key: value for key, value in state_dict.items() if not key.startswith(("decoder.", "conv2."))}
    if dtype is not None:
        for k, v in list(state_dict.items()):
            if isinstance(v, torch.Tensor) and v.is_floating_point() and v.dtype != dtype:
                state_dict[k] = v.to(dtype)
    model.load_state_dict(state_dict, assign=True)

    model = model.to(device)
    if dtype is not None:
        model = model.to(dtype)
    model.eval().requires_grad_(False)

    return model


class Wan2_2_VAE(BaseVaeModule):
    """Wan2_2 VAE model."""

    def __init__(
        self,
        z_dim=48,
        c_dim=160,
        vae_path=None,
        dim_mult=[1, 2, 4, 4],
        temperal_downsample=[False, True, True],
        dtype=torch.float,
        device="cuda",
        cpu_offload=False,
        offload_cache=False,
        load_from_rank0=False,
        parallel: bool = False,
        use_2d_split: bool = True,
        use_tiling: bool = False,
        tile_sample_min_height: int = 256,
        tile_sample_min_width: int = 256,
        tile_sample_stride_height: int = 192,
        tile_sample_stride_width: int = 192,
        encoder_only: bool = False,
        single_frame_conv2d: bool = False,
        **kwargs,
    ):
        super().__init__()
        self.dtype = dtype
        self.device = device
        self.cpu_offload = cpu_offload
        self.offload_cache = offload_cache
        self.parallel = parallel
        self.use_2d_split = use_2d_split
        self.use_tiling = use_tiling
        self.single_frame_conv2d = bool(single_frame_conv2d)
        self.decode_halo = int(kwargs.get("decode_halo", 4))
        self.encode_halo = int(kwargs.get("encode_halo", 4))

        self.tile_sample_min_height = tile_sample_min_height
        self.tile_sample_min_width = tile_sample_min_width
        self.tile_sample_stride_height = tile_sample_stride_height
        self.tile_sample_stride_width = tile_sample_stride_width
        # Wan2.2 effective spatial compression is 16x:
        # - patchify(patch_size=2) => H/W /2
        # - network spatial downsample => additional /8
        # => total /16
        self.spatial_ratio = 16

        self.mean = torch.tensor(
            [
                -0.2289,
                -0.0052,
                -0.1323,
                -0.2339,
                -0.2799,
                0.0174,
                0.1838,
                0.1557,
                -0.1382,
                0.0542,
                0.2813,
                0.0891,
                0.1570,
                -0.0098,
                0.0375,
                -0.1825,
                -0.2246,
                -0.1207,
                -0.0698,
                0.5109,
                0.2665,
                -0.2108,
                -0.2158,
                0.2502,
                -0.2055,
                -0.0322,
                0.1109,
                0.1567,
                -0.0729,
                0.0899,
                -0.2799,
                -0.1230,
                -0.0313,
                -0.1649,
                0.0117,
                0.0723,
                -0.2839,
                -0.2083,
                -0.0520,
                0.3748,
                0.0152,
                0.1957,
                0.1433,
                -0.2944,
                0.3573,
                -0.0548,
                -0.1681,
                -0.0667,
            ],
            dtype=dtype,
            device=self.device,
        )
        self.std = torch.tensor(
            [
                0.4765,
                1.0364,
                0.4514,
                1.1677,
                0.5313,
                0.4990,
                0.4818,
                0.5013,
                0.8158,
                1.0344,
                0.5894,
                1.0901,
                0.6885,
                0.6165,
                0.8454,
                0.4978,
                0.5759,
                0.3523,
                0.7135,
                0.6804,
                0.5833,
                1.4146,
                0.8986,
                0.5659,
                0.7069,
                0.5338,
                0.4889,
                0.4917,
                0.4069,
                0.4999,
                0.6866,
                0.4093,
                0.5709,
                0.6065,
                0.6415,
                0.4944,
                0.5726,
                1.2042,
                0.5458,
                1.6887,
                0.3971,
                1.0600,
                0.3943,
                0.5537,
                0.5444,
                0.4089,
                0.7468,
                0.7744,
            ],
            dtype=dtype,
            device=self.device,
        )
        self.inv_std = 1.0 / self.std
        self.scale = [self.mean, self.inv_std]

        # (latent_h, latent_w, world_size) -> (world_size_h, world_size_w)
        self.grid_table = {
            (60, 104, 2): (1, 2),
            (68, 120, 2): (1, 2),
            (90, 160, 2): (1, 2),
            (60, 60, 2): (1, 2),
            (72, 72, 2): (1, 2),
            (88, 88, 2): (1, 2),
            (120, 120, 2): (1, 2),
            (104, 60, 2): (2, 1),
            (120, 68, 2): (2, 1),
            (160, 90, 2): (2, 1),
            (60, 104, 4): (2, 2),
            (68, 120, 4): (2, 2),
            (90, 160, 4): (2, 2),
            (60, 60, 4): (2, 2),
            (72, 72, 4): (2, 2),
            (88, 88, 4): (2, 2),
            (120, 120, 4): (2, 2),
            (104, 60, 4): (2, 2),
            (120, 68, 4): (2, 2),
            (160, 90, 4): (2, 2),
            (60, 104, 8): (2, 4),
            (68, 120, 8): (2, 4),
            (90, 160, 8): (2, 4),
            (60, 60, 8): (2, 4),
            (72, 72, 8): (2, 4),
            (88, 88, 8): (2, 4),
            (120, 120, 8): (2, 4),
            (104, 60, 8): (4, 2),
            (120, 68, 8): (4, 2),
            (160, 90, 8): (4, 2),
        }
        self.model = _video_vae(
            pretrained_path=vae_path,
            encoder_only=encoder_only,
            z_dim=z_dim,
            dim=c_dim,
            dim_mult=dim_mult,
            temperal_downsample=temperal_downsample,
            device=self.device,
            dtype=self.dtype,
            single_frame_conv2d=self.single_frame_conv2d,
        )

    def _blend_v(self, a: torch.Tensor, b: torch.Tensor, blend_extent: int) -> torch.Tensor:
        """
        Blend vertically at the top of `b` using the bottom of `a`.
        Works for tensors shaped like [B, C, T, H, W].
        """
        blend_extent = int(min(a.shape[-2], b.shape[-2], blend_extent))
        if blend_extent <= 0:
            return b
        a_tail = a[:, :, :, -blend_extent:, :]
        b_head = b[:, :, :, :blend_extent, :]
        w = torch.linspace(0.0, 1.0, blend_extent, device=b.device, dtype=b.dtype).view(1, 1, 1, blend_extent, 1)
        b[:, :, :, :blend_extent, :] = a_tail * (1.0 - w) + b_head * w
        return b

    def _blend_h(self, a: torch.Tensor, b: torch.Tensor, blend_extent: int) -> torch.Tensor:
        """
        Blend horizontally at the left of `b` using the right of `a`.
        Works for tensors shaped like [B, C, T, H, W].
        """
        blend_extent = int(min(a.shape[-1], b.shape[-1], blend_extent))
        if blend_extent <= 0:
            return b
        a_tail = a[:, :, :, :, -blend_extent:]
        b_head = b[:, :, :, :, :blend_extent]
        w = torch.linspace(0.0, 1.0, blend_extent, device=b.device, dtype=b.dtype).view(1, 1, 1, 1, blend_extent)
        b[:, :, :, :, :blend_extent] = a_tail * (1.0 - w) + b_head * w
        return b

    def _tiled_encode(self, video: torch.Tensor) -> torch.Tensor:
        """
        Spatial tiled encode for v2.2.
        video: [1, 3, T, H, W] in [-1, 1]
        returns: [1, z_dim, Tz, H_lat, W_lat]
        """
        _, _, _, height, width = video.shape
        latent_height = height // self.spatial_ratio
        latent_width = width // self.spatial_ratio

        tile_latent_min_height = self.tile_sample_min_height // self.spatial_ratio
        tile_latent_min_width = self.tile_sample_min_width // self.spatial_ratio
        tile_latent_stride_height = self.tile_sample_stride_height // self.spatial_ratio
        tile_latent_stride_width = self.tile_sample_stride_width // self.spatial_ratio

        blend_h_lat = tile_latent_min_width - tile_latent_stride_width
        blend_v_lat = tile_latent_min_height - tile_latent_stride_height

        rows = []
        for i in range(0, height, self.tile_sample_stride_height):
            row = []
            for j in range(0, width, self.tile_sample_stride_width):
                tile = video[
                    :, :, :, i : i + self.tile_sample_min_height, j : j + self.tile_sample_min_width
                ].contiguous()
                enc_tile = self.model.encode(tile, self.scale)
                row.append(enc_tile)
            rows.append(row)

        result_rows = []
        for i, row in enumerate(rows):
            result_row = []
            for j, tile in enumerate(row):
                if i > 0:
                    tile = self._blend_v(rows[i - 1][j], tile, blend_v_lat)
                if j > 0:
                    tile = self._blend_h(row[j - 1], tile, blend_h_lat)
                result_row.append(tile[:, :, :, :tile_latent_stride_height, :tile_latent_stride_width])
            result_rows.append(torch.cat(result_row, dim=-1))

        enc = torch.cat(result_rows, dim=3)[:, :, :, :latent_height, :latent_width].contiguous()
        return enc

    def _tiled_decode(self, zs: torch.Tensor) -> torch.Tensor:
        """
        Spatial tiled decode for v2.2.
        zs: [1, z_dim, Tz, H_lat, W_lat]
        returns: [1, 3, T, H, W] in [-1,1]
        """
        _, _, _, height_lat, width_lat = zs.shape
        sample_height = height_lat * self.spatial_ratio
        sample_width = width_lat * self.spatial_ratio

        tile_latent_min_height = self.tile_sample_min_height // self.spatial_ratio
        tile_latent_min_width = self.tile_sample_min_width // self.spatial_ratio
        tile_latent_stride_height = self.tile_sample_stride_height // self.spatial_ratio
        tile_latent_stride_width = self.tile_sample_stride_width // self.spatial_ratio

        blend_h_px = self.tile_sample_min_width - self.tile_sample_stride_width
        blend_v_px = self.tile_sample_min_height - self.tile_sample_stride_height

        rows = []
        for i in range(0, height_lat, tile_latent_stride_height):
            row = []
            for j in range(0, width_lat, tile_latent_stride_width):
                z_tile = zs[:, :, :, i : i + tile_latent_min_height, j : j + tile_latent_min_width].contiguous()
                dec_tile = self.model.decode(z_tile, self.scale).clamp_(-1, 1)
                row.append(dec_tile)
            rows.append(row)

        result_rows = []
        for i, row in enumerate(rows):
            result_row = []
            for j, tile in enumerate(row):
                if i > 0:
                    tile = self._blend_v(rows[i - 1][j], tile, blend_v_px)
                if j > 0:
                    tile = self._blend_h(row[j - 1], tile, blend_h_px)
                result_row.append(tile[:, :, :, : self.tile_sample_stride_height, : self.tile_sample_stride_width])
            result_rows.append(torch.cat(result_row, dim=-1))

        dec = torch.cat(result_rows, dim=3)[:, :, :, :sample_height, :sample_width].contiguous()
        return dec

    def _calculate_2d_grid(self, latent_height: int, latent_width: int, world_size: int):
        if (latent_height, latent_width, world_size) in self.grid_table:
            return self.grid_table[(latent_height, latent_width, world_size)]

        best_h, best_w = 1, world_size
        min_aspect_diff = float("inf")
        for h in range(1, world_size + 1):
            if world_size % h != 0:
                continue
            w = world_size // h
            if latent_height % h == 0 and latent_width % w == 0:
                aspect_diff = abs((latent_height / h) - (latent_width / w))
                if aspect_diff < min_aspect_diff:
                    min_aspect_diff = aspect_diff
                    best_h, best_w = h, w
        self.grid_table[(latent_height, latent_width, world_size)] = (best_h, best_w)
        return best_h, best_w

    def device_synchronize(self):
        torch.cuda.synchronize()

    def current_device(self):
        return next(self.model.parameters()).device

    def _autocast_ctx(self):
        dev = self.current_device()
        if dev.type == "cuda":
            return torch.cuda.amp.autocast(dtype=self.dtype)
        return nullcontext()

    @staticmethod
    def _to_t3hw_diff_tensor(x: torch.Tensor) -> torch.Tensor:
        """
        Normalize decoded video tensor into canonical diff_tensor:
        - shape: [T, 3, H, W]
        - range: [-1, 1]

        Accepts common shapes:
        - [1, 3, T, H, W] (BCTHW)
        - [1, T, 3, H, W] (BTCHW, decoded)
        - [3, T, H, W]
        - [T, 3, H, W]
        """
        if x.ndim == 5 and x.shape[0] == 1:
            x = x[0]
            if x.ndim == 4 and x.shape[0] != 3 and x.shape[1] == 3:
                pass
            elif x.ndim == 4 and x.shape[0] == 3:
                pass
        if x.ndim == 4 and x.shape[0] == 3 and x.shape[1] != 3:
            x = x.permute(1, 0, 2, 3).contiguous()
        if x.ndim == 4 and x.shape[1] == 3:
            pass
        elif x.ndim == 3 and x.shape[0] == 3:
            x = x.unsqueeze(0)
        else:
            raise ValueError(f"Unexpected decoded video shape: {tuple(x.shape)}")

        # Decode path already returns diff_tensor in [-1, 1]; avoid expensive min/max scans.
        if x.dtype == torch.uint8:
            x = x.to(torch.float32).div_(255.0).mul_(2.0).sub_(1.0)
        elif not x.is_floating_point():
            raise TypeError(f"Unsupported dtype for decoded video: {x.dtype}")
        return x.clamp_(-1, 1)

    def _zs_to_bcthw(self, zs: torch.Tensor) -> torch.Tensor:
        """
        Accept both latent batch layouts:
        - BCTHW (preferred for this class): [B, Cz, Tz, Hz, Wz]
        - BTCHW (common in saved npz):     [B, Tz, Cz, Hz, Wz]
        """
        if zs.ndim != 5:
            raise ValueError(f"Expected 5D latent batch, got {tuple(zs.shape)}")
        cz = self.latent_dim
        if zs.shape[1] == cz:
            return zs
        if zs.shape[2] == cz:
            return zs.permute(0, 2, 1, 3, 4).contiguous()
        return zs

    def _encode_one(self, video: torch.Tensor) -> torch.Tensor:
        """
        Encode a single video tensor.
        Input accepted:
        - [1,3,T,H,W] (preferred)
        - [3,T,H,W]
        - [T,3,H,W]
        Returns:
        - [Cz, Tz, Hz, Wz] (float32)
        """
        if video.ndim == 4 and video.shape[0] == 3:
            video = video.unsqueeze(0)
        elif video.ndim == 4 and video.shape[1] == 3:
            video = video.permute(1, 0, 2, 3).unsqueeze(0).contiguous()
        elif video.ndim != 5:
            raise ValueError(f"Unexpected video shape for encode: {tuple(video.shape)}")

        video = video.to(device=self.current_device(), dtype=self.dtype)

        if self.cpu_offload:
            self.to_cuda()

        if self.parallel and dist.is_initialized():
            world_size = dist.get_world_size()
            cur_rank = dist.get_rank()
            height, width = video.shape[3], video.shape[4]
            # Split decisions must be based on *latent* divisibility, not pixel divisibility.
            # Wan2.2 spatial compression is `self.spatial_ratio` (default 16), so latent sizes are:
            latent_h = height // self.spatial_ratio
            latent_w = width // self.spatial_ratio
            if self.use_2d_split:
                world_size_h, world_size_w = self._calculate_2d_grid(height // 8, width // 8, world_size)
                cur_rank_h = cur_rank // world_size_w
                cur_rank_w = cur_rank % world_size_w
                out = self.encode_dist_2d(video, world_size_h, world_size_w, cur_rank_h, cur_rank_w)
            else:
                if latent_w % world_size == 0:
                    out = self.encode_dist(video, world_size, cur_rank, split_dim=4)
                elif latent_h % world_size == 0:
                    out = self.encode_dist(video, world_size, cur_rank, split_dim=3)
                else:
                    pad_h_lat = (world_size - (latent_h % world_size)) % world_size
                    pad_w_lat = (world_size - (latent_w % world_size)) % world_size

                    if pad_w_lat <= pad_h_lat and pad_w_lat > 0:
                        pad_w_px = pad_w_lat * self.spatial_ratio
                        video_pad = F.pad(video, (0, pad_w_px, 0, 0))
                        out_pad = self.encode_dist(video_pad, world_size, cur_rank, split_dim=4)
                        out = out_pad[:, :, :, :latent_w].contiguous()
                    elif pad_h_lat > 0:
                        pad_h_px = pad_h_lat * self.spatial_ratio
                        video_pad = F.pad(video, (0, 0, 0, pad_h_px))
                        out_pad = self.encode_dist(video_pad, world_size, cur_rank, split_dim=3)
                        out = out_pad[:, :, :latent_h, :].contiguous()
                    else:
                        out = self.encode_dist(video, world_size, cur_rank, split_dim=4)
        else:
            out = self.model.encode(video, self.scale).squeeze(0)

        out = out.float()
        if self.cpu_offload:
            self.to_cpu()
        return out

    def _decode_one(self, z: torch.Tensor) -> torch.Tensor:
        """
        Decode a single latent tensor.
        Input accepted:
        - [Cz, Tz, Hz, Wz] (BCTHW without batch)
        - [Tz, Cz, Hz, Wz] (BTCHW without batch; common when user slices batch dimension)
        Returns:
        - [1, 3, T, H, W] float32 in [-1,1]
        """
        if z.ndim != 4:
            raise ValueError(f"Unexpected latent shape for decode: {tuple(z.shape)}")

        cz = self.latent_dim
        if z.shape[0] == cz:
            pass
        elif z.shape[1] == cz:
            z = z.permute(1, 0, 2, 3).contiguous()
        else:
            raise ValueError(
                f"Unexpected latent layout for decode: {tuple(z.shape)}; expected Cz=={cz} at dim0 or dim1."
            )

        if self.cpu_offload:
            self.to_cuda()

        z = z.to(device=self.current_device(), dtype=self.dtype)
        if self.parallel and dist.is_initialized():
            world_size = dist.get_world_size()
            cur_rank = dist.get_rank()
            latent_height, latent_width = z.shape[2], z.shape[3]
            if self.use_2d_split:
                world_size_h, world_size_w = self._calculate_2d_grid(latent_height, latent_width, world_size)
                cur_rank_h = cur_rank // world_size_w
                cur_rank_w = cur_rank % world_size_w
                images = self.decode_dist_2d(z, world_size_h, world_size_w, cur_rank_h, cur_rank_w)
            else:
                split_dim = 2 if latent_height >= latent_width else 3
                if z.shape[split_dim] < world_size:
                    split_dim = 3 if split_dim == 2 else 2
                if z.shape[split_dim] < world_size:
                    images = self.model.decode(z.unsqueeze(0), self.scale).clamp_(-1, 1)
                else:
                    images = self.decode_dist(z, world_size, cur_rank, split_dim=split_dim)
        else:
            images = self.model.decode(z.unsqueeze(0), self.scale).clamp_(-1, 1)

        images = images.float().clamp_(-1, 1)
        if self.cpu_offload:
            images = images.cpu().float()
            self.to_cpu()
        return images

    @property
    def latent_dim(self) -> int:
        return self.model.z_dim

    @property
    def latent_strides(self) -> tuple[int, int, int]:
        return (4, 16, 16)

    def encode_dist(self, video, world_size, cur_rank, split_dim):
        """
        1D split encode for v2.2 VAE.
        video: [1,3,T,H,W] in [-1,1]
        split_dim: 3 (H) or 4 (W)
        """
        spatial_ratio = self.spatial_ratio
        if split_dim == 3:
            total_latent_len = video.shape[3] // spatial_ratio
        elif split_dim == 4:
            total_latent_len = video.shape[4] // spatial_ratio
        else:
            raise ValueError(f"Unsupported split_dim: {split_dim}")

        splited_chunk_len = total_latent_len // world_size
        padding_size = 1

        video_chunk_len = splited_chunk_len * spatial_ratio
        video_padding_len = padding_size * spatial_ratio

        if cur_rank == 0:
            if split_dim == 3:
                video_chunk = video[:, :, :, : video_chunk_len + 2 * video_padding_len, :].contiguous()
            else:
                video_chunk = video[:, :, :, :, : video_chunk_len + 2 * video_padding_len].contiguous()
        elif cur_rank == world_size - 1:
            if split_dim == 3:
                video_chunk = video[:, :, :, -(video_chunk_len + 2 * video_padding_len) :, :].contiguous()
            else:
                video_chunk = video[:, :, :, :, -(video_chunk_len + 2 * video_padding_len) :].contiguous()
        else:
            start_idx = cur_rank * video_chunk_len - video_padding_len
            end_idx = (cur_rank + 1) * video_chunk_len + video_padding_len
            if split_dim == 3:
                video_chunk = video[:, :, :, start_idx:end_idx, :].contiguous()
            else:
                video_chunk = video[:, :, :, :, start_idx:end_idx].contiguous()

        if (
            getattr(self.model, "_single_image_encode", False)
            and video.shape[2] == 1
            and video_chunk.shape[-2] * video_chunk.shape[-1] <= _IMAGE_CHUNK_MAX_PIXELS
        ):
            encoded_chunk = self.model.encode(video_chunk, self.scale)
        elif self.use_tiling:
            encoded_chunk = self._tiled_encode(video_chunk)
        else:
            encoded_chunk = self.model.encode(video_chunk, self.scale)

        if cur_rank == 0:
            if split_dim == 3:
                encoded_chunk = encoded_chunk[:, :, :, :splited_chunk_len, :].contiguous()
            else:
                encoded_chunk = encoded_chunk[:, :, :, :, :splited_chunk_len].contiguous()
        elif cur_rank == world_size - 1:
            if split_dim == 3:
                encoded_chunk = encoded_chunk[:, :, :, -splited_chunk_len:, :].contiguous()
            else:
                encoded_chunk = encoded_chunk[:, :, :, :, -splited_chunk_len:].contiguous()
        else:
            if split_dim == 3:
                encoded_chunk = encoded_chunk[:, :, :, padding_size:-padding_size, :].contiguous()
            else:
                encoded_chunk = encoded_chunk[:, :, :, :, padding_size:-padding_size].contiguous()

        full_encoded = [torch.empty_like(encoded_chunk) for _ in range(world_size)]
        dist.all_gather(full_encoded, encoded_chunk)
        self.device_synchronize()
        encoded = torch.cat(full_encoded, dim=split_dim)
        return encoded.squeeze(0)

    def encode_dist_2d(self, video, world_size_h, world_size_w, cur_rank_h, cur_rank_w):
        spatial_ratio = self.spatial_ratio
        total_latent_h = video.shape[3] // spatial_ratio
        total_latent_w = video.shape[4] // spatial_ratio

        chunk_h = total_latent_h // world_size_h
        chunk_w = total_latent_w // world_size_w

        padding_size = 1
        video_chunk_h = chunk_h * spatial_ratio
        video_chunk_w = chunk_w * spatial_ratio
        video_padding_h = padding_size * spatial_ratio
        video_padding_w = padding_size * spatial_ratio

        if cur_rank_h == 0:
            h_start = 0
            h_end = video_chunk_h + 2 * video_padding_h
        elif cur_rank_h == world_size_h - 1:
            h_start = video.shape[3] - (video_chunk_h + 2 * video_padding_h)
            h_end = video.shape[3]
        else:
            h_start = cur_rank_h * video_chunk_h - video_padding_h
            h_end = (cur_rank_h + 1) * video_chunk_h + video_padding_h

        if cur_rank_w == 0:
            w_start = 0
            w_end = video_chunk_w + 2 * video_padding_w
        elif cur_rank_w == world_size_w - 1:
            w_start = video.shape[4] - (video_chunk_w + 2 * video_padding_w)
            w_end = video.shape[4]
        else:
            w_start = cur_rank_w * video_chunk_w - video_padding_w
            w_end = (cur_rank_w + 1) * video_chunk_w + video_padding_w

        video_chunk = video[:, :, :, h_start:h_end, w_start:w_end].contiguous()
        if (
            getattr(self.model, "_single_image_encode", False)
            and video.shape[2] == 1
            and video_chunk.shape[-2] * video_chunk.shape[-1] <= _IMAGE_CHUNK_MAX_PIXELS
        ):
            encoded_chunk = self.model.encode(video_chunk, self.scale)
        elif self.use_tiling:
            encoded_chunk = self._tiled_encode(video_chunk)
        else:
            encoded_chunk = self.model.encode(video_chunk, self.scale)

        if cur_rank_h == 0:
            encoded_h_start = 0
            encoded_h_end = chunk_h
        elif cur_rank_h == world_size_h - 1:
            encoded_h_start = encoded_chunk.shape[3] - chunk_h
            encoded_h_end = encoded_chunk.shape[3]
        else:
            encoded_h_start = padding_size
            encoded_h_end = encoded_chunk.shape[3] - padding_size

        if cur_rank_w == 0:
            encoded_w_start = 0
            encoded_w_end = chunk_w
        elif cur_rank_w == world_size_w - 1:
            encoded_w_start = encoded_chunk.shape[4] - chunk_w
            encoded_w_end = encoded_chunk.shape[4]
        else:
            encoded_w_start = padding_size
            encoded_w_end = encoded_chunk.shape[4] - padding_size

        encoded_chunk = encoded_chunk[
            :, :, :, encoded_h_start:encoded_h_end, encoded_w_start:encoded_w_end
        ].contiguous()

        total_processes = world_size_h * world_size_w
        full_encoded = [torch.empty_like(encoded_chunk) for _ in range(total_processes)]
        dist.all_gather(full_encoded, encoded_chunk)
        self.device_synchronize()

        encoded_rows = []
        for h_idx in range(world_size_h):
            encoded_cols = []
            for w_idx in range(world_size_w):
                process_idx = h_idx * world_size_w + w_idx
                encoded_cols.append(full_encoded[process_idx])
            encoded_rows.append(torch.cat(encoded_cols, dim=4))
        encoded = torch.cat(encoded_rows, dim=3)
        return encoded.squeeze(0)

    @staticmethod
    def _split_sizes(total_len: int, world_size: int, halo: int = None):
        """Split latent rows across ranks, balancing halo work when possible.

        Edge ranks have only one halo and can take additional valid rows.
        Changing the split can affect output near shard boundaries."""
        if halo is None or world_size < 3 or total_len - 2 * halo < world_size:
            base = total_len // world_size
            rem = total_len % world_size
            return [base + (1 if i < rem else 0) for i in range(world_size)]
        base, rem = divmod(total_len - 2 * halo, world_size)
        sizes = [base] * world_size
        sizes[0] += halo
        sizes[-1] += halo
        for i in range(rem):
            sizes[1 + i % (world_size - 2)] += 1
        return sizes

    def _dist_decode_slice(
        self, total_len: int, world_size: int, cur_rank: int, halo: int = None, balance: bool = False
    ):
        """Return the local valid interval and its halo in latent rows.

        The encoder and decoder use different receptive fields. With
        balance=True, shard sizes account for the halo on each rank."""
        if halo is None:
            halo = int(getattr(self, "decode_halo", 4))
        sizes = self._split_sizes(total_len, world_size, halo if balance else None)
        start = sum(sizes[:cur_rank])
        chunk = sizes[cur_rank]
        end = start + chunk
        left = min(halo, start)
        right = min(halo, total_len - end)
        return sizes, start, chunk, left, start - left, end + right

    def _gather_uneven(self, images, sizes, world_size, split_dim):
        spatial_ratio = self.spatial_ratio
        img_dim = split_dim + 1
        max_chunk = max(sizes)
        cur_len = images.shape[img_dim]
        pad_amt = max_chunk * spatial_ratio - cur_len
        if pad_amt > 0:
            if split_dim == 2:
                images = F.pad(images, (0, 0, 0, pad_amt))
            else:
                images = F.pad(images, (0, pad_amt))
        gathered = [torch.empty_like(images) for _ in range(world_size)]
        dist.all_gather(gathered, images)
        self.device_synchronize()
        parts = []
        for i in range(world_size):
            keep = sizes[i] * spatial_ratio
            if split_dim == 2:
                parts.append(gathered[i][:, :, :, :keep, :])
            else:
                parts.append(gathered[i][:, :, :, :, :keep])
        return torch.cat(parts, dim=img_dim)

    def decode_dist(self, zs, world_size, cur_rank, split_dim):
        """
        1D split decode for v2.2 VAE (uneven split, no global boundary padding).
        zs: [Cz, Tz, H_lat, W_lat]
        split_dim: 2 (H_lat) or 3 (W_lat)
        """
        sizes, start, chunk, left, s0, s1 = self._dist_decode_slice(zs.shape[split_dim], world_size, cur_rank)
        if split_dim == 2:
            zs = zs[:, :, s0:s1, :].contiguous()
        else:
            zs = zs[:, :, :, s0:s1].contiguous()

        zs = zs.to(device=self.current_device(), dtype=self.dtype)

        if self.use_tiling:
            images = self._tiled_decode(zs.unsqueeze(0)).clamp_(-1, 1)
        else:
            images = self.model.decode(zs.unsqueeze(0), self.scale).clamp_(-1, 1)

        spatial_ratio = self.spatial_ratio
        cs = left * spatial_ratio
        ce = cs + chunk * spatial_ratio
        if split_dim == 2:
            images = images[:, :, :, cs:ce, :].contiguous()
        else:
            images = images[:, :, :, :, cs:ce].contiguous()

        return self._gather_uneven(images, sizes, world_size, split_dim)

    def decode_dist_2d(self, zs, world_size_h, world_size_w, cur_rank_h, cur_rank_w):
        zs = zs.to(device=self.current_device(), dtype=self.dtype)

        total_h = zs.shape[2]
        total_w = zs.shape[3]

        chunk_h = total_h // world_size_h
        chunk_w = total_w // world_size_w

        padding_size = 2

        if cur_rank_h == 0:
            h_start = 0
            h_end = chunk_h + 2 * padding_size
        elif cur_rank_h == world_size_h - 1:
            h_start = total_h - (chunk_h + 2 * padding_size)
            h_end = total_h
        else:
            h_start = cur_rank_h * chunk_h - padding_size
            h_end = (cur_rank_h + 1) * chunk_h + padding_size

        if cur_rank_w == 0:
            w_start = 0
            w_end = chunk_w + 2 * padding_size
        elif cur_rank_w == world_size_w - 1:
            w_start = total_w - (chunk_w + 2 * padding_size)
            w_end = total_w
        else:
            w_start = cur_rank_w * chunk_w - padding_size
            w_end = (cur_rank_w + 1) * chunk_w + padding_size

        zs_chunk = zs[:, :, h_start:h_end, w_start:w_end].contiguous()
        if self.use_tiling:
            images_chunk = self._tiled_decode(zs_chunk.unsqueeze(0)).clamp_(-1, 1)
        else:
            images_chunk = self.model.decode(zs_chunk.unsqueeze(0), self.scale).clamp_(-1, 1)

        spatial_ratio = self.spatial_ratio
        if cur_rank_h == 0:
            decoded_h_start = 0
            decoded_h_end = chunk_h * spatial_ratio
        elif cur_rank_h == world_size_h - 1:
            decoded_h_start = images_chunk.shape[3] - chunk_h * spatial_ratio
            decoded_h_end = images_chunk.shape[3]
        else:
            decoded_h_start = padding_size * spatial_ratio
            decoded_h_end = images_chunk.shape[3] - padding_size * spatial_ratio

        if cur_rank_w == 0:
            decoded_w_start = 0
            decoded_w_end = chunk_w * spatial_ratio
        elif cur_rank_w == world_size_w - 1:
            decoded_w_start = images_chunk.shape[4] - chunk_w * spatial_ratio
            decoded_w_end = images_chunk.shape[4]
        else:
            decoded_w_start = padding_size * spatial_ratio
            decoded_w_end = images_chunk.shape[4] - padding_size * spatial_ratio

        images_chunk = images_chunk[:, :, :, decoded_h_start:decoded_h_end, decoded_w_start:decoded_w_end].contiguous()

        total_processes = world_size_h * world_size_w
        full_images = [torch.empty_like(images_chunk) for _ in range(total_processes)]
        dist.all_gather(full_images, images_chunk)
        self.device_synchronize()

        image_rows = []
        for h_idx in range(world_size_h):
            image_cols = []
            for w_idx in range(world_size_w):
                process_idx = h_idx * world_size_w + w_idx
                image_cols.append(full_images[process_idx])
            image_rows.append(torch.cat(image_cols, dim=4))
        images = torch.cat(image_rows, dim=3)
        return images

    def encode(self, videos: torch.Tensor | list[torch.Tensor]) -> torch.Tensor:
        """
        Backward compatible:
        - If `videos` is a single tensor, returns [Cz, Tz, Hz, Wz]
        - If `videos` is a list (or a 5D batch tensor), returns stacked [N, Cz, Tz, Hz, Wz]
        """
        with self._autocast_ctx():
            if isinstance(videos, list):
                return torch.stack([self._encode_one(u) for u in videos], dim=0)
            if torch.is_tensor(videos) and videos.ndim == 5:
                return torch.stack([self._encode_one(videos[i]) for i in range(videos.shape[0])], dim=0)
            return self._encode_one(videos)

    def decode(self, zs: torch.Tensor | list[torch.Tensor]) -> torch.Tensor:
        """
        Backward compatible:
        - If `zs` is a single latent tensor [Cz,Tz,Hz,Wz] (or [Tz,Cz,Hz,Wz]),
          returns decoded frames as [T,3,H,W] (so it can be wrapped by `Img(..., 'diff_tensor')` directly).
        - If `zs` is a list (or a 5D batch tensor), returns stacked [N,T,3,H,W].

        Note: Internally the decoder produces [B,3,T,H,W]; we expose BTCHW for downstream video IO utilities.
        """
        with self._autocast_ctx():
            if isinstance(zs, list):
                ys = [self._decode_one(u).squeeze(0).permute(1, 0, 2, 3).contiguous() for u in zs]
                return torch.stack(ys, dim=0)
            if torch.is_tensor(zs) and zs.ndim == 5:
                zs = self._zs_to_bcthw(zs)
                ys = [self._decode_one(zs[i]).squeeze(0).permute(1, 0, 2, 3).contiguous() for i in range(zs.shape[0])]
                return torch.stack(ys, dim=0)
            return self._decode_one(zs).squeeze(0).permute(1, 0, 2, 3).contiguous()

    def streaming_encode_init(self):
        """Open a streaming encode session (clears the encoder causal cache)."""
        if self.cpu_offload:
            self.to_cuda()
        with self._autocast_ctx():
            self.model.encode_streaming_init(self.scale)
        self._streaming_encode_active = True
        # A rank's temporal cache must remain aligned with its spatial shard.
        self._streaming_encode_hw = None

    def streaming_encode_chunk(self, frames: torch.Tensor) -> torch.Tensor:
        """Encode one temporal chunk, keeping the causal cache across calls.

        Args:
            frames: [1,3,T,H,W] / [3,T,H,W] / [T,3,H,W]. T must be 1 for the
                first chunk of the session and 4 for each chunk after it.
        Returns:
            [Cz, 1, Hz, Wz] float32 latent for this chunk.
        """
        if not getattr(self, "_streaming_encode_active", False):
            raise RuntimeError("call streaming_encode_init() before streaming_encode_chunk()")

        if frames.ndim == 4 and frames.shape[0] == 3:
            frames = frames.unsqueeze(0)
        elif frames.ndim == 4 and frames.shape[1] == 3:
            frames = frames.permute(1, 0, 2, 3).unsqueeze(0).contiguous()
        elif frames.ndim != 5:
            raise ValueError(f"Unexpected video shape for streaming encode: {tuple(frames.shape)}")

        frames = frames.to(device=self.current_device(), dtype=self.dtype)

        hw = (frames.shape[3], frames.shape[4])
        if self._streaming_encode_hw is None:
            self._streaming_encode_hw = hw
        elif hw != self._streaming_encode_hw:
            raise ValueError(
                f"streaming encode got {hw} after the session opened at "
                f"{self._streaming_encode_hw}. Resolution must stay fixed for a "
                "session: the causal cache (and, on multi-GPU, each rank's spatial "
                "slice) is built for one geometry."
            )

        with self._autocast_ctx():
            if self.parallel and dist.is_initialized() and dist.get_world_size() > 1:
                out = self._streaming_encode_dist(frames, dist.get_world_size(), dist.get_rank())
            else:
                out = self.model.encode_streaming_chunk(frames)
        return out.squeeze(0).float()

    def _streaming_encode_split_dim(self, frames) -> int:
        """Choose height (3) or width (4), preferring the longer latent axis.

        Return -1 if neither axis has at least one cell per rank."""
        spatial_ratio = self.spatial_ratio
        latent_h = frames.shape[3] // spatial_ratio
        latent_w = frames.shape[4] // spatial_ratio
        world_size = dist.get_world_size()
        for lat, dim in sorted(((latent_h, 3), (latent_w, 4)), reverse=True):
            if lat >= world_size:
                return dim
        return -1

    def _streaming_encode_dist(self, frames, world_size, cur_rank):
        """Encode each spatial shard with its own temporal cache, then gather.

        Uneven shards retain the full latent grid. The spatial halo
        approximates the middle block's global attention."""
        split_dim = self._streaming_encode_split_dim(frames)
        if split_dim < 0:
            return self.model.encode_streaming_chunk(frames)

        spatial_ratio = self.spatial_ratio
        total_latent = frames.shape[split_dim] // spatial_ratio
        sizes, _, chunk, left, s0, s1 = self._dist_decode_slice(
            total_latent, world_size, cur_rank, halo=self.encode_halo, balance=world_size == 4
        )

        # Align pixel cuts to the downsampling grid.
        p0, p1 = s0 * spatial_ratio, s1 * spatial_ratio
        if split_dim == 3:
            frames_slice = frames[:, :, :, p0:p1, :].contiguous()
        else:
            frames_slice = frames[:, :, :, :, p0:p1].contiguous()

        out = self.model.encode_streaming_chunk(frames_slice)

        if split_dim == 3:
            out = out[:, :, :, left : left + chunk, :].contiguous()
        else:
            out = out[:, :, :, :, left : left + chunk].contiguous()

        return self._gather_uneven_latent(out, sizes, world_size, split_dim)

    def _gather_uneven_latent(self, lat, sizes, world_size, split_dim):
        """Pad uneven latent shards for all_gather and trim them before concatenation."""
        max_chunk = max(sizes)
        pad_amt = max_chunk - lat.shape[split_dim]
        if pad_amt > 0:
            lat = F.pad(lat, (0, 0, 0, pad_amt) if split_dim == 3 else (0, pad_amt))
        gathered = [torch.empty_like(lat) for _ in range(world_size)]
        dist.all_gather(gathered, lat)
        self.device_synchronize()
        parts = []
        for i in range(world_size):
            if split_dim == 3:
                parts.append(gathered[i][:, :, :, : sizes[i], :])
            else:
                parts.append(gathered[i][:, :, :, :, : sizes[i]])
        return torch.cat(parts, dim=split_dim)

    def streaming_encode_finish(self):
        """End streaming encode session and release cache. Idempotent."""
        if not getattr(self, "_streaming_encode_active", False):
            return
        self.model.encode_streaming_finish()
        self._streaming_encode_active = False
        self._streaming_encode_hw = None
        if self.cpu_offload:
            self.to_cpu()

    def _streaming_decode_init(self):
        """Auto-called on first streaming_decode_chunk; not part of public API."""
        if self.cpu_offload:
            self.to_cuda()
        with self._autocast_ctx():
            self.model.decode_streaming_init(self.scale)
        self._streaming_active = True

    def streaming_decode_chunk(self, z_chunk: torch.Tensor, repeat_first_frame: bool = False) -> torch.Tensor:
        """Decode one temporal chunk while keeping causal cache.

        Auto-initialises on the first call; call streaming_decode_finish()
        when the current task is done to release resources.

        Args:
            z_chunk: single-sample 4D tensor [Cz, Tz, Hz, Wz] or [Tz, Cz, Hz, Wz].
            repeat_first_frame: Repeat the very first latent's single pixel frame
                to match the temporal factor (e.g. 1 -> 4) for uniform chunk sizes.
        Returns:
            [T_chunk, 3, H, W] float32 in [-1, 1].
        """
        if not getattr(self, "_streaming_active", False):
            self._streaming_decode_init()

        if z_chunk.ndim != 4:
            raise ValueError(f"Expected 4D latent chunk, got {tuple(z_chunk.shape)}")

        cz = self.latent_dim
        if z_chunk.shape[0] == cz:
            pass
        elif z_chunk.shape[1] == cz:
            z_chunk = z_chunk.permute(1, 0, 2, 3).contiguous()
        else:
            raise ValueError(f"Unexpected latent layout: {tuple(z_chunk.shape)}; expected Cz=={cz} at dim0 or dim1.")

        z_chunk = z_chunk.to(device=self.current_device(), dtype=self.dtype)

        with self._autocast_ctx():
            if self.parallel and dist.is_initialized():
                world_size = dist.get_world_size()
                cur_rank = dist.get_rank()
                latent_height, latent_width = z_chunk.shape[2], z_chunk.shape[3]
                if self.use_2d_split:
                    world_size_h, world_size_w = self._calculate_2d_grid(latent_height, latent_width, world_size)
                    cur_rank_h = cur_rank // world_size_w
                    cur_rank_w = cur_rank % world_size_w
                    images = self._streaming_decode_dist_2d(
                        z_chunk, world_size_h, world_size_w, cur_rank_h, cur_rank_w, repeat_first_frame
                    )
                else:
                    split_dim = 2 if latent_height >= latent_width else 3
                    if z_chunk.shape[split_dim] < world_size:
                        split_dim = 3 if split_dim == 2 else 2
                    if z_chunk.shape[split_dim] < world_size:
                        images = self.model.decode_streaming_chunk(
                            z_chunk.unsqueeze(0), repeat_first_frame=repeat_first_frame
                        ).clamp_(-1, 1)
                    else:
                        images = self._streaming_decode_dist(
                            z_chunk, world_size, cur_rank, split_dim=split_dim, repeat_first_frame=repeat_first_frame
                        )
            else:
                images = self.model.decode_streaming_chunk(
                    z_chunk.unsqueeze(0), repeat_first_frame=repeat_first_frame
                ).clamp_(-1, 1)

        images = images.float().clamp_(-1, 1)
        return images.squeeze(0).permute(1, 0, 2, 3).contiguous()

    def streaming_decode_finish(self):
        """End streaming decode session and release cache.

        Safe to call even if no session is active.
        """
        if not getattr(self, "_streaming_active", False):
            return
        self.model.decode_streaming_finish()
        self._streaming_active = False
        if self.cpu_offload:
            self.to_cpu()

    def _streaming_decode_dist(self, zs, world_size, cur_rank, split_dim, repeat_first_frame=False):
        """1D-split streaming decode (uneven split, no global boundary padding)."""
        sizes, start, chunk, left, s0, s1 = self._dist_decode_slice(
            zs.shape[split_dim], world_size, cur_rank, balance=True
        )
        if split_dim == 2:
            zs = zs[:, :, s0:s1, :].contiguous()
        else:
            zs = zs[:, :, :, s0:s1].contiguous()

        zs = zs.to(device=self.current_device(), dtype=self.dtype)
        images = self.model.decode_streaming_chunk(zs.unsqueeze(0), repeat_first_frame=repeat_first_frame).clamp_(-1, 1)

        spatial_ratio = self.spatial_ratio
        cs = left * spatial_ratio
        ce = cs + chunk * spatial_ratio
        if split_dim == 2:
            images = images[:, :, :, cs:ce, :].contiguous()
        else:
            images = images[:, :, :, :, cs:ce].contiguous()

        return self._gather_uneven(images, sizes, world_size, split_dim)

    def _streaming_decode_dist_2d(
        self, zs, world_size_h, world_size_w, cur_rank_h, cur_rank_w, repeat_first_frame=False
    ):
        """2D-split streaming decode (mirrors decode_dist_2d)."""
        zs = zs.to(device=self.current_device(), dtype=self.dtype)
        total_h, total_w = zs.shape[2], zs.shape[3]
        chunk_h = total_h // world_size_h
        chunk_w = total_w // world_size_w
        padding_size = 2

        if cur_rank_h == 0:
            h_start, h_end = 0, chunk_h + 2 * padding_size
        elif cur_rank_h == world_size_h - 1:
            h_start, h_end = total_h - (chunk_h + 2 * padding_size), total_h
        else:
            h_start = cur_rank_h * chunk_h - padding_size
            h_end = (cur_rank_h + 1) * chunk_h + padding_size

        if cur_rank_w == 0:
            w_start, w_end = 0, chunk_w + 2 * padding_size
        elif cur_rank_w == world_size_w - 1:
            w_start, w_end = total_w - (chunk_w + 2 * padding_size), total_w
        else:
            w_start = cur_rank_w * chunk_w - padding_size
            w_end = (cur_rank_w + 1) * chunk_w + padding_size

        zs_chunk = zs[:, :, h_start:h_end, w_start:w_end].contiguous()
        images_chunk = self.model.decode_streaming_chunk(
            zs_chunk.unsqueeze(0), repeat_first_frame=repeat_first_frame
        ).clamp_(-1, 1)

        spatial_ratio = self.spatial_ratio
        if cur_rank_h == 0:
            dh_s, dh_e = 0, chunk_h * spatial_ratio
        elif cur_rank_h == world_size_h - 1:
            dh_s, dh_e = images_chunk.shape[3] - chunk_h * spatial_ratio, images_chunk.shape[3]
        else:
            dh_s = padding_size * spatial_ratio
            dh_e = images_chunk.shape[3] - padding_size * spatial_ratio

        if cur_rank_w == 0:
            dw_s, dw_e = 0, chunk_w * spatial_ratio
        elif cur_rank_w == world_size_w - 1:
            dw_s, dw_e = images_chunk.shape[4] - chunk_w * spatial_ratio, images_chunk.shape[4]
        else:
            dw_s = padding_size * spatial_ratio
            dw_e = images_chunk.shape[4] - padding_size * spatial_ratio

        images_chunk = images_chunk[:, :, :, dh_s:dh_e, dw_s:dw_e].contiguous()

        total_processes = world_size_h * world_size_w
        full_images = [torch.empty_like(images_chunk) for _ in range(total_processes)]
        dist.all_gather(full_images, images_chunk)
        self.device_synchronize()

        image_rows = []
        for h_idx in range(world_size_h):
            image_cols = [full_images[h_idx * world_size_w + w_idx] for w_idx in range(world_size_w)]
            image_rows.append(torch.cat(image_cols, dim=4))
        return torch.cat(image_rows, dim=3)

    def encode_video(self, vid):
        return self.model.encode_video(vid)

    def decode_video(self, vid_enc):
        return self.model.decode_video(vid_enc)

    def forward(
        self,
        sample: torch.Tensor,
        return_posterior: bool = True,
        generator: torch.Generator | None = None,
    ) -> DecoderOutput:
        scale = [self.mean, 1.0 / self.std]
        z = self.model.encode(sample, scale)
        dec = self.model.decode(z, scale).clamp_(-1, 1)

        if return_posterior:
            return DecoderOutput(sample=dec, posterior=z)
        else:
            return DecoderOutput(sample=dec)
