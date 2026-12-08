# Adapted from DiffSynth-Studio (https://github.com/modelscope/DiffSynth-Studio),
# licensed under the Apache License, Version 2.0.

"""Encoders of the Wan2.1 and Wan2.2 video VAEs.

GenMap encodes every view as its own single-frame clip and never decodes, so
only the encoder is kept, without the temporal cache used for long videos.
Parameter names follow the official checkpoints.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

# Per-channel latent statistics used by Wan to normalize the VAE latents.
WAN21_LATENT_MEAN = [
    -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
    0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
]
WAN21_LATENT_STD = [
    2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
    3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160,
]
WAN22_LATENT_MEAN = [
    -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557,
    -0.1382, 0.0542, 0.2813, 0.0891, 0.1570, -0.0098, 0.0375, -0.1825,
    -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108, -0.2158, 0.2502,
    -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.1230,
    -0.0313, -0.1649, 0.0117, 0.0723, -0.2839, -0.2083, -0.0520, 0.3748,
    0.0152, 0.1957, 0.1433, -0.2944, 0.3573, -0.0548, -0.1681, -0.0667,
]
WAN22_LATENT_STD = [
    0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013,
    0.8158, 1.0344, 0.5894, 1.0901, 0.6885, 0.6165, 0.8454, 0.4978,
    0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
    0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093,
    0.5709, 0.6065, 0.6415, 0.4944, 0.5726, 1.2042, 0.5458, 1.6887,
    0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
]


class CausalConv3d(nn.Conv3d):
    """3D convolution padded only towards the past along time."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._padding = (
            self.padding[2], self.padding[2],
            self.padding[1], self.padding[1],
            2 * self.padding[0], 0,
        )
        self.padding = (0, 0, 0)

    def forward(self, x):
        return super().forward(F.pad(x, self._padding))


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
        dim = 1 if self.channel_first else -1
        return F.normalize(x, dim=dim) * self.scale * self.gamma + self.bias


class Downsample(nn.Module):
    """Spatial 2x downsampling. The temporal part of the official 'downsample3d'
    layers has no effect on a single frame and is not built."""

    def __init__(self, dim):
        super().__init__()
        self.resample = nn.Sequential(
            nn.ZeroPad2d((0, 1, 0, 1)), nn.Conv2d(dim, dim, 3, stride=(2, 2))
        )

    def forward(self, x):
        t = x.shape[2]
        x = rearrange(x, "b c t h w -> (b t) c h w")
        x = self.resample(x)
        return rearrange(x, "(b t) c h w -> b c t h w", t=t)


class ResidualBlock(nn.Module):
    def __init__(self, in_dim, out_dim, dropout=0.0):
        super().__init__()
        self.residual = nn.Sequential(
            RMS_norm(in_dim, images=False),
            nn.SiLU(),
            CausalConv3d(in_dim, out_dim, 3, padding=1),
            RMS_norm(out_dim, images=False),
            nn.SiLU(),
            nn.Dropout(dropout),
            CausalConv3d(out_dim, out_dim, 3, padding=1),
        )
        self.shortcut = (
            CausalConv3d(in_dim, out_dim, 1) if in_dim != out_dim else nn.Identity()
        )

    def forward(self, x):
        return self.residual(x) + self.shortcut(x)


class AttentionBlock(nn.Module):
    """Single-head spatial self-attention."""

    def __init__(self, dim):
        super().__init__()
        self.norm = RMS_norm(dim)
        self.to_qkv = nn.Conv2d(dim, dim * 3, 1)
        self.proj = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        identity = x
        b, c, t, h, w = x.size()
        x = rearrange(x, "b c t h w -> (b t) c h w")
        x = self.norm(x)
        q, k, v = (
            self.to_qkv(x)
            .reshape(b * t, 1, c * 3, -1)
            .permute(0, 1, 3, 2)
            .contiguous()
            .chunk(3, dim=-1)
        )
        x = F.scaled_dot_product_attention(q, k, v)
        x = x.squeeze(1).permute(0, 2, 1).reshape(b * t, c, h, w)
        x = self.proj(x)
        x = rearrange(x, "(b t) c h w-> b c t h w", t=t)
        return x + identity


class AvgDown3D(nn.Module):
    def __init__(self, in_channels, out_channels, factor_t, factor_s=1):
        super().__init__()
        self.out_channels = out_channels
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = factor_t * factor_s * factor_s
        assert in_channels * self.factor % out_channels == 0
        self.group_size = in_channels * self.factor // out_channels

    def forward(self, x):
        pad_t = (self.factor_t - x.shape[2] % self.factor_t) % self.factor_t
        x = F.pad(x, (0, 0, 0, 0, pad_t, 0))
        B, C, T, H, W = x.shape
        ft, fs = self.factor_t, self.factor_s
        x = x.view(B, C, T // ft, ft, H // fs, fs, W // fs, fs)
        x = x.permute(0, 1, 3, 5, 7, 2, 4, 6).contiguous()
        x = x.view(B, C * self.factor, T // ft, H // fs, W // fs)
        x = x.view(B, self.out_channels, self.group_size, T // ft, H // fs, W // fs)
        return x.mean(dim=2)


class DownResidualBlock(nn.Module):
    def __init__(self, in_dim, out_dim, dropout, mult, temporal_downsample, down_flag):
        super().__init__()
        self.avg_shortcut = AvgDown3D(
            in_dim,
            out_dim,
            factor_t=2 if temporal_downsample else 1,
            factor_s=2 if down_flag else 1,
        )
        downsamples = []
        for _ in range(mult):
            downsamples.append(ResidualBlock(in_dim, out_dim, dropout))
            in_dim = out_dim
        if down_flag:
            downsamples.append(Downsample(out_dim))
        self.downsamples = nn.Sequential(*downsamples)

    def forward(self, x):
        return self.downsamples(x) + self.avg_shortcut(x)


class Encoder3d(nn.Module):
    """Wan2.1 VAE encoder (8x spatial downsampling)."""

    def __init__(self, dim=96, z_dim=32, dim_mult=(1, 2, 4, 4), num_res_blocks=2):
        super().__init__()
        dims = [dim * u for u in [1] + list(dim_mult)]
        self.conv1 = CausalConv3d(3, dims[0], 3, padding=1)
        downsamples = []
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            for _ in range(num_res_blocks):
                downsamples.append(ResidualBlock(in_dim, out_dim))
                in_dim = out_dim
            if i != len(dim_mult) - 1:
                downsamples.append(Downsample(out_dim))
        self.downsamples = nn.Sequential(*downsamples)
        self.middle = nn.Sequential(
            ResidualBlock(out_dim, out_dim),
            AttentionBlock(out_dim),
            ResidualBlock(out_dim, out_dim),
        )
        self.head = nn.Sequential(
            RMS_norm(out_dim, images=False),
            nn.SiLU(),
            CausalConv3d(out_dim, z_dim, 3, padding=1),
        )

    def forward(self, x):
        return self.head(self.middle(self.downsamples(self.conv1(x))))


class Encoder3d38(nn.Module):
    """Wan2.2 VAE encoder (16x spatial downsampling, after a 2x2 patchify)."""

    def __init__(
        self,
        dim=160,
        z_dim=96,
        dim_mult=(1, 2, 4, 4),
        num_res_blocks=2,
        temporal_downsample=(False, True, True),
    ):
        super().__init__()
        dims = [dim * u for u in [1] + list(dim_mult)]
        self.conv1 = CausalConv3d(12, dims[0], 3, padding=1)
        downsamples = []
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            downsamples.append(
                DownResidualBlock(
                    in_dim,
                    out_dim,
                    dropout=0.0,
                    mult=num_res_blocks,
                    temporal_downsample=(
                        temporal_downsample[i] if i < len(temporal_downsample) else False
                    ),
                    down_flag=i != len(dim_mult) - 1,
                )
            )
        self.downsamples = nn.Sequential(*downsamples)
        self.middle = nn.Sequential(
            ResidualBlock(out_dim, out_dim),
            AttentionBlock(out_dim),
            ResidualBlock(out_dim, out_dim),
        )
        self.head = nn.Sequential(
            RMS_norm(out_dim, images=False),
            nn.SiLU(),
            CausalConv3d(out_dim, z_dim, 3, padding=1),
        )

    def forward(self, x):
        return self.head(self.middle(self.downsamples(self.conv1(x))))


class WanVAEEncoder(nn.Module):
    """Maps images in [-1, 1] to normalized Wan latents, one latent frame per image.

    ``z_dim=16`` builds the Wan2.1 VAE encoder (8x downsampling), ``z_dim=48`` the
    Wan2.2 one (16x downsampling).
    """

    def __init__(self, z_dim=16):
        super().__init__()
        self.z_dim = z_dim
        if z_dim == 16:
            self.patch_size = 1
            self.encoder = Encoder3d(dim=96, z_dim=2 * z_dim)
            mean, std = WAN21_LATENT_MEAN, WAN21_LATENT_STD
        elif z_dim == 48:
            self.patch_size = 2
            self.encoder = Encoder3d38(dim=160, z_dim=2 * z_dim)
            mean, std = WAN22_LATENT_MEAN, WAN22_LATENT_STD
        else:
            raise ValueError(f"Unsupported VAE latent size {z_dim}")
        self.conv1 = CausalConv3d(2 * z_dim, 2 * z_dim, 1)
        self.spatial_stride = 8 * self.patch_size
        self.register_buffer("latent_mean", torch.tensor(mean), persistent=False)
        self.register_buffer(
            "latent_inv_std", 1.0 / torch.tensor(std), persistent=False
        )

    @torch.no_grad()
    def forward(self, images):
        """(B, 3, H, W) images in [-1, 1] -> (B, z_dim, 1, H / s, W / s) latents."""
        x = images.unsqueeze(2)
        if self.patch_size > 1:
            p = self.patch_size
            x = rearrange(x, "b c f (h q) (w r) -> b (c r q) f h w", q=p, r=p)
        mu = self.conv1(self.encoder(x)).chunk(2, dim=1)[0]
        mean = self.latent_mean.to(mu.dtype).view(1, -1, 1, 1, 1)
        inv_std = self.latent_inv_std.to(mu.dtype).view(1, -1, 1, 1, 1)
        return (mu - mean) * inv_std
