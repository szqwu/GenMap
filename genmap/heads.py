# The dense head is adapted from the DenseHead of VGGT-Omega
# (https://github.com/facebookresearch/vggt-omega), Copyright (c) Meta Platforms,
# Inc. and affiliates, released under the FAIR Noncommercial Research License.
# Its fusion blocks follow DPT (https://github.com/isl-org/DPT) and
# Depth-Anything-V2 (https://github.com/DepthAnything/Depth-Anything-V2).

"""Prediction heads of GenMap.

* ``TokenMLP`` reads a single camera or scale token.
* ``DensePixelShuffleHead`` turns four intermediate DiT feature maps into
  per-pixel depth, confidence and non-ambiguous-mask logits: DPT-style fusion up
  to 1/4 resolution, then a 1x1 projection and pixel shuffle to full resolution.
  Compared with VGGT-Omega's head it adds a mask output, supports other token
  footprints through ``fused_denom``, and starts every output from a constant.
"""

from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class TokenMLP(nn.Module):
    """LayerNorm -> Linear -> GELU -> Linear readout of a single token.

    The last layer is zero-initialized with ``init_bias`` so that the head starts
    from a fixed prior (identity rotation, nominal intrinsics, unit scale).
    """

    def __init__(self, dim: int, out_dim: int, hidden_mult: int = 4, init_bias=None):
        super().__init__()
        hidden = dim * int(hidden_mult)
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU(approximate="tanh")
        self.fc2 = nn.Linear(hidden, out_dim)
        nn.init.zeros_(self.fc2.weight)
        if init_bias is None:
            nn.init.zeros_(self.fc2.bias)
        else:
            with torch.no_grad():
                self.fc2.bias.copy_(torch.as_tensor(init_bias, dtype=self.fc2.bias.dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(self.norm(x))))


def make_sincos_pos_embed(embed_dim: int, pos: torch.Tensor, omega_0: float = 100) -> torch.Tensor:
    """1D sine-cosine embedding of a coordinate vector."""
    assert embed_dim % 2 == 0
    device = pos.device
    omega = torch.arange(
        embed_dim // 2,
        dtype=torch.float32 if device.type == "mps" else torch.double,
        device=device,
    )
    omega /= embed_dim / 2.0
    omega = 1.0 / omega_0**omega
    pos = pos.reshape(-1)
    out = torch.einsum("m,d->md", pos, omega)
    return torch.cat([torch.sin(out), torch.cos(out)], dim=1).float()


def position_grid_to_embed(pos_grid: torch.Tensor, embed_dim: int, omega_0: float = 100) -> torch.Tensor:
    """(H, W, 2) coordinate grid -> (H, W, embed_dim) sinusoidal embedding."""
    H, W, grid_dim = pos_grid.shape
    assert grid_dim == 2
    pos_flat = pos_grid.reshape(-1, grid_dim)
    emb_x = make_sincos_pos_embed(embed_dim // 2, pos_flat[:, 0], omega_0=omega_0)
    emb_y = make_sincos_pos_embed(embed_dim // 2, pos_flat[:, 1], omega_0=omega_0)
    return torch.cat([emb_x, emb_y], dim=-1).view(H, W, embed_dim)


def create_uv_grid(
    width: int,
    height: int,
    aspect_ratio: Optional[float] = None,
    dtype: Optional[torch.dtype] = None,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Normalized UV grid of shape (height, width, 2), spanning the image diagonal."""
    if aspect_ratio is None:
        aspect_ratio = float(width) / float(height)
    diag_factor = (aspect_ratio**2 + 1.0) ** 0.5
    span_x = aspect_ratio / diag_factor
    span_y = 1.0 / diag_factor
    left_x = -span_x * (width - 1) / width
    right_x = span_x * (width - 1) / width
    top_y = -span_y * (height - 1) / height
    bottom_y = span_y * (height - 1) / height
    x_coords = torch.linspace(left_x, right_x, steps=width, dtype=dtype, device=device)
    y_coords = torch.linspace(top_y, bottom_y, steps=height, dtype=dtype, device=device)
    uu, vv = torch.meshgrid(x_coords, y_coords, indexing="xy")
    return torch.stack((uu, vv), dim=-1)


def _resize_scales(patch_size: int, fused_denom: int) -> List[float]:
    """Per-tap resize factors that bring the first tap to 1/fused_denom resolution
    and each following tap to half the resolution of the previous one."""
    base = patch_size / float(fused_denom)
    scales = [base / (2**i) for i in range(4)]
    if scales[-1] < 0.5:
        raise ValueError(
            f"patch_size={patch_size} with fused_denom={fused_denom} is not supported."
        )
    return scales


def _make_resize_layer(channels: int, resize_scale: float) -> nn.Module:
    if resize_scale == 1.0:
        return nn.Identity()
    if resize_scale == 0.5:
        return nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1)
    upsample_scale = int(resize_scale)
    if float(upsample_scale) != resize_scale:
        raise ValueError(f"resize_scale must be 0.5, 1, or a positive integer; got {resize_scale}")
    return nn.ConvTranspose2d(
        channels, channels, kernel_size=upsample_scale, stride=upsample_scale, padding=0
    )


def _make_scratch(in_shape: Sequence[int], out_shape: int) -> nn.Module:
    scratch = nn.Module()
    for i, c in enumerate(in_shape):
        setattr(
            scratch,
            f"layer{i + 1}_rn",
            nn.Conv2d(c, out_shape, kernel_size=3, stride=1, padding=1, bias=False),
        )
    return scratch


class ResidualConvUnit(nn.Module):
    def __init__(self, features: int, activation: nn.Module) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(features, features, kernel_size=3, stride=1, padding=1, bias=True)
        self.conv2 = nn.Conv2d(features, features, kernel_size=3, stride=1, padding=1, bias=True)
        self.activation = activation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(self.activation(x))
        out = self.conv2(self.activation(out))
        return out + x


class FeatureFusionBlock(nn.Module):
    def __init__(self, features: int, activation: nn.Module, has_residual: bool = True) -> None:
        super().__init__()
        self.out_conv = nn.Conv2d(features, features, kernel_size=1, stride=1, padding=0, bias=True)
        self.has_residual = has_residual
        if has_residual:
            self.resConfUnit1 = ResidualConvUnit(features, activation)
        self.resConfUnit2 = ResidualConvUnit(features, activation)

    def forward(
        self,
        x: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
        size: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        output = x
        if self.has_residual:
            output = output + self.resConfUnit1(residual)
        output = self.resConfUnit2(output)
        if size is not None and tuple(output.shape[-2:]) != tuple(size):
            output = F.interpolate(output, size=size, mode="bilinear", align_corners=True)
        return self.out_conv(output)


class DensePixelShuffleHead(nn.Module):
    """Four (B, V*h*w, C) feature maps -> per-pixel depth, confidence, mask logits.

    Depth is ``exp`` of the raw output and confidence is ``1 + exp``, the
    activations MapAnything uses for its dense outputs.
    """

    def __init__(
        self,
        dim_in: int,
        patch_size: int,
        features: int = 256,
        out_channels: Sequence[int] = (256, 512, 1024, 1024),
        fused_denom: int = 4,
        depth_init_log_d: float = 0.0,
        conf_init_log_c: float = 0.0,
        mask_init_logit: float = 2.0,
        conf_clamp_max: float = 8.0,
    ) -> None:
        super().__init__()
        self.patch_size = int(patch_size)
        self.final_shuffle_factor = int(fused_denom)
        self.conf_clamp_max = float(conf_clamp_max)
        self.norm = nn.LayerNorm(dim_in, eps=1e-5)

        self.projects = nn.ModuleList(
            [nn.Conv2d(dim_in, oc, kernel_size=1, stride=1, padding=0) for oc in out_channels]
        )
        self.resize_layers = nn.ModuleList(
            [
                _make_resize_layer(oc, s)
                for oc, s in zip(out_channels, _resize_scales(self.patch_size, fused_denom))
            ]
        )

        self.scratch = _make_scratch(out_channels, features)
        self.scratch.refinenet1 = FeatureFusionBlock(features, nn.ReLU(inplace=False))
        self.scratch.refinenet2 = FeatureFusionBlock(features, nn.ReLU(inplace=False))
        self.scratch.refinenet3 = FeatureFusionBlock(features, nn.ReLU(inplace=False))
        self.scratch.refinenet4 = FeatureFusionBlock(
            features, nn.ReLU(inplace=False), has_residual=False
        )

        shuffle_ch = self.final_shuffle_factor**2
        self.proj = nn.Conv2d(features, shuffle_ch, kernel_size=1, bias=True)
        self.proj_conf = nn.Conv2d(features, shuffle_ch, kernel_size=1, bias=True)
        self.proj_mask = nn.Conv2d(features, shuffle_ch, kernel_size=1, bias=True)
        for head, bias in (
            (self.proj, depth_init_log_d),
            (self.proj_conf, conf_init_log_c),
            (self.proj_mask, mask_init_logit),
        ):
            nn.init.zeros_(head.weight)
            nn.init.constant_(head.bias, float(bias))

    def _apply_pos_embed(self, x: torch.Tensor, width: int, height: int, ratio: float = 0.1):
        pos_embed = create_uv_grid(
            x.shape[-1], x.shape[-2], aspect_ratio=width / height, dtype=x.dtype, device=x.device
        )
        pos_embed = position_grid_to_embed(pos_embed, x.shape[1]).to(x.dtype) * ratio
        return x + pos_embed.permute(2, 0, 1)[None].expand(x.shape[0], -1, -1, -1)

    def _scratch_forward(self, features: List[torch.Tensor]) -> torch.Tensor:
        l1 = self.scratch.layer1_rn(features[0])
        l2 = self.scratch.layer2_rn(features[1])
        l3 = self.scratch.layer3_rn(features[2])
        l4 = self.scratch.layer4_rn(features[3])
        out = self.scratch.refinenet4(l4, size=l3.shape[2:])
        out = self.scratch.refinenet3(out, l3, size=l2.shape[2:])
        out = self.scratch.refinenet2(out, l2, size=l1.shape[2:])
        return self.scratch.refinenet1(out, l1, size=l1.shape[2:])

    def forward(
        self,
        taps: Sequence[torch.Tensor],
        num_views: int,
        grid_hw: Tuple[int, int],
        image_hw: Tuple[int, int],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns depth, confidence and mask logits, each (B, num_views, H, W)."""
        h, w = grid_hw
        H, W = image_hw
        if H != h * self.patch_size or W != w * self.patch_size:
            raise ValueError(
                f"A {h}x{w} token grid with {self.patch_size}-pixel patches does not "
                f"cover a {H}x{W} image."
            )
        B = taps[0].shape[0]

        multi_scale = []
        for i, x in enumerate(taps):
            x = self.norm(x.reshape(B * num_views, h * w, x.shape[-1]).float())
            x = x.permute(0, 2, 1).reshape(B * num_views, -1, h, w)
            x = self.projects[i](x)
            x = self._apply_pos_embed(x, W, H)
            multi_scale.append(self.resize_layers[i](x))

        fused = self._apply_pos_embed(self._scratch_forward(multi_scale), W, H)

        outs = []
        for head in (self.proj, self.proj_conf, self.proj_mask):
            o = F.pixel_shuffle(head(fused), self.final_shuffle_factor)
            outs.append(o.reshape(B, num_views, H, W))
        raw_depth, raw_conf, mask_logits = outs

        depth = torch.exp(raw_depth.clamp(-8.0, 8.0))
        conf = 1.0 + torch.exp(raw_conf.clamp(max=self.conf_clamp_max))
        return depth, conf, mask_logits
