"""GenMap: feed-forward multi-view 3D reconstruction from a video diffusion transformer.

Every input view is encoded by the Wan VAE into one latent frame, and the latent
frames are processed together by the pretrained Wan DiT in a single forward pass
at diffusion timestep 0, conditioned on the empty-prompt text embedding. Learnable
camera tokens (one per view) and a scale token are appended to the sequence. From
the last block they are decoded into camera poses, intrinsics and a metric scale,
while a dense head reads four intermediate blocks and predicts per-pixel depth,
confidence and a non-ambiguous mask. The outputs follow MapAnything's factored
scene representation, so the model trains with MapAnything's losses as is.
"""

import os
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from einops import rearrange

from genmap.heads import DensePixelShuffleHead, TokenMLP
from genmap.utils import (
    intrinsics_from_params,
    pixel_ray_dirs,
    rotation_6d_to_matrix,
    rotation_matrix_to_quaternion,
)
from genmap.wan.dit import (
    WanDiT,
    precompute_freqs_cis_3d,
    rope_frequencies,
    sinusoidal_embedding_1d,
)
from genmap.wan.vae import WanVAEEncoder
from genmap.weights import (
    load_empty_prompt_context,
    load_wan_dit_state_dict,
    load_wan_vae_state_dict,
)

# Configurations of the released models.
GENMAP_CONFIGS = {
    "genmap_14b": dict(
        backbone="Wan2.1-T2V-14B",
        num_layers=40,
        dim=5120,
        num_heads=40,
        ffn_dim=13824,
        in_dim=16,
        vae_z_dim=16,
        dense_head_taps=[7, 19, 29, 39],
        token_mlp_hidden_mult=2,
        lora_rank=256,
    ),
    "genmap_1_3b": dict(
        backbone="Wan2.1-T2V-1.3B",
        num_layers=30,
        dim=1536,
        num_heads=12,
        ffn_dim=8960,
        in_dim=16,
        vae_z_dim=16,
        dense_head_taps=[5, 14, 21, 29],
        token_mlp_hidden_mult=4,
        lora_rank=0,
    ),
    "genmap_5b": dict(
        backbone="Wan2.2-TI2V-5B",
        num_layers=30,
        dim=3072,
        num_heads=24,
        ffn_dim=14336,
        in_dim=48,
        vae_z_dim=48,
        dense_head_taps=[5, 14, 21, 29],
        token_mlp_hidden_mult=4,
        lora_rank=0,
        # The Wan2.2 VAE downsamples by 16, so images are upsampled 2x before
        # encoding to get the same token grid as the Wan2.1 models.
        input_upsample=2,
    ),
}

# Initial outputs of the zero-initialized heads.
_IDENTITY_ROT6D = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
_INIT_INTRINSICS = [-1.24, -0.69, 0.0, 0.0]  # log(fx/W), log(fy/H), cx/W - 0.5, cy/H - 0.5
_INIT_LOG_SCALE = 0.70
_INIT_LOG_DEPTH = 0.0
_INIT_LOG_CONF = 0.0
_INIT_MASK_LOGIT = 2.0

_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


class GenMap(nn.Module):
    def __init__(
        self,
        backbone: str = "Wan2.1-T2V-14B",
        num_layers: int = 40,
        dim: int = 5120,
        num_heads: int = 40,
        ffn_dim: int = 13824,
        in_dim: int = 16,
        vae_z_dim: int = 16,
        dense_head_taps: Sequence[int] = (7, 19, 29, 39),
        dense_head_features: int = 256,
        dense_head_fused_denom: int = 4,
        token_mlp_hidden_mult: int = 2,
        input_upsample: int = 1,
        lora_rank: int = 256,
        lora_alpha: Optional[float] = None,
        freq_dim: int = 256,
        text_dim: int = 4096,
        text_len: int = 512,
        eps: float = 1e-6,
        compute_dtype: str = "bfloat16",
        gradient_checkpointing: bool = True,
        model_root: Optional[str] = None,
    ) -> None:
        """
        Args:
            backbone: Name of the pretrained Wan model, e.g. ``Wan2.1-T2V-14B``.
                Its weights are read from ``<model_root>/<backbone>`` and
                downloaded from the Hugging Face Hub if missing.
            dense_head_taps: Indices of the four DiT blocks read by the dense head.
            input_upsample: Factor by which images are upsampled before the VAE.
            lora_rank: Rank of the LoRA adapters on the DiT blocks; 0 fine-tunes
                the full DiT.
            model_root: Directory of the pretrained backbones. Defaults to
                ``$GENMAP_MODEL_ROOT`` or ``./models``.
        """
        super().__init__()
        self.compute_dtype = _DTYPES[compute_dtype]
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.freq_dim = freq_dim
        self.input_upsample = int(input_upsample)
        self.lora_rank = int(lora_rank)
        self.lora_alpha = float(lora_alpha) if lora_alpha is not None else float(lora_rank)
        self.gradient_checkpointing = gradient_checkpointing
        self.dense_head_taps = [int(t) for t in dense_head_taps]
        if len(self.dense_head_taps) != 4:
            raise ValueError("dense_head_taps needs exactly four block indices.")
        model_root = model_root or os.environ.get("GENMAP_MODEL_ROOT", "models")

        # Pretrained Wan DiT. The modules are created without memory and filled
        # with the checkpoint weights, cast to the compute dtype.
        with torch.device("meta"):
            dit = WanDiT(
                dim=dim,
                num_heads=num_heads,
                ffn_dim=ffn_dim,
                num_layers=num_layers,
                in_dim=in_dim,
                freq_dim=freq_dim,
                text_dim=text_dim,
                eps=eps,
            )
        dit.load_state_dict(
            load_wan_dit_state_dict(backbone, model_root, self.compute_dtype),
            strict=True,
            assign=True,
        )
        self.patch_embedding = dit.patch_embedding
        self.text_embedding = dit.text_embedding
        self.time_embedding = dit.time_embedding
        self.time_projection = dit.time_projection
        self.blocks = dit.blocks

        # Frozen VAE encoder for the input images.
        self.vae = WanVAEEncoder(z_dim=vae_z_dim)
        self.vae.load_state_dict(load_wan_vae_state_dict(backbone, model_root, self.vae))
        self.vae.to(self.compute_dtype).eval().requires_grad_(False)

        # Each DiT token covers this many pixels of the input image.
        token_pixels = self.vae.spatial_stride * 2
        if token_pixels % self.input_upsample:
            raise ValueError(f"input_upsample must divide {token_pixels}.")
        self.patch_size = token_pixels // self.input_upsample

        # Dense head on four intermediate blocks.
        self.depth_head = DensePixelShuffleHead(
            dim_in=dim,
            patch_size=self.patch_size,
            features=dense_head_features,
            fused_denom=dense_head_fused_denom,
            depth_init_log_d=_INIT_LOG_DEPTH,
            conf_init_log_c=_INIT_LOG_CONF,
            mask_init_logit=_INIT_MASK_LOGIT,
        )

        # Camera tokens: slot 0 for the reference view, slot 1 shared by all
        # other views. One scale token for the scene.
        self.cam_tokens = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)
        self.scale_token = nn.Parameter(torch.randn(1, 1, dim) / dim**0.5)
        self.extra_norm = nn.LayerNorm(dim)
        self.pose_head = TokenMLP(
            dim, 9, token_mlp_hidden_mult, init_bias=_IDENTITY_ROT6D + [0.0, 0.0, 0.0]
        )
        self.intrinsics_head = TokenMLP(
            dim, 4, token_mlp_hidden_mult, init_bias=_INIT_INTRINSICS
        )
        self.scale_head = TokenMLP(dim, 1, token_mlp_hidden_mult, init_bias=[_INIT_LOG_SCALE])

        # Learnable RoPE positions of the camera and scale tokens, as fractions of
        # the token grid: a shared (h, w) position, and the scale token's position
        # along the view axis. Camera token v sits at view index v.
        self.token_pos_hw = nn.Parameter(torch.tensor([0.5, 0.5]))
        self.scale_pos_f = nn.Parameter(torch.tensor([0.5]))

        # Empty-prompt UMT5 embedding used as the cross-attention context.
        self.register_buffer(
            "empty_context",
            load_empty_prompt_context(text_len).to(self.compute_dtype),
            persistent=False,
        )

        # RoPE tables for the image tokens and base frequencies for the
        # continuous positions of the extra tokens.
        f_freqs, h_freqs, w_freqs = precompute_freqs_cis_3d(self.head_dim)
        self.register_buffer("freqs_f", f_freqs, persistent=False)
        self.register_buffer("freqs_h", h_freqs, persistent=False)
        self.register_buffer("freqs_w", w_freqs, persistent=False)
        d_h = self.head_dim // 3
        d_f = self.head_dim - 2 * d_h
        for axis, d in (("f", d_f), ("h", d_h), ("w", d_h)):
            self.register_buffer(f"rope_base_{axis}", rope_frequencies(d), persistent=False)

        if self.lora_rank > 0:
            self._apply_lora()

    @classmethod
    def from_config(cls, name: str, **overrides) -> "GenMap":
        """Builds one of the models in ``GENMAP_CONFIGS``."""
        return cls(**{**GENMAP_CONFIGS[name], **overrides})

    # ------------------------------------------------------------------ LoRA

    def _trainable_prefixes(self) -> tuple:
        """Parameters that are trained (and saved) besides the LoRA adapters."""
        return (
            "depth_head.",
            "cam_tokens",
            "scale_token",
            "extra_norm.",
            "pose_head.",
            "intrinsics_head.",
            "scale_head.",
            "token_pos_hw",
            "scale_pos_f",
        )

    def _apply_lora(self) -> None:
        """Freezes the DiT and adds LoRA adapters to its attention and MLP layers."""
        from peft import LoraConfig, inject_adapter_in_model

        for module in (
            self.patch_embedding,
            self.text_embedding,
            self.time_embedding,
            self.time_projection,
            self.blocks,
        ):
            module.requires_grad_(False)
        targets = []
        for i in range(len(self.blocks)):
            targets += [f"blocks.{i}.self_attn.{m}" for m in ("q", "k", "v", "o")]
            targets += [f"blocks.{i}.ffn.0", f"blocks.{i}.ffn.2"]
        config = LoraConfig(
            r=self.lora_rank,
            lora_alpha=self.lora_alpha,
            lora_dropout=0.0,
            bias="none",
            target_modules=targets,
            init_lora_weights=True,
        )
        inject_adapter_in_model(config, self)

    def checkpoint_state_dict(self) -> Dict[str, torch.Tensor]:
        """State dict without the frozen weights that are rebuilt on construction:
        the VAE always, and the pretrained DiT when it is adapted with LoRA."""
        state = self.state_dict()
        keep = self._trainable_prefixes()
        for k in list(state):
            if k.startswith("vae."):
                del state[k]
            elif self.lora_rank > 0 and "lora_" not in k and not k.startswith(keep):
                del state[k]
        return state

    # --------------------------------------------------------------- forward

    def _encode_views(self, views: List[Dict[str, torch.Tensor]]) -> torch.Tensor:
        """Images in [0, 1] -> (B, C, num_views, h, w) VAE latents, one frame per view."""
        device = self.extra_norm.weight.device
        latents = []
        for view in views:
            img = view["img"].to(device)
            if self.input_upsample > 1:
                img = F.interpolate(
                    img.float(),
                    scale_factor=self.input_upsample,
                    mode="bicubic",
                    align_corners=False,
                ).clamp(0.0, 1.0)
            img = img.to(self.compute_dtype) * 2.0 - 1.0
            latents.append(self.vae(img))
        return torch.cat(latents, dim=2)

    def _rope(self, num_views: int, h: int, w: int, device) -> torch.Tensor:
        """RoPE rotations of the full sequence: image tokens, camera tokens, scale token."""
        img = []
        for f in range(num_views):
            img.append(
                torch.cat(
                    [
                        self.freqs_f[f].view(1, 1, -1).expand(h, w, -1),
                        self.freqs_h[:h].view(h, 1, -1).expand(h, w, -1),
                        self.freqs_w[:w].view(1, w, -1).expand(h, w, -1),
                    ],
                    dim=-1,
                ).reshape(h * w, 1, -1)
            )

        # The extra tokens sit at continuous positions, so their rotations are
        # computed as exp(i * pos * omega), which is differentiable in pos.
        def polar(pos, base):
            angle = pos.double() * base
            return torch.polar(torch.ones_like(angle), angle)

        pos_f = [torch.tensor(float(v), device=device) for v in range(num_views)]
        pos_f.append(self.scale_pos_f[0] * (num_views - 1))
        pos_h = self.token_pos_hw[0] * (h - 1)
        pos_w = self.token_pos_hw[1] * (w - 1)
        extra = [
            torch.cat(
                [
                    polar(pf, self.rope_base_f),
                    polar(pos_h, self.rope_base_h),
                    polar(pos_w, self.rope_base_w),
                ],
                dim=-1,
            )
            for pf in pos_f
        ]
        extra = torch.stack(extra, dim=0).unsqueeze(1)
        return torch.cat(img + [extra], dim=0).to(device)

    def _run_dit(self, latents: torch.Tensor):
        """Runs the DiT once at timestep 0 on the image tokens plus the extra tokens.

        Returns the four tapped image-token features, the normalized camera and
        scale tokens from the last block, and the token grid size.
        """
        x = self.patch_embedding(latents.to(self.compute_dtype))
        num_views, h, w = x.shape[2:]
        x = rearrange(x, "b c f h w -> b (f h w) c").contiguous()
        B, n_img = x.shape[:2]
        device = x.device

        extra = [self.cam_tokens[:, :1], self.cam_tokens[:, 1:2].expand(1, num_views - 1, -1)]
        extra = torch.cat(extra + [self.scale_token], dim=1)
        x = torch.cat([x, extra.to(x.dtype).expand(B, -1, -1)], dim=1)

        context = self.text_embedding(self.empty_context).expand(B, -1, -1).contiguous()
        timestep = torch.zeros(B, device=device)
        t = self.time_embedding(
            sinusoidal_embedding_1d(self.freq_dim, timestep).to(self.compute_dtype)
        )
        t_mod = self.time_projection(t).unflatten(1, (6, self.dim))
        freqs = self._rope(num_views, h, w, device)

        taps = []
        checkpointing = self.gradient_checkpointing and self.training
        for i, block in enumerate(self.blocks):
            if checkpointing:
                x = torch.utils.checkpoint.checkpoint(
                    block, x, context, t_mod, freqs, use_reentrant=False
                )
            else:
                x = block(x, context, t_mod, freqs)
            taps.extend([x[:, :n_img]] * self.dense_head_taps.count(i))

        tokens = self.extra_norm(x[:, n_img:].float())
        return taps, tokens, (num_views, h, w)

    def _decode_cameras(self, tokens: torch.Tensor, H: int, W: int):
        """Camera and scale tokens -> rotations, translations, intrinsics, rays, scale."""
        num_views = tokens.shape[1] - 1
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            tokens = tokens.float()
            cams = {"rot": [], "trans": [], "intrinsics": [], "ray_directions": []}
            for v in range(num_views):
                pose = self.pose_head(tokens[:, v])
                K = intrinsics_from_params(self.intrinsics_head(tokens[:, v]), H, W)
                cams["rot"].append(rotation_6d_to_matrix(pose[:, :6]))
                cams["trans"].append(pose[:, 6:])
                cams["intrinsics"].append(K)
                cams["ray_directions"].append(pixel_ray_dirs(K, H, W))
            cams["log_s"] = self.scale_head(tokens[:, -1])
            cams["s"] = torch.exp(cams["log_s"].clamp(-8.0, 8.0))
        return cams

    def forward(self, views: List[Dict[str, torch.Tensor]]) -> List[Dict[str, torch.Tensor]]:
        """
        Args:
            views: One dict per view with ``img``, a (B, 3, H, W) image in [0, 1].
                The first view is the reference view. H and W must be multiples
                of 16.

        Returns:
            One dict per view, in the reference view's camera frame and metric
            units:
              pts3d (B, H, W, 3), pts3d_cam (B, H, W, 3), depth_along_ray (B, H, W, 1),
              ray_directions (B, H, W, 3), camera_intrinsics (B, 3, 3),
              cam_quats (B, 4, xyzw, camera to world), cam_trans (B, 3),
              metric_scaling_factor (B, 1), conf (B, H, W),
              non_ambiguous_mask_logits (B, H, W), non_ambiguous_mask (B, H, W).
        """
        H, W = views[0]["img"].shape[-2:]
        taps, tokens, (num_views, h, w) = self._run_dit(self._encode_views(views))
        cams = self._decode_cameras(tokens, H, W)

        # The dense head follows the ambient autocast during training and runs in
        # full precision at inference.
        if self.training:
            depth, conf, mask_logits = self.depth_head(taps, num_views, (h, w), (H, W))
        else:
            with torch.autocast(device_type=tokens.device.type, enabled=False):
                depth, conf, mask_logits = self.depth_head(taps, num_views, (h, w), (H, W))

        s = cams["s"]
        preds = []
        for v in range(num_views):
            R = cams["rot"][v]
            trans = cams["trans"][v] * s
            d = depth[:, v].unsqueeze(-1) * s.view(-1, 1, 1, 1)
            pts_cam = d * cams["ray_directions"][v]
            pts3d = torch.einsum("bij,bhwj->bhwi", R, pts_cam) + trans.view(-1, 1, 1, 3)
            preds.append(
                {
                    "pts3d": pts3d,
                    "pts3d_cam": pts_cam,
                    "depth_along_ray": d,
                    "ray_directions": cams["ray_directions"][v],
                    "camera_intrinsics": cams["intrinsics"][v],
                    "cam_quats": rotation_matrix_to_quaternion(R),
                    "cam_trans": trans,
                    "metric_scaling_factor": s,
                    "conf": conf[:, v],
                    "non_ambiguous_mask_logits": mask_logits[:, v],
                    "non_ambiguous_mask": torch.sigmoid(mask_logits[:, v]) > 0.5,
                }
            )
        return preds
