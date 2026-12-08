"""Camera helpers."""

import torch
import torch.nn.functional as F

from mapanything.utils.geometry import rotation_matrix_to_quaternion  # noqa: F401


def rotation_6d_to_matrix(d6: torch.Tensor) -> torch.Tensor:
    """(..., 6) -> (..., 3, 3) rotation via Gram-Schmidt on the first two rows."""
    a1, a2 = d6[..., :3], d6[..., 3:]
    b1 = F.normalize(a1, dim=-1)
    b2 = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = F.normalize(b2, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-2)


def intrinsics_from_params(p: torch.Tensor, H: int, W: int) -> torch.Tensor:
    """(B, 4) [log(fx/W), log(fy/H), cx/W - 0.5, cy/H - 0.5] -> (B, 3, 3) pinhole K."""
    p = p.float()
    K = torch.zeros(p.shape[0], 3, 3, device=p.device, dtype=p.dtype)
    K[:, 0, 0] = float(W) * torch.exp(p[:, 0].clamp(-4.0, 4.0))
    K[:, 1, 1] = float(H) * torch.exp(p[:, 1].clamp(-4.0, 4.0))
    K[:, 0, 2] = float(W) * (p[:, 2] + 0.5)
    K[:, 1, 2] = float(H) * (p[:, 3] + 0.5)
    K[:, 2, 2] = 1.0
    return K


def pixel_ray_dirs(K: torch.Tensor, H: int, W: int) -> torch.Tensor:
    """(B, 3, 3) intrinsics -> (B, H, W, 3) unit ray directions in the camera frame."""
    K = K.float()
    B = K.shape[0]
    v, u = torch.meshgrid(
        torch.arange(H, device=K.device, dtype=torch.float32),
        torch.arange(W, device=K.device, dtype=torch.float32),
        indexing="ij",
    )
    u = u.reshape(1, H, W).expand(B, H, W)
    v = v.reshape(1, H, W).expand(B, H, W)
    x = (u - K[:, 0, 2].view(B, 1, 1)) / K[:, 0, 0].view(B, 1, 1)
    y = (v - K[:, 1, 2].view(B, 1, 1)) / K[:, 1, 1].view(B, 1, 1)
    d = torch.stack([x, y, torch.ones_like(x)], dim=-1)
    return d / d.norm(dim=-1, keepdim=True).clamp_min(1e-8)
