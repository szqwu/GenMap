"""Input loading and output export for inference."""

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from PIL import Image

from mapanything.utils.geometry import quaternion_to_rotation_matrix


def load_images(paths: Sequence[str], size: Tuple[int, int] = (512, 288)) -> List[Dict]:
    """Loads images as model inputs.

    Each image is resized to cover ``size`` = (width, height) and center-cropped.
    Returns one dict per view with ``img``, a (1, 3, H, W) tensor in [0, 1].
    """
    W, H = size
    if W % 16 or H % 16:
        raise ValueError("Width and height must be multiples of 16.")
    views = []
    for path in paths:
        im = Image.open(path).convert("RGB")
        scale = max(W / im.width, H / im.height)
        new_size = (max(W, math.ceil(im.width * scale)), max(H, math.ceil(im.height * scale)))
        resample = Image.LANCZOS if scale < 1 else Image.BICUBIC
        im = im.resize(new_size, resample=resample)
        left, top = (new_size[0] - W) // 2, (new_size[1] - H) // 2
        im = im.crop((left, top, left + W, top + H))
        img = torch.from_numpy(np.array(im)).permute(2, 0, 1).float().div(255.0)
        views.append({"img": img.unsqueeze(0)})
    return views


def predictions_to_numpy(views: List[Dict], preds: List[Dict], batch_index: int = 0) -> Dict:
    """Stacks the per-view predictions of one sample into numpy arrays.

    Returns images (N, H, W, 3) uint8, pts3d (N, H, W, 3), depth (N, H, W),
    conf (N, H, W), mask (N, H, W), intrinsics (N, 3, 3) and camera_poses
    (N, 4, 4, camera to world, OpenCV convention). Points and poses are in the
    frame of the first camera, in meters.
    """
    b = batch_index
    out = {k: [] for k in ("images", "pts3d", "depth", "conf", "mask", "intrinsics", "camera_poses")}
    for view, pred in zip(views, preds):
        img = view["img"][b].permute(1, 2, 0).float().cpu().numpy()
        out["images"].append((img * 255).round().clip(0, 255).astype(np.uint8))
        out["pts3d"].append(pred["pts3d"][b].float().cpu().numpy())
        out["depth"].append(pred["depth_along_ray"][b, ..., 0].float().cpu().numpy())
        out["conf"].append(pred["conf"][b].float().cpu().numpy())
        out["mask"].append(pred["non_ambiguous_mask"][b].cpu().numpy())
        out["intrinsics"].append(pred["camera_intrinsics"][b].float().cpu().numpy())
        pose = np.eye(4, dtype=np.float32)
        pose[:3, :3] = quaternion_to_rotation_matrix(pred["cam_quats"][b : b + 1].float())[0].cpu().numpy()
        pose[:3, 3] = pred["cam_trans"][b].float().cpu().numpy()
        out["camera_poses"].append(pose)
    return {k: np.stack(v) for k, v in out.items()}


def save_point_cloud(path: str, outputs: Dict, conf_percentile: float = 10.0) -> int:
    """Writes the predicted points as a colored binary PLY file.

    Keeps points inside the predicted non-ambiguous mask whose confidence is
    above the given percentile. Returns the number of points written.
    """
    keep = outputs["mask"]
    if conf_percentile > 0:
        keep = keep & (outputs["conf"] >= np.percentile(outputs["conf"], conf_percentile))
    points = outputs["pts3d"][keep].astype(np.float32)
    colors = outputs["images"][keep].astype(np.uint8)
    vertex = np.empty(
        len(points),
        dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")],
    )
    vertex["x"], vertex["y"], vertex["z"] = points.T
    vertex["red"], vertex["green"], vertex["blue"] = colors.T
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(points)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    )
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(vertex.tobytes())
    return len(points)
