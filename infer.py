"""
Run GenMap on a set of images.

Usage:
    python infer.py --images img0.png img1.png img2.png --output_dir output/
    python infer.py --image_dir path/to/images --model genmap_14b --output_dir output/

The first image is the reference view: points and camera poses are expressed in
its camera frame, in meters. Writes ``predictions.npz`` (images, pts3d, depth,
conf, mask, intrinsics, camera_poses) and a colored point cloud ``points.ply``.
"""

import argparse
import os

import numpy as np
import torch

from genmap import GENMAP_CONFIGS, GenMap, load_checkpoint
from genmap.io import load_images, predictions_to_numpy, save_point_cloud

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")


def build_model(name, checkpoint=None, model_root=None, device="cuda"):
    model = GenMap.from_config(name, model_root=model_root)
    load_checkpoint(model, checkpoint or name)
    return model.to(device).eval()


@torch.no_grad()
def reconstruct(model, image_paths, size=(512, 288), device="cuda"):
    views = load_images(image_paths, size=size)
    views = [{"img": v["img"].to(device)} for v in views]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        preds = model(views)
    return predictions_to_numpy(views, preds)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", nargs="+", help="Input images; the first one is the reference view.")
    parser.add_argument("--image_dir", help="Directory of input images, used in sorted order.")
    parser.add_argument("--model", default="genmap_14b", choices=sorted(GENMAP_CONFIGS))
    parser.add_argument("--checkpoint", default=None, help="GenMap weights (default: download the released model).")
    parser.add_argument("--model_root", default=None, help="Directory of the pretrained Wan models (default: ./models).")
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=288)
    parser.add_argument("--conf_percentile", type=float, default=10.0, help="Drop points below this confidence percentile in the PLY.")
    parser.add_argument("--output_dir", default="output")
    args = parser.parse_args()

    if args.image_dir:
        paths = sorted(
            os.path.join(args.image_dir, f)
            for f in os.listdir(args.image_dir)
            if f.lower().endswith(IMAGE_EXTENSIONS)
        )
    else:
        paths = args.images
    if not paths or len(paths) < 2:
        parser.error("Provide at least two images with --images or --image_dir.")

    model = build_model(args.model, args.checkpoint, args.model_root)
    outputs = reconstruct(model, paths, size=(args.width, args.height))

    os.makedirs(args.output_dir, exist_ok=True)
    np.savez_compressed(os.path.join(args.output_dir, "predictions.npz"), **outputs)
    n = save_point_cloud(os.path.join(args.output_dir, "points.ply"), outputs, args.conf_percentile)
    print(f"Saved predictions for {len(paths)} views and {n} points to {args.output_dir}")


if __name__ == "__main__":
    main()
