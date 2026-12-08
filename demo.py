"""
GenMap demo on the bundled example scenes.

Usage:
    python demo.py                    # first example scene
    python demo.py --scene example2   # a specific scene
    python demo.py --all              # all scenes

Results are written to demo_output/<scene>/ (predictions.npz and points.ply).
"""

import argparse
import os

import numpy as np

from genmap import GENMAP_CONFIGS
from genmap.io import save_point_cloud
from infer import IMAGE_EXTENSIONS, build_model, reconstruct

EXAMPLES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "examples")


def list_scenes():
    return sorted(
        d for d in os.listdir(EXAMPLES_DIR) if os.path.isdir(os.path.join(EXAMPLES_DIR, d))
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", default=None, help="Example scene to run (default: the first one).")
    parser.add_argument("--all", action="store_true", help="Run all example scenes.")
    parser.add_argument("--model", default="genmap_14b", choices=sorted(GENMAP_CONFIGS))
    parser.add_argument("--checkpoint", default=None, help="GenMap weights (default: download the released model).")
    parser.add_argument("--model_root", default=None, help="Directory of the pretrained Wan models (default: ./models).")
    parser.add_argument("--output_dir", default="demo_output")
    args = parser.parse_args()

    scenes = list_scenes() if args.all else [args.scene or list_scenes()[0]]
    model = build_model(args.model, args.checkpoint, args.model_root)
    for scene in scenes:
        scene_dir = os.path.join(EXAMPLES_DIR, scene)
        paths = sorted(
            os.path.join(scene_dir, f) for f in os.listdir(scene_dir) if f.lower().endswith(IMAGE_EXTENSIONS)
        )
        print(f"{scene}: {len(paths)} views")
        outputs = reconstruct(model, paths)
        out_dir = os.path.join(args.output_dir, scene)
        os.makedirs(out_dir, exist_ok=True)
        np.savez_compressed(os.path.join(out_dir, "predictions.npz"), **outputs)
        n = save_point_cloud(os.path.join(out_dir, "points.ply"), outputs)
        print(f"  saved {n} points to {out_dir}")


if __name__ == "__main__":
    main()
