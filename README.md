<div align="center">

<img src="assets/genmap-wordmark.svg" width="285" alt="GenMap">

<h3>Scaling Feed-Forward 3D Reconstruction with Video Generative Priors</h3>

<a href="https://gen-map.github.io/genmap.pdf"><img src="https://img.shields.io/badge/Paper-PDF-b31b1b" alt="Paper (PDF)"></a>
<a href="https://gen-map.github.io/"><img src="https://img.shields.io/badge/Project_Page-GenMap-007ec6" alt="Project Page"></a>
<a href="https://huggingface.co/szqwu/GenMap"><img src="https://img.shields.io/badge/Models-555?logo=huggingface&amp;logoColor=FFD21E" alt="Models"></a>

<p>
  <a href="https://szqwu.github.io/">Qi&nbsp;Wu</a>&nbsp;&nbsp;<a href="https://tarashakhurana.github.io/">Tarasha&nbsp;Khurana<sup>*</sup></a>
  &ensp;
  <a href="https://www.cs.cmu.edu/~deva/">Deva&nbsp;Ramanan</a>&nbsp;&nbsp;<a href="https://www.khiemvuong.com/">Khiem&nbsp;Vuong</a>
</p>

<p>Carnegie Mellon University<br>
<sub>* Work done at Carnegie Mellon University</sub></p>

</div>

## News

- **[2026-12]** Inference, training code, and the 14B checkpoint released.

## Overview

Most multi-view feed-forward 3D reconstruction models build on image encoders pretrained through self-distillation (e.g., DINO). We show that video diffusion models offer a stronger foundation for scaling 3D reconstruction, delivering greater gains in geometric accuracy as pretrained model capacity increases. We introduce **GenMap**, a feed-forward model that combines pretrained video diffusion transformers with direct geometric decoding to jointly predict scene geometry, camera poses, intrinsics, and metric scale from sparse, unposed images in a single forward pass.

GenMap encodes each input view with the Wan VAE into one latent frame and runs the Wan diffusion transformer once, at timestep 0, over all views. Learnable camera and scale tokens appended to the sequence are decoded into camera poses, intrinsics and a metric scale, and a dense head on four intermediate blocks predicts per-pixel depth and confidence. The outputs follow the factored scene representation of [MapAnything](https://github.com/facebookresearch/map-anything), and the model is trained with MapAnything's losses.

This repository provides three model configurations:

| Config | Backbone | Fine-tuning | Weights |
|--------|----------|-------------|---------|
| `genmap_14b` | [Wan2.1-T2V-14B](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B) | LoRA (rank 256) | released |
| `genmap_1_3b` | [Wan2.1-T2V-1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B) | full | – |
| `genmap_5b` | [Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) | full | – |

The Wan2.2 VAE downsamples by 16 instead of 8, so `genmap_5b` upsamples the input images 2× before encoding to keep the same token grid.

## Environment Setup

```bash
conda create -n genmap python=3.11 -y
conda activate genmap
pip install -e .
```

## Backbone Weights

GenMap needs the DiT and VAE weights of its Wan backbone. **They are downloaded
automatically from Hugging Face on first use into `./models/<backbone>/`**
(e.g. `./models/Wan2.1-T2V-14B/`). The text encoder is not needed: the
embedding of the empty prompt is included in this repository.

To use another location, set

```bash
export GENMAP_MODEL_ROOT=/path/to/models
```

or pass `model_root=...` to `GenMap.from_config` (`--model_root` in the scripts).

## Model Weights

The GenMap-14B weights (LoRA adapters and prediction heads, 2.4 GB) are
downloaded automatically when the model is loaded by name. To download them
manually into `ckpt/`:

```bash
hf download szqwu/GenMap genmap_14b.safetensors --local-dir ckpt
```

and pass `--checkpoint ckpt/genmap_14b.safetensors` to the scripts below.

## Quick Start

### Demo

Run on the bundled example scenes:

```bash
# First example scene
python demo.py

# A specific scene
python demo.py --scene example2

# All example scenes
python demo.py --all
```

Results are saved to `demo_output/<scene_name>/`: `predictions.npz` and a
colored point cloud `points.ply`.

### Python API

```python
import torch
from genmap import GenMap, load_checkpoint
from genmap.io import load_images, predictions_to_numpy

model = GenMap.from_config("genmap_14b")
load_checkpoint(model, "genmap_14b")  # or a path to a .safetensors file
model = model.cuda().eval()

# Resized to cover 512x288 and center-cropped; the first image is the reference view
views = load_images(["img0.png", "img1.png", "img2.png"], size=(512, 288))
views = [{"img": v["img"].cuda()} for v in views]

with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    preds = model(views)  # one dict per view

outputs = predictions_to_numpy(views, preds)
points = outputs["pts3d"]        # (N, H, W, 3), metric, in the reference camera frame
poses = outputs["camera_poses"]  # (N, 4, 4) camera-to-world
```

### CLI

```bash
python infer.py --images img0.png img1.png img2.png --output_dir output/
# or all images of a directory, in sorted order
python infer.py --image_dir path/to/images --output_dir output/
```

## Outputs

All outputs are expressed in the camera frame of the first view, in meters,
with OpenCV camera conventions (x right, y down, z forward).

`model(views)` returns one dict per view with:

| Key | Shape | Description |
|-----|-------|-------------|
| `pts3d` | (B, H, W, 3) | 3D points in the reference camera frame |
| `pts3d_cam` | (B, H, W, 3) | 3D points in the view's own camera frame |
| `depth_along_ray` | (B, H, W, 1) | Distance along the ray of each pixel |
| `ray_directions` | (B, H, W, 3) | Unit ray directions in the view's camera frame |
| `camera_intrinsics` | (B, 3, 3) | Pinhole intrinsics |
| `cam_quats`, `cam_trans` | (B, 4), (B, 3) | Camera-to-world rotation (quaternion, xyzw) and translation |
| `metric_scaling_factor` | (B, 1) | Predicted metric scale of the scene |
| `conf` | (B, H, W) | Per-pixel confidence (≥ 1) |
| `non_ambiguous_mask` | (B, H, W) | False for pixels without well-defined depth, such as sky |

`predictions.npz` stores the same predictions for one scene as numpy arrays:
`images`, `pts3d`, `depth`, `conf`, `mask`, `intrinsics` and `camera_poses`.

## Tips

- **Views and resolution.** The released model was trained with 2 to 4 views at 512×288. Image width and height must be multiples of 16.
- **GPU memory.** Inference with GenMap-14B in bf16 takes about 32 GB of GPU memory for 2 to 4 views at 512×288.
- **Point cloud filtering.** `--conf_percentile` sets the confidence percentile below which points are left out of `points.ply` (default 10).

## Training

GenMap is trained with the MapAnything training framework, included in
`mapanything/`, configured with [Hydra](https://hydra.cc/) through `configs/`.
We provide two training recipes for GenMap-14B:

```bash
# Two views on ScanNet++ v2, 50 epochs of 140K pairs
bash scripts/train_scannetpp.sh 8 /path/to/data /path/to/metadata

# 2 to 4 views on six datasets, 100 epochs
bash scripts/train_six_datasets.sh 8 /path/to/data /path/to/metadata
```

The six datasets are ScanNet++ v2, MPSD, BlendedMVS, TartanAirV2-WB,
UnrealStereo4K and Spring, as in MapAnything (Apache). Both recipes train at
512×288 with AdamW (learning rate 1e-4, 5e-5 for the dense head, weight decay
0.01), 5 warmup epochs followed by a half-cycle cosine decay, bf16 mixed
precision, gradient clipping at 1.0 and gradient checkpointing.

Additional Hydra overrides can be appended to the scripts, e.g.
`model=genmap_1_3b` to train another configuration or
`train_params.max_num_of_imgs_per_gpu=12 train_params.accum_iter=2` to fit
smaller GPUs. `model.pretrained=genmap_14b` starts from the released weights.

### Data

The datasets are read in the WAI format of MapAnything. Follow the
[MapAnything data processing instructions](https://github.com/facebookresearch/map-anything/blob/main/data_processing/README.md)
to convert them, and download the dataset metadata (scene splits and view
covisibility) from [Hugging Face](https://huggingface.co/datasets/facebook/map-anything).
The data root is expected to contain:

```
<data_root>/
├── scannetppv2/
├── mpsd/
├── blendedmvs/
├── tav2_wb/
├── unrealstereo4k/
└── spring/
```

### Hardware

The recipes use 8× 80 GB GPUs (e.g. H100s) with 24 images per GPU. Training
logs are written to TensorBoard and checkpoints to `experiments/<run_name>/`.
With LoRA, checkpoints contain only the adapters and the prediction heads.

## File Structure

```
GenMap/
├── genmap/
│   ├── model.py            # GenMap model and the released configurations
│   ├── heads.py            # camera/scale token heads and dense head
│   ├── weights.py          # backbone download and checkpoint loading
│   ├── io.py               # image loading and output export
│   ├── utils.py            # camera helpers
│   ├── wan/                # Wan DiT blocks and VAE encoder
│   └── assets/             # empty-prompt text embedding
├── mapanything/            # MapAnything training framework (datasets, losses, training loop)
├── configs/                # Hydra configs (model, dataset, loss, train_params)
├── scripts/
│   ├── train.py            # training entry point
│   ├── train_scannetpp.sh
│   └── train_six_datasets.sh
├── examples/               # example scenes
├── demo.py
└── infer.py
```

## License

This code is released under the Apache 2.0 License, see [LICENSE](LICENSE).
`genmap/heads.py` adapts the dense head of VGGT-Omega, which is released under
the FAIR Noncommercial Research License.

## Acknowledgement

This project builds on
[MapAnything](https://github.com/facebookresearch/map-anything),
[Wan](https://github.com/Wan-Video/Wan2.1),
[DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio),
[FrameCrafter](https://github.com/szqwu/FrameCrafter),
[VGGT-Omega](https://github.com/facebookresearch/vggt-omega) and
[DPT](https://github.com/isl-org/DPT). We thank the authors for releasing their code and models.
The example scenes are from [DL3DV-10K](https://github.com/DL3DV-10K/Dataset).
