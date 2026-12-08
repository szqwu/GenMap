"""Loading of the pretrained Wan weights and of GenMap checkpoints."""

import glob
import json
import os
from typing import Dict

import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import load_file

# Hugging Face repositories of the Wan backbones and the file name of their VAE.
WAN_BACKBONES = {
    "Wan2.1-T2V-14B": ("Wan-AI/Wan2.1-T2V-14B", "Wan2.1_VAE.pth"),
    "Wan2.1-T2V-1.3B": ("Wan-AI/Wan2.1-T2V-1.3B", "Wan2.1_VAE.pth"),
    "Wan2.2-TI2V-5B": ("Wan-AI/Wan2.2-TI2V-5B", "Wan2.2_VAE.pth"),
}

# Hugging Face repository of the GenMap checkpoints and the released models.
GENMAP_REPO = "szqwu/GenMap"
RELEASED_MODELS = ("genmap_14b",)

_DIT_PREFIXES = (
    "blocks.",
    "patch_embedding.",
    "text_embedding.",
    "time_embedding.",
    "time_projection.",
)
_ASSETS = os.path.join(os.path.dirname(__file__), "assets")


def _dit_shards(model_dir: str):
    index = os.path.join(model_dir, "diffusion_pytorch_model.safetensors.index.json")
    if os.path.isfile(index):
        with open(index) as f:
            names = sorted(set(json.load(f)["weight_map"].values()))
        return [os.path.join(model_dir, n) for n in names]
    return sorted(glob.glob(os.path.join(model_dir, "diffusion_pytorch_model*.safetensors")))


def wan_model_dir(backbone: str, model_root: str) -> str:
    """Local directory of a Wan backbone, downloaded from the Hugging Face Hub if needed."""
    if backbone not in WAN_BACKBONES:
        raise ValueError(f"Unknown backbone {backbone}; choose from {list(WAN_BACKBONES)}.")
    repo_id, vae_file = WAN_BACKBONES[backbone]
    model_dir = os.path.join(model_root, backbone)
    shards = _dit_shards(model_dir) if os.path.isdir(model_dir) else []
    complete = (
        len(shards) > 0
        and all(os.path.isfile(s) for s in shards)
        and os.path.isfile(os.path.join(model_dir, vae_file))
    )
    if not complete:
        from huggingface_hub import snapshot_download

        print(f"Downloading {repo_id} to {model_dir} ...")
        snapshot_download(
            repo_id,
            local_dir=model_dir,
            allow_patterns=["diffusion_pytorch_model*", vae_file],
        )
    return model_dir


def load_wan_dit_state_dict(backbone: str, model_root: str, dtype: torch.dtype):
    """Pretrained DiT weights without the output head, cast to ``dtype``."""
    model_dir = wan_model_dir(backbone, model_root)
    state = {}
    for shard in _dit_shards(model_dir):
        with safe_open(shard, framework="pt") as f:
            for k in f.keys():
                if k.startswith(_DIT_PREFIXES):
                    state[k] = f.get_tensor(k).to(dtype)
    return state


def load_wan_vae_state_dict(backbone: str, model_root: str, encoder: nn.Module):
    """Pretrained VAE weights restricted to the parameters of ``encoder``."""
    _, vae_file = WAN_BACKBONES[backbone]
    path = os.path.join(wan_model_dir(backbone, model_root), vae_file)
    state = torch.load(path, map_location="cpu", weights_only=True)
    expected = encoder.state_dict().keys()
    return {k: v.float() for k, v in state.items() if k in expected}


def load_empty_prompt_context(text_len: int = 512) -> torch.Tensor:
    """UMT5 embedding of the empty prompt, zero-padded to ``text_len`` tokens as in Wan."""
    context = load_file(os.path.join(_ASSETS, "empty_prompt_context.safetensors"))["context"]
    padded = torch.zeros(1, text_len, context.shape[-1], dtype=context.dtype)
    padded[:, : context.shape[1]] = context
    return padded


def load_checkpoint(model: nn.Module, checkpoint: str) -> None:
    """Loads GenMap weights from a local file or from the Hugging Face Hub.

    ``checkpoint`` is a path to a ``.safetensors`` file or to a training
    checkpoint (``.pth``), or the name of a released model, e.g. ``genmap_14b``.
    """
    if not os.path.isfile(checkpoint):
        if checkpoint not in RELEASED_MODELS:
            raise FileNotFoundError(
                f"{checkpoint} is neither a file nor a released model {RELEASED_MODELS}."
            )
        from huggingface_hub import hf_hub_download

        checkpoint = hf_hub_download(GENMAP_REPO, f"{checkpoint}.safetensors")
    if checkpoint.endswith(".safetensors"):
        state: Dict[str, torch.Tensor] = load_file(checkpoint)
    else:
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)["model"]
    # The VAE is always loaded from the pretrained Wan weights.
    state = {k: v for k, v in state.items() if not k.startswith("vae.")}
    missing, unexpected = model.load_state_dict(state, strict=False)
    saved = set(model.checkpoint_state_dict().keys())
    missing = [k for k in missing if k in saved]
    if missing or unexpected:
        raise RuntimeError(
            f"Checkpoint does not match the model. Missing: {missing[:5]}, "
            f"unexpected: {unexpected[:5]}"
        )
