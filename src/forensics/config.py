"""Shared paths and small helpers used by every script."""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
CKPT = ROOT / "checkpoints"

CIFAKE_DIR = DATA / "cifake"
GENIMAGE_DIR = DATA / "genimage"
IFFI_DIR = DATA / "iffi"
EDIT_DIR = DATA / "edits"
EDIT_SRC_DIR = DATA / "edit_sources"

GENERATORS = [
    "stable_diffusion_v_1_4",
    "stable_diffusion_v_1_5",
    "Midjourney",
    "wukong",
    "ADM",
    "glide",
    "VQDM",
    "BigGAN",
]
GEN_SHORT = {
    "stable_diffusion_v_1_4": "SD v1.4",
    "stable_diffusion_v_1_5": "SD v1.5",
    "Midjourney": "Midjourney",
    "wukong": "Wukong",
    "ADM": "ADM",
    "glide": "GLIDE",
    "VQDM": "VQDM",
    "BigGAN": "BigGAN",
}

EDIT_PARAMS = ["brightness", "contrast", "saturation", "warmth", "sharpen", "blur"]

SEED = 42

for _d in (DATA, RESULTS, FIGURES, CKPT):
    _d.mkdir(parents=True, exist_ok=True)


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def get_device():
    import torch

    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def save_json(obj, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)


def load_json(path: Path):
    with open(path) as f:
        return json.load(f)
