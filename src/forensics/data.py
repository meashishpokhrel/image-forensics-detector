"""Datasets, transforms and batching helpers."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from .config import CIFAKE_DIR, EDIT_DIR, EDIT_PARAMS, GENIMAGE_DIR, IFFI_DIR

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


# --------------------------------------------------------------------------- CIFAKE
def load_cifake(split: str):
    d = np.load(CIFAKE_DIR / f"{split}.npz")
    return d["x"], d["y"]


class TensorBatcher:
    """Fast in-memory batching for the small CIFAKE images (no DataLoader).

    Images stay uint8 on the CPU and are normalised / flipped on the device,
    which is much faster than per-image PIL transforms for 32x32 inputs.
    """

    def __init__(self, x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool,
                 device, mean=IMAGENET_MEAN, std=IMAGENET_STD, augment: bool = False):
        self.x = torch.from_numpy(x).permute(0, 3, 1, 2).contiguous()  # N,3,H,W uint8
        self.y = torch.from_numpy(np.asarray(y))
        self.bs, self.shuffle, self.device, self.augment = batch_size, shuffle, device, augment
        self.mean = torch.tensor(mean, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(std, device=device).view(1, 3, 1, 1)

    def __len__(self):
        return (len(self.x) + self.bs - 1) // self.bs

    def __iter__(self):
        idx = torch.randperm(len(self.x)) if self.shuffle else torch.arange(len(self.x))
        for i in range(0, len(idx), self.bs):
            b = idx[i:i + self.bs]
            xb = self.x[b].to(self.device).float().div_(255)
            if self.augment:
                flip = torch.rand(len(b), device=self.device) < 0.5
                xb[flip] = xb[flip].flip(-1)
            xb = (xb - self.mean) / self.std
            yield xb, self.y[b].to(self.device)


# --------------------------------------------------------------------------- file datasets
def make_transform(train: bool, crop: int | None = 224, resize: int | None = None,
                   mean=IMAGENET_MEAN, std=IMAGENET_STD, flip: bool = True):
    ops = []
    if resize:
        ops.append(T.Resize(resize, interpolation=T.InterpolationMode.BICUBIC, antialias=True))
    if crop:
        ops.append(T.RandomCrop(crop) if train else T.CenterCrop(crop))
    if train and flip:
        ops.append(T.RandomHorizontalFlip())
    ops += [T.ToTensor(), T.Normalize(mean, std)]
    return T.Compose(ops)


class FileDataset(Dataset):
    """(path, target) pairs; target may be an int or a float vector."""

    def __init__(self, items, transform):
        self.items, self.transform = items, transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, target = self.items[i]
        img = Image.open(path).convert("RGB")
        x = self.transform(img)
        if isinstance(target, (list, tuple, np.ndarray)):
            target = torch.tensor(target, dtype=torch.float32)
        return x, target


def genimage_items(split: str, generator: str | None = None):
    """split in {train, val, test}; for test a generator name is required."""
    base = GENIMAGE_DIR / split / generator if split == "test" else GENIMAGE_DIR / split
    items = []
    for cls, lab in (("real", 0), ("fake", 1)):
        items += [(str(p), lab) for p in sorted((base / cls).glob("*.jpg"))]
    return items


def iffi_classes():
    return sorted(p.name for p in (IFFI_DIR / "train").iterdir() if p.is_dir())


def iffi_items(split: str):
    classes = iffi_classes()
    items = []
    for ci, c in enumerate(classes):
        items += [(str(p), ci) for p in sorted((IFFI_DIR / split / c).glob("*.jpg"))]
    return items, classes


def edit_items(split: str):
    """Labels are the 6 edit strengths, already scaled to [-1, 1] / [0, 1]."""
    items = []
    with open(EDIT_DIR / "labels.csv") as f:
        for row in csv.DictReader(f):
            if row["split"] == split:
                items.append((str(EDIT_DIR / row["path"]), [float(row[k]) for k in EDIT_PARAMS]))
    return items


def make_loader(items, transform, batch_size, shuffle, workers=4):
    return DataLoader(FileDataset(items, transform), batch_size=batch_size, shuffle=shuffle,
                      num_workers=workers, persistent_workers=workers > 0, pin_memory=False,
                      drop_last=False)


def load_image_array(path: str | Path) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"))
