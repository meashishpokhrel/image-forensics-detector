"""Prepare the IFFI (Instagram Filter on Fashionable Images) dataset.

The release contains 600 original photos, each with 16 Instagram-filtered
versions (17 classes including "Original"). We regroup the official
train/test folders and split *by original photo* 70/15/15, so the same scene
never appears in two splits. Images are resized (shorter side 256) and center
cropped to 256 x 256, then saved as JPEG (quality 95).
"""
from __future__ import annotations

import csv
import io
import re
import sys
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from forensics.config import IFFI_DIR, RAW, SEED  # noqa: E402

ZIP = RAW / "iffi" / "IFFI-dataset.zip"
SIZE = 256
PAT = re.compile(r"IFFI-dataset/(train|test)/(\d+)/\d+_(.+)\.jpg$")


def resize_crop(data: bytes) -> bytes:
    im = Image.open(io.BytesIO(data)).convert("RGB")
    w, h = im.size
    s = SIZE / min(w, h)
    im = im.resize((max(SIZE, round(w * s)), max(SIZE, round(h * s))), Image.BICUBIC)
    w, h = im.size
    l, t = (w - SIZE) // 2, (h - SIZE) // 2
    im = im.crop((l, t, l + SIZE, t + SIZE))
    out = io.BytesIO()
    im.save(out, "JPEG", quality=95)
    return out.getvalue()


def main():
    zf = zipfile.ZipFile(ZIP)
    groups = defaultdict(list)  # original-photo id -> [(zip name, filter)]
    for name in zf.namelist():
        m = PAT.search(name)
        if m:
            split, idx, filt = m.groups()
            groups[f"{split}_{idx}"].append((name, filt))
    classes = sorted({f for v in groups.values() for _, f in v})
    print(len(groups), "original photos;", len(classes), "classes:", classes)

    keys = sorted(groups)
    rng = np.random.default_rng(SEED)
    rng.shuffle(keys)
    n = len(keys)
    n_tr, n_va = int(round(0.70 * n)), int(round(0.15 * n))
    assign = {k: "train" for k in keys[:n_tr]}
    assign.update({k: "val" for k in keys[n_tr:n_tr + n_va]})
    assign.update({k: "test" for k in keys[n_tr + n_va:]})

    rows = []
    jobs = []
    with ProcessPoolExecutor(6) as pool:
        for k in keys:
            for name, filt in groups[k]:
                dst = IFFI_DIR / assign[k] / filt / f"{k}_{filt}.jpg"
                dst.parent.mkdir(parents=True, exist_ok=True)
                jobs.append((pool.submit(resize_crop, zf.read(name)), dst))
                rows.append((str(dst.relative_to(IFFI_DIR)), assign[k], filt, k))
        for fut, dst in jobs:
            dst.write_bytes(fut.result())
    with open(IFFI_DIR / "split.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "split", "filter", "photo_id"])
        w.writerows(rows)
    for s in ("train", "val", "test"):
        print(s, sum(1 for r in rows if r[1] == s), "images,", sum(1 for k in keys if assign[k] == s), "photos")


if __name__ == "__main__":
    main()
