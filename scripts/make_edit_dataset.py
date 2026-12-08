"""Build the synthetic edit-strength dataset.

2,000 real ImageNet photos (taken from the GenImage ADM *training* split, which
is not used anywhere in the detection experiments) are each rendered 12 times:
one untouched copy plus 11 copies with randomly sampled edits. For every copy
the six edit strengths are stored as regression targets:

    brightness, contrast, saturation, warmth  in [-1, 1]
    sharpen, blur                             in [0, 1]

Photos are split 70/15/15 *by source photo* -> 16,800 / 3,600 / 3,600 images.
"""
from __future__ import annotations

import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from forensics.config import EDIT_DIR, EDIT_PARAMS, EDIT_SRC_DIR, SEED  # noqa: E402
from forensics.edits import apply_edits, sample_edit  # noqa: E402

VARIANTS = 12


def render(job):
    src, dst, params = job
    img = Image.open(src).convert("RGB")
    apply_edits(img, params).save(dst, "JPEG", quality=95)
    return dst


def main():
    srcs = sorted(EDIT_SRC_DIR.glob("*.jpg"))[:2000]
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(srcs))
    n_tr, n_va = int(0.7 * len(srcs)), int(0.15 * len(srcs))
    split_of = {}
    for rank, i in enumerate(order):
        split_of[i] = "train" if rank < n_tr else ("val" if rank < n_tr + n_va else "test")

    jobs, rows = [], []
    for i, src in enumerate(srcs):
        split = split_of[i]
        (EDIT_DIR / split).mkdir(parents=True, exist_ok=True)
        for v in range(VARIANTS):
            p = sample_edit(rng, untouched=(v == 0 or rng.random() < 0.05))
            rel = f"{split}/photo{i:04d}_v{v:02d}.jpg"
            jobs.append((src, EDIT_DIR / rel, p))
            rows.append({"path": rel, "split": split, "photo": i, **{k: round(p[k], 4) for k in EDIT_PARAMS}})
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(render, jobs, chunksize=32))
    with open(EDIT_DIR / "labels.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "split", "photo"] + EDIT_PARAMS)
        w.writeheader()
        w.writerows(rows)
    for s in ("train", "val", "test"):
        sub = [r for r in rows if r["split"] == s]
        untouched = sum(all(r[k] == 0 for k in EDIT_PARAMS) for r in sub)
        print(f"{s}: {len(sub)} images ({len(sub) // VARIANTS} photos, {untouched} untouched)")


if __name__ == "__main__":
    main()
