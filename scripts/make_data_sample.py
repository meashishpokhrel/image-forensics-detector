"""Copy a small, fixed subset of data/ into data_sample/ for the course submission.

The full data folder is about 5 GB, so the submission carries only a sample of
each dataset plus the complete index files (split lists, edit labels and the
GenImage source lists). The index files say exactly which images each split
used, and the prepare_*.py scripts rebuild the full folder.

    .venv/bin/python scripts/make_data_sample.py
"""
from __future__ import annotations

import csv
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from forensics.config import DATA, ROOT  # noqa: E402

OUT = ROOT / "data_sample"
IMG = {".jpg", ".jpeg", ".png", ".webp"}


def images(folder: Path, n: int) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG)[:n]


def copy(src: Path) -> None:
    dst = OUT / src.relative_to(DATA)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def cifake(per_class: int = 100) -> None:
    z = np.load(DATA / "cifake" / "test.npz")
    x, y = z["x"], z["y"]
    keep = np.concatenate([np.flatnonzero(y == c)[:per_class] for c in np.unique(y)])
    (OUT / "cifake").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "cifake" / "test_sample.npz", x=x[keep], y=y[keep])


def genimage() -> None:
    g = DATA / "genimage"
    for split, n in (("train", 10), ("val", 5)):
        for label in ("real", "fake"):
            for p in images(g / split / label, n):
                copy(p)
    for gen in sorted(d for d in (g / "test").iterdir() if d.is_dir()):
        for label in ("real", "fake"):
            for p in images(gen / label, 5):
                copy(p)
    # Full source lists: which original GenImage file each kept image came from.
    for tsv in g.rglob("_sources.tsv"):
        dst = OUT / "index" / tsv.relative_to(DATA)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(tsv, dst)


def iffi(n_photos: int = 3) -> None:
    root = DATA / "iffi"
    rows = list(csv.DictReader(open(root / "split.csv")))
    by_photo = defaultdict(list)
    for r in rows:
        if r["split"] == "test":
            by_photo[r["photo_id"]].append(r)
    # A few test photos shown under every filter, so the 17 classes can be compared side by side.
    full = sorted(pid for pid, rs in by_photo.items() if len(rs) == 17)[:n_photos]
    for pid in full:
        for r in by_photo[pid]:
            copy(root / r["path"])
    (OUT / "index" / "iffi").mkdir(parents=True, exist_ok=True)
    shutil.copy2(root / "split.csv", OUT / "index" / "iffi" / "split.csv")


def edits(n_photos: int = 2) -> None:
    root = DATA / "edits"
    rows = list(csv.DictReader(open(root / "labels.csv")))
    photos = sorted({r["photo"] for r in rows if r["split"] == "test"}, key=int)[:n_photos]
    keep = [r for r in rows if r["split"] == "test" and r["photo"] in photos]
    for r in keep:
        copy(root / r["path"])
    with open(OUT / "edits" / "labels_sample.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(keep)
    (OUT / "index" / "edits").mkdir(parents=True, exist_ok=True)
    shutil.copy2(root / "labels.csv", OUT / "index" / "edits" / "labels.csv")
    (OUT / "index" / "edit_sources").mkdir(parents=True, exist_ok=True)
    shutil.copy2(DATA / "edit_sources" / "_sources.tsv", OUT / "index" / "edit_sources" / "_sources.tsv")


def main() -> None:
    # Start clean, but keep the hand-written README.
    if OUT.exists():
        for child in OUT.iterdir():
            if child.name != "README.md":
                shutil.rmtree(child) if child.is_dir() else child.unlink()
    cifake()
    genimage()
    iffi()
    edits()
    n = sum(1 for p in OUT.rglob("*") if p.suffix.lower() in IMG)
    mb = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()) / 1e6
    print(f"wrote {OUT}: {n} images, {mb:.1f} MB")


if __name__ == "__main__":
    main()
