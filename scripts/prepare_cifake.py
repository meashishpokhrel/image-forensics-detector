"""Convert the CIFAKE parquet files into compact numpy arrays.

Output (data/cifake/):
    train.npz  90,000 images  (x: uint8 N x 32 x 32 x 3, y: 1 = AI, 0 = real)
    val.npz    10,000 images  (stratified 10 % of the official training split)
    test.npz   20,000 images  (official test split)
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from forensics.config import CIFAKE_DIR, RAW, SEED  # noqa: E402


def load_split(path: Path):
    table = pq.read_table(path)
    imgs = table.column("image").to_pylist()
    labels = np.array(table.column("label").to_pylist())
    x = np.stack([np.array(Image.open(io.BytesIO(d["bytes"])).convert("RGB")) for d in imgs])
    # HF mirror: 0 = FAKE, 1 = REAL  ->  we use 1 = AI-generated, 0 = real
    y = (labels == 0).astype(np.int64)
    return x, y


def main():
    CIFAKE_DIR.mkdir(parents=True, exist_ok=True)
    x_tr, y_tr = load_split(RAW / "cifake" / "train.parquet")
    x_te, y_te = load_split(RAW / "cifake" / "test.parquet")
    x_tr, x_va, y_tr, y_va = train_test_split(
        x_tr, y_tr, test_size=0.10, stratify=y_tr, random_state=SEED
    )
    for name, x, y in [("train", x_tr, y_tr), ("val", x_va, y_va), ("test", x_te, y_te)]:
        np.savez_compressed(CIFAKE_DIR / f"{name}.npz", x=x, y=y)
        print(f"{name}: {x.shape}, AI fraction = {y.mean():.3f}")


if __name__ == "__main__":
    main()
