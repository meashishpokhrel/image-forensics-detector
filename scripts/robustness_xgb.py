"""XGBoost part of the robustness test (called by robustness.py).

It runs in its own process and never imports PyTorch: XGBoost and PyTorch each
ship an OpenMP runtime, and on macOS loading both into one process crashes
(whichever is loaded second segfaults when it starts its thread pool).

    python scripts/robustness_xgb.py [--generator stable_diffusion_v_1_4]
Writes results/robustness_xgb.json.
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from forensics.config import CKPT, GENIMAGE_DIR, RESULTS, save_json  # noqa: E402  (config imports torch lazily)
from forensics.edits import PERTURBATIONS  # noqa: E402
from forensics.features import extract  # noqa: E402
from forensics.metrics import binary_metrics  # noqa: E402


def _perturb_extract(args):
    path, name = args
    return extract(np.asarray(PERTURBATIONS[name](Image.open(path).convert("RGB"))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generator", default="stable_diffusion_v_1_4")
    args = ap.parse_args()
    ck = CKPT / "genimage_handcrafted_xgb.joblib"
    if not ck.exists():
        sys.exit("no XGBoost checkpoint; run scripts/run_baselines.py --dataset genimage first")
    base = GENIMAGE_DIR / "test" / args.generator
    items = [(str(p), lab) for cls, lab in (("real", 0), ("fake", 1)) for p in sorted((base / cls).glob("*.jpg"))]
    paths = [p for p, _ in items]
    y = np.array([lab for _, lab in items])
    xgb = joblib.load(ck)
    res = {}
    with ProcessPoolExecutor(6) as pool:
        for pert in PERTURBATIONS:
            feats = np.stack(list(pool.map(_perturb_extract, [(p, pert) for p in paths], chunksize=32)))
            res[pert] = binary_metrics(y, xgb.predict_proba(feats)[:, 1])
            print(f"[xgb] {pert:12s} acc {res[pert]['acc']:.1f}  auc {res[pert]['auc']:.3f}", flush=True)
    save_json({"generator": args.generator, "results": res}, RESULTS / "robustness_xgb.json")


if __name__ == "__main__":
    main()
