"""Edit-strength estimation: regress six edit parameters from a single image.

    python scripts/train_edit.py --model resnet18  --epochs 10
    python scripts/train_edit.py --model effnet_b0 --epochs 10
    python scripts/train_edit.py --model resnet18  --scratch --epochs 10

Targets: brightness, contrast, saturation, warmth in [-1, 1]; sharpen, blur in
[0, 1]. Loss: mean squared error over the six outputs (+ AdamW weight decay).
Only geometric augmentation (random crop + flip) is used, since any photometric
augmentation would change the labels.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from forensics.config import CKPT, EDIT_PARAMS, RESULTS, get_device, save_json, seed_everything  # noqa: E402
from forensics.data import edit_items, make_loader, make_transform  # noqa: E402
from forensics.metrics import regression_metrics  # noqa: E402
from forensics.models import build_model, count_params  # noqa: E402
from forensics.train_utils import fit, predict  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["cnn", "resnet18", "effnet_b0"], default="resnet18")
    ap.add_argument("--scratch", action="store_true")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    seed_everything()
    dev = get_device()
    pretrained = args.model != "cnn" and not args.scratch
    lr = args.lr or (1e-3 if not pretrained else 3e-4)
    tag = f"edits_{args.model}{'_scratch' if args.scratch and args.model != 'cnn' else ''}"

    tr, va, te = edit_items("train"), edit_items("val"), edit_items("test")
    train = make_loader(tr, make_transform(True), args.bs, True, args.workers)
    val = make_loader(va, make_transform(False), 64, False, args.workers)
    test = make_loader(te, make_transform(False), 64, False, args.workers)
    model = build_model(args.model, len(EDIT_PARAMS), pretrained, input_size=224)
    log = []

    def p(s):
        print(s, flush=True)
        log.append(s)

    p(f"[{tag}] train {len(tr)} / val {len(va)} / test {len(te)}, params {count_params(model) / 1e6:.2f}M, lr {lr}")
    t0 = time.time()
    hist = fit(model, train, val, "regression", dev, epochs=args.epochs, lr=lr, wd=1e-4,
               ckpt_path=CKPT / f"{tag}.pt", names=EDIT_PARAMS, log=p)
    Y, P = predict(model, test, "regression", dev)
    m = regression_metrics(Y, P, EDIT_PARAMS)
    # trivial reference: always predict the training-set mean
    Ytr = np.array([t for _, t in tr])
    m["mean_predictor"] = regression_metrics(Y, np.tile(Ytr.mean(0), (len(Y), 1)), EDIT_PARAMS)
    # does the model notice that an image is untouched?
    untouched = np.all(Y == 0, axis=1)
    m["untouched_mean_abs_pred"] = float(np.abs(P[untouched]).mean()) if untouched.any() else None
    p(f"[{tag}] TEST MAE {m['mae_mean']:.4f}  R2 {m['r2_mean']:.3f}  "
      + "  ".join(f"{k}:{m[k]['mae']:.3f}/{m[k]['r2']:.2f}" for k in EDIT_PARAMS))
    np.savez(RESULTS / "preds" / f"{tag}.npz", Y=Y, P=P, paths=np.array([i[0] for i in te]))
    save_json({"tag": tag, "lr": lr, "batch_size": args.bs, "epochs": args.epochs, "pretrained": pretrained,
               "train_time_s": time.time() - t0, "history": hist, "test": m, "log": log},
              RESULTS / f"edit_{tag}.json")


if __name__ == "__main__":
    main()
