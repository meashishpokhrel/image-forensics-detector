"""Instagram-filter classification on IFFI (17 classes: Original + 16 filters).

    python scripts/train_filter.py --model resnet18  --epochs 12
    python scripts/train_filter.py --model effnet_b0 --epochs 12
    python scripts/train_filter.py --model cnn       --epochs 20   (from scratch)

No colour augmentation is used: colour *is* the signal for this task.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from forensics.config import CKPT, RESULTS, get_device, save_json, seed_everything  # noqa: E402
from forensics.data import iffi_items, make_loader, make_transform  # noqa: E402
from forensics.metrics import multiclass_metrics, topk_accuracy  # noqa: E402
from forensics.models import build_model, count_params  # noqa: E402
from forensics.train_utils import fit, predict  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["cnn", "resnet18", "effnet_b0"], default="resnet18")
    ap.add_argument("--scratch", action="store_true")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    seed_everything()
    dev = get_device()
    pretrained = args.model != "cnn" and not args.scratch
    lr = args.lr or (1e-3 if not pretrained else 3e-4)
    tag = f"iffi_{args.model}{'_scratch' if args.scratch and args.model != 'cnn' else ''}"

    tr, classes = iffi_items("train")
    va, _ = iffi_items("val")
    te, _ = iffi_items("test")
    train = make_loader(tr, make_transform(True), args.bs, True, args.workers)
    val = make_loader(va, make_transform(False), 64, False, args.workers)
    test = make_loader(te, make_transform(False), 64, False, args.workers)
    model = build_model(args.model, len(classes), pretrained, input_size=224)
    log = []

    def p(s):
        print(s, flush=True)
        log.append(s)

    p(f"[{tag}] {len(classes)} classes, train {len(tr)} / val {len(va)} / test {len(te)}, "
      f"params {count_params(model) / 1e6:.2f}M, lr {lr}")
    t0 = time.time()
    hist = fit(model, train, val, "multiclass", dev, epochs=args.epochs, lr=lr, wd=1e-4,
               ckpt_path=CKPT / f"{tag}.pt", log=p)
    y, prob = predict(model, test, "multiclass", dev)
    m = multiclass_metrics(y, prob.argmax(1))
    m["top3"] = topk_accuracy(y, prob, 3)
    p(f"[{tag}] TEST acc {m['acc']:.2f}  macro-F1 {m['macro_f1']:.2f}  top-3 {m['top3']:.2f}")
    np.savez(RESULTS / "preds" / f"{tag}.npz", y=y, prob=prob)
    save_json({"tag": tag, "classes": classes, "lr": lr, "batch_size": args.bs, "epochs": args.epochs,
               "pretrained": pretrained, "train_time_s": time.time() - t0, "history": hist, "test": m,
               "log": log}, RESULTS / f"filter_{tag}.json")


if __name__ == "__main__":
    main()
