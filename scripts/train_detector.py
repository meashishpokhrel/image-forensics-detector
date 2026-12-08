"""Train a deep AI-image detector (small CNN, ResNet-18 or EfficientNet-B0).

Examples
    python scripts/train_detector.py --dataset cifake   --model cnn       --epochs 15
    python scripts/train_detector.py --dataset cifake   --model resnet18  --size 128 --epochs 4
    python scripts/train_detector.py --dataset genimage --model resnet18  --epochs 6
    python scripts/train_detector.py --dataset genimage --model resnet18  --scratch --epochs 6

GenImage models are trained on SD v1.4 only and then evaluated on the test
split of all eight generators (cross-generator generalisation).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from forensics.config import CKPT, GENERATORS, RESULTS, get_device, save_json, seed_everything  # noqa: E402
from forensics.data import (TensorBatcher, genimage_items, load_cifake, make_loader,  # noqa: E402
                            make_transform)
from forensics.models import Resize, build_model, count_params  # noqa: E402
from forensics.train_utils import evaluate, fit, predict  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["cifake", "genimage"], required=True)
    ap.add_argument("--model", choices=["cnn", "resnet18", "effnet_b0"], required=True)
    ap.add_argument("--scratch", action="store_true", help="random init instead of ImageNet weights")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--bs", type=int, default=None)
    ap.add_argument("--size", type=int, default=None, help="CIFAKE: upsample 32 px input to this size")
    ap.add_argument("--train-limit", type=int, default=None, help="use only N training images per class")
    ap.add_argument("--tag", default="")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    seed_everything()
    dev = get_device()
    pretrained = not args.scratch and args.model != "cnn"
    tag = f"{args.dataset}_{args.model}{'_scratch' if args.scratch and args.model != 'cnn' else ''}{args.tag}"
    log_lines = []

    def log(s):
        print(s, flush=True)
        log_lines.append(s)

    if args.dataset == "cifake":
        bs = args.bs or (256 if args.model == "cnn" else 64)  # 8 GB laptop: keep activations small
        lr = args.lr or (1e-3 if args.model == "cnn" else 3e-4)
        x_tr, y_tr = load_cifake("train")
        x_va, y_va = load_cifake("val")
        x_te, y_te = load_cifake("test")
        train = TensorBatcher(x_tr, y_tr, bs, True, dev, augment=True)
        val = TensorBatcher(x_va, y_va, 256, False, dev)
        test = TensorBatcher(x_te, y_te, 256, False, dev)
        model = build_model(args.model, 1, pretrained, input_size=args.size or 32)
        if args.size and args.size != 32:
            model = Resize(model, args.size)
    else:
        bs = args.bs or 32
        lr = args.lr or (1e-3 if args.model == "cnn" or args.scratch else 2e-4)
        tr_items = genimage_items("train")
        if args.train_limit:
            rng = np.random.default_rng(0)
            real = [it for it in tr_items if it[1] == 0]
            fake = [it for it in tr_items if it[1] == 1]
            tr_items = [real[i] for i in rng.choice(len(real), args.train_limit, replace=False)] + \
                       [fake[i] for i in rng.choice(len(fake), args.train_limit, replace=False)]
        train = make_loader(tr_items, make_transform(True), bs, True, args.workers)
        val = make_loader(genimage_items("val"), make_transform(False), 64, False, args.workers)
        model = build_model(args.model, 1, pretrained, input_size=224)

    log(f"[{tag}] params={count_params(model) / 1e6:.2f}M  pretrained={pretrained}  lr={lr}  bs={bs}  "
        f"epochs={args.epochs}  device={dev}  train_batches={len(train)}")
    t0 = time.time()
    hist = fit(model, train, val, "binary", dev, epochs=args.epochs, lr=lr, wd=args.wd,
               ckpt_path=CKPT / f"{tag}.pt", log=log)
    train_time = time.time() - t0

    result = {"tag": tag, "model": args.model, "pretrained": pretrained, "lr": lr, "batch_size": bs,
              "epochs": args.epochs, "weight_decay": args.wd, "train_time_s": train_time, "history": hist,
              "params_m": count_params(model) / 1e6}
    preds_dir = RESULTS / "preds"
    preds_dir.mkdir(exist_ok=True)
    if args.dataset == "cifake":
        y, p = predict(model, test, "binary", dev)
        result["test"] = evaluate("binary", y, p)
        np.savez(preds_dir / f"{tag}.npz", y=y, p=p)
        log(f"[{tag}] TEST {result['test']}")
    else:
        result["test"] = {}
        for gen in GENERATORS:
            items = genimage_items("test", gen)
            loader = make_loader(items, make_transform(False), 64, False, args.workers)
            y, p = predict(model, loader, "binary", dev)
            result["test"][gen] = evaluate("binary", y, p)
            np.savez(preds_dir / f"{tag}_{gen}.npz", y=y, p=p, paths=np.array([i[0] for i in items]))
            m = result["test"][gen]
            log(f"[{tag}] {gen:24s} acc {m['acc']:.2f}  auc {m.get('auc', float('nan')):.4f}  "
                f"real {m['real_acc']:.1f}  fake {m['fake_acc']:.1f}")
    result["log"] = log_lines
    save_json(result, RESULTS / f"detector_{tag}.json")


if __name__ == "__main__":
    main()
