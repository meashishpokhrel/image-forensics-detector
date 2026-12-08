"""Robustness of the GenImage-trained detectors to common post-processing.

Every SD v1.4 test image (real and fake, 2,000 in total) is perturbed with JPEG
re-compression, down-scaling, blur, sharpening, or one of the colour edits from
the edit dataset (the "edits applied to AI images" test from the proposal).
We then re-run each detector without retraining.

    python scripts/robustness.py [--generator stable_diffusion_v_1_4]
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import subprocess

import joblib
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from forensics.config import CKPT, RESULTS, get_device, load_json, save_json  # noqa: E402
from forensics.data import CLIP_MEAN, CLIP_STD, IMAGENET_MEAN, IMAGENET_STD, genimage_items  # noqa: E402
from forensics.edits import PERTURBATIONS  # noqa: E402
from forensics.metrics import binary_metrics  # noqa: E402
from forensics.models import CLIPEncoder, build_model  # noqa: E402


def _perturb(args):
    path, name = args
    im = PERTURBATIONS[name](Image.open(path).convert("RGB"))
    return np.asarray(im)


def batch_tensor(arrs, mean, std, dev, crop=224):
    h, w = arrs[0].shape[:2]
    t, l = (h - crop) // 2, (w - crop) // 2
    x = torch.from_numpy(np.stack([a[t:t + crop, l:l + crop] for a in arrs])).to(dev).permute(0, 3, 1, 2).float() / 255
    m = torch.tensor(mean, device=dev).view(1, 3, 1, 1)
    s = torch.tensor(std, device=dev).view(1, 3, 1, 1)
    return (x - m) / s


@torch.no_grad()
def run_cnn(model, arrs, dev, bs=100):
    out = []
    for i in range(0, len(arrs), bs):
        out.append(torch.sigmoid(model(batch_tensor(arrs[i:i + bs], IMAGENET_MEAN, IMAGENET_STD, dev))).squeeze(1).cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def run_clip(enc, probe, arrs, dev, bs=100):
    f = np.concatenate([enc(batch_tensor(arrs[i:i + bs], CLIP_MEAN, CLIP_STD, dev)).cpu().numpy()
                        for i in range(0, len(arrs), bs)])
    return probe.predict_proba(f)[:, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generator", default="stable_diffusion_v_1_4")
    args = ap.parse_args()
    dev = get_device()
    items = genimage_items("test", args.generator)
    paths = [p for p, _ in items]
    y = np.array([l for _, l in items])

    detectors = {}
    for name in ("resnet18", "effnet_b0"):
        ck = CKPT / f"genimage_{name}.pt"
        if ck.exists():
            m = build_model(name, 1, pretrained=False)
            m.load_state_dict(torch.load(ck, map_location="cpu"))
            detectors[name] = m.to(dev).eval()
    enc = probe = None
    if (CKPT / "genimage_clip_ViT-B-32.joblib").exists():
        enc = CLIPEncoder("ViT-B-32", "openai").to(dev)
        probe = joblib.load(CKPT / "genimage_clip_ViT-B-32.joblib")
    res = {}
    with ProcessPoolExecutor(4) as pool:
        for pert in PERTURBATIONS:
            arrs = list(pool.map(_perturb, [(p, pert) for p in paths], chunksize=32))
            res[pert] = {}
            for name, model in detectors.items():
                res[pert][name] = binary_metrics(y, run_cnn(model, arrs, dev))
            if enc is not None:
                res[pert]["clip"] = binary_metrics(y, run_clip(enc, probe, arrs, dev))
            print(pert, {k: f"acc {v['acc']:.1f} auc {v['auc']:.3f} real {v['real_acc']:.0f} fake {v['fake_acc']:.0f}"
                         for k, v in res[pert].items()}, flush=True)
    # XGBoost runs in a separate process: it cannot share a process with PyTorch on macOS
    # (both ship an OpenMP runtime and the second one to load crashes).
    if (CKPT / "genimage_handcrafted_xgb.joblib").exists():
        subprocess.run([sys.executable, str(Path(__file__).with_name("robustness_xgb.py")),
                        "--generator", args.generator], check=True)
        xr = load_json(RESULTS / "robustness_xgb.json")["results"]
        for pert in res:
            res[pert]["xgb"] = xr[pert]
    save_json({"generator": args.generator, "results": res}, RESULTS / "robustness.json")


if __name__ == "__main__":
    main()
