"""How the three parts of the tool behave on each other's data.

A. AI detection on real IFFI photos (unfiltered and with each of the 16 filters):
   how often does a filter make a real photo look AI-generated?
B. Filter classifier on unfiltered ImageNet photos (GenImage real test images):
   does it recognize that no filter was applied when the photo is not a fashion shot?
C. Edit regressor on the same unedited ImageNet photos.

    python scripts/cross_task.py
Writes results/cross_task.json.
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from forensics.config import EDIT_PARAMS, RESULTS, save_json  # noqa: E402
from forensics.data import CLIP_MEAN, CLIP_STD, IMAGENET_MEAN, IMAGENET_STD, genimage_items, iffi_items  # noqa: E402
from forensics.inference import Analyzer, to_tensor  # noqa: E402


@torch.no_grad()
def run_all(an: Analyzer, paths, bs=50):
    """AI probability (CLIP probe and ResNet-18), filter probabilities and edit predictions."""
    out = {"clip": [], "resnet": [], "filter": [], "edit": []}
    for i in range(0, len(paths), bs):
        imgs = [Image.open(p).convert("RGB") for p in paths[i:i + bs]]
        x = torch.cat([to_tensor(im, IMAGENET_MEAN, IMAGENET_STD) for im in imgs]).to(an.dev)
        xc = torch.cat([to_tensor(im, CLIP_MEAN, CLIP_STD) for im in imgs]).to(an.dev)
        out["clip"].append(an.probe.predict_proba(an.clip(xc).cpu().numpy())[:, 1])
        out["resnet"].append(torch.sigmoid(an.det_cnn(x)).squeeze(1).cpu().numpy())
        out["filter"].append(torch.softmax(an.filt(x), 1).cpu().numpy())
        out["edit"].append(an.edit(x).cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


def main():
    an = Analyzer()
    need = {"clip", "resnet", "filter", "edit"}
    if not need <= set(an.available):
        sys.exit(f"missing checkpoints: {need - set(an.available)}")
    res = {}

    # A. real IFFI photos, by filter
    items, classes = iffi_items("test")
    paths = [p for p, _ in items]
    y = np.array([c for _, c in items])
    o = run_all(an, paths)
    res["iffi_ai_rate"] = {}
    for ci, c in enumerate(classes):
        m = y == ci
        res["iffi_ai_rate"][c] = {"clip": float(100 * (o["clip"][m] >= 0.5).mean()),
                                  "resnet": float(100 * (o["resnet"][m] >= 0.5).mean()), "n": int(m.sum())}
    filt = y != classes.index("Original")
    for d in ("clip", "resnet"):
        res[f"iffi_ai_rate_{d}_original"] = res["iffi_ai_rate"]["Original"][d]
        res[f"iffi_ai_rate_{d}_filtered"] = float(100 * (o[d][filt] >= 0.5).mean())
    print("A. real IFFI photos flagged as AI (%):",
          {k: (round(v["clip"]), round(v["resnet"])) for k, v in res["iffi_ai_rate"].items()}, flush=True)

    # B + C. unfiltered, unedited ImageNet photos (real images of the SD v1.4 test set)
    real = [p for p, l in genimage_items("test", "stable_diffusion_v_1_4") if l == 0]
    o = run_all(an, real)
    pred = o["filter"].argmax(1)
    cnt = Counter(an.filter_classes[i] for i in pred)
    res["imagenet_filter_pred"] = {k: 100 * v / len(real) for k, v in cnt.most_common()}
    res["imagenet_pred_original"] = 100 * cnt.get("Original", 0) / len(real)
    lo = np.array([0.0 if k in ("sharpen", "blur") else -1.0 for k in EDIT_PARAMS])
    e = np.clip(o["edit"], lo, 1.0)
    res["imagenet_edit_mean_abs"] = {k: float(np.abs(e[:, j]).mean()) for j, k in enumerate(EDIT_PARAMS)}
    res["imagenet_edit_mean_abs_all"] = float(np.abs(e).mean())
    res["imagenet_ai_rate"] = {d: float(100 * (o[d] >= 0.5).mean()) for d in ("clip", "resnet")}
    res["n_imagenet"] = len(real)
    print("B. filter predicted on unfiltered ImageNet photos (%):",
          {k: round(v, 1) for k, v in res["imagenet_filter_pred"].items()})
    print("C. mean |edit| predicted on unedited ImageNet photos:",
          {k: round(v, 3) for k, v in res["imagenet_edit_mean_abs"].items()})
    save_json(res, RESULTS / "cross_task.json")


if __name__ == "__main__":
    main()
