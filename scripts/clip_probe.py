"""CLIP-based models: frozen CLIP image encoder + linear probe.

    python scripts/clip_probe.py --task cifake
    python scripts/clip_probe.py --task genimage [--arch ViT-B-16]
    python scripts/clip_probe.py --task iffi
    python scripts/clip_probe.py --task edits     (ridge regression on CLIP features)

Image features are cached in data/features/ so the probes (and the ablations
over training-set size and regularisation) are cheap to rerun.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.linear_model import LogisticRegression, Ridge
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from forensics.config import (CKPT, DATA, EDIT_PARAMS, GENERATORS, RESULTS, SEED, get_device,  # noqa: E402
                              save_json)
from forensics.data import CLIP_MEAN, CLIP_STD, edit_items, genimage_items, iffi_items, load_cifake  # noqa: E402
from forensics.metrics import (binary_metrics, multiclass_metrics, regression_metrics,  # noqa: E402
                               topk_accuracy)
from forensics.models import CLIPEncoder  # noqa: E402

FEAT_DIR = DATA / "features"
PRETRAINED = {"ViT-B-32": "openai", "ViT-B-16": "openai", "ViT-L-14": "openai"}


class CropDataset(Dataset):
    """Center-crop 224 (no resizing, keeps high-frequency traces), CLIP normalisation."""

    def __init__(self, paths):
        self.paths = paths
        self.mean = torch.tensor(CLIP_MEAN).view(3, 1, 1)
        self.std = torch.tensor(CLIP_STD).view(3, 1, 1)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        im = Image.open(self.paths[i]).convert("RGB")
        w, h = im.size
        l, t = (w - 224) // 2, (h - 224) // 2
        x = torch.from_numpy(np.asarray(im.crop((l, t, l + 224, t + 224))).copy()).permute(2, 0, 1).float() / 255
        return (x - self.mean) / self.std


@torch.no_grad()
def encode_paths(enc, paths, dev, bs=64):
    loader = DataLoader(CropDataset(paths), batch_size=bs, num_workers=2)
    return np.concatenate([enc(x.to(dev)).cpu().numpy() for x in loader])


@torch.no_grad()
def encode_array(enc, x_uint8, dev, bs=128):
    mean = torch.tensor(CLIP_MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, device=dev).view(1, 3, 1, 1)
    out = []
    for i in range(0, len(x_uint8), bs):
        x = torch.from_numpy(x_uint8[i:i + bs]).to(dev).permute(0, 3, 1, 2).float() / 255
        x = F.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False).clamp(0, 1)
        out.append(enc((x - mean) / std).cpu().numpy())
    return np.concatenate(out)


def features(name, arch, fn):
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    path = FEAT_DIR / f"clip_{arch}_{name}.npy"
    if path.exists():
        return np.load(path)
    t0 = time.time()
    f = fn()
    np.save(path, f)
    print(f"  CLIP {arch} features {name}: {f.shape} in {time.time() - t0:.0f}s", flush=True)
    return f


def fit_logreg(Xtr, ytr, Xva, yva, Cs=(0.1, 1.0, 10.0, 100.0, 1000.0), multiclass=False):
    best = None
    for C in Cs:
        clf = LogisticRegression(C=C, max_iter=3000, random_state=SEED)
        clf.fit(Xtr, ytr)
        acc = (clf.predict(Xva) == yva).mean()
        if best is None or acc > best[0]:
            best = (acc, C, clf)
    print(f"    logistic regression: best C={best[1]} (val acc {100 * best[0]:.2f})", flush=True)
    return best[2], best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["cifake", "genimage", "iffi", "edits"], required=True)
    ap.add_argument("--arch", default="ViT-B-32")
    args = ap.parse_args()
    dev = get_device()
    enc = CLIPEncoder(args.arch, PRETRAINED[args.arch]).to(dev)
    arch = args.arch
    res = {"arch": arch}
    preds = RESULTS / "preds"
    preds.mkdir(exist_ok=True)

    if args.task == "cifake":
        F_ = {s: features(f"cifake_{s}", arch, lambda s=s: encode_array(enc, load_cifake(s)[0], dev))
              for s in ("train", "val", "test")}
        y = {s: load_cifake(s)[1] for s in F_}
        t0 = time.time()
        clf, C = fit_logreg(F_["train"], y["train"], F_["val"], y["val"])
        p = clf.predict_proba(F_["test"])[:, 1]
        res.update(C=C, train_time_s=time.time() - t0, test=binary_metrics(y["test"], p))
        np.savez(preds / f"cifake_clip_{arch}.npz", y=y["test"], p=p)
        print("[cifake/clip]", res["test"])
        joblib.dump(clf, CKPT / f"cifake_clip_{arch}.joblib")

    elif args.task == "genimage":
        items = {s: genimage_items(s) for s in ("train", "val")}
        for g in GENERATORS:
            items[f"test_{g}"] = genimage_items("test", g)
        F_ = {s: features(f"genimage_{s}", arch, lambda s=s: encode_paths(enc, [p for p, _ in items[s]], dev))
              for s in items}
        y = {s: np.array([l for _, l in items[s]]) for s in items}
        t0 = time.time()
        clf, C = fit_logreg(F_["train"], y["train"], F_["val"], y["val"])
        res.update(C=C, train_time_s=time.time() - t0, test={})
        for g in GENERATORS:
            p = clf.predict_proba(F_[f"test_{g}"])[:, 1]
            res["test"][g] = binary_metrics(y[f"test_{g}"], p)
            np.savez(preds / f"genimage_clip_{arch}_{g}.npz", y=y[f"test_{g}"], p=p,
                     paths=np.array([i[0] for i in items[f"test_{g}"]]))
            print(f"[genimage/clip {arch}] {g:24s} acc {res['test'][g]['acc']:.2f}  auc {res['test'][g]['auc']:.4f}")
        joblib.dump(clf, CKPT / f"genimage_clip_{arch}.joblib")
        # ablation: how many labelled training images does the probe need?
        rng = np.random.default_rng(SEED)
        res["train_size_ablation"] = {}
        real_idx, fake_idx = np.where(y["train"] == 0)[0], np.where(y["train"] == 1)[0]
        for n in (100, 500, 2000, len(real_idx)):
            idx = np.concatenate([rng.choice(real_idx, min(n, len(real_idx)), replace=False),
                                  rng.choice(fake_idx, min(n, len(fake_idx)), replace=False)])
            c = LogisticRegression(C=C, max_iter=3000, random_state=SEED).fit(F_["train"][idx], y["train"][idx])
            accs = {g: binary_metrics(y[f"test_{g}"], c.predict_proba(F_[f"test_{g}"])[:, 1]) for g in GENERATORS}
            res["train_size_ablation"][int(n)] = {
                "in_dist_acc": accs["stable_diffusion_v_1_4"]["acc"],
                "mean_acc": float(np.mean([a["acc"] for a in accs.values()])),
                "mean_auc": float(np.mean([a["auc"] for a in accs.values()]))}
            print(f"  n={n}/class: {res['train_size_ablation'][int(n)]}")

    elif args.task == "iffi":
        data = {s: iffi_items(s) for s in ("train", "val", "test")}
        classes = data["train"][1]
        F_ = {s: features(f"iffi_{s}", arch, lambda s=s: encode_paths(enc, [p for p, _ in data[s][0]], dev))
              for s in data}
        y = {s: np.array([l for _, l in data[s][0]]) for s in data}
        t0 = time.time()
        clf, C = fit_logreg(F_["train"], y["train"], F_["val"], y["val"], Cs=(1.0, 10.0, 100.0, 1000.0))
        prob = clf.predict_proba(F_["test"])
        m = multiclass_metrics(y["test"], prob.argmax(1))
        m["top3"] = topk_accuracy(y["test"], prob, 3)
        res.update(C=C, classes=classes, train_time_s=time.time() - t0, test=m)
        np.savez(preds / f"iffi_clip_{arch}.npz", y=y["test"], prob=prob)
        print(f"[iffi/clip] acc {m['acc']:.2f}  macro-F1 {m['macro_f1']:.2f}  top3 {m['top3']:.2f}")
        joblib.dump(clf, CKPT / f"iffi_clip_{arch}.joblib")

    else:  # edits
        data = {s: edit_items(s) for s in ("train", "val", "test")}
        F_ = {s: features(f"edits_{s}", arch, lambda s=s: encode_paths(enc, [p for p, _ in data[s]], dev))
              for s in data}
        Y = {s: np.array([t for _, t in data[s]]) for s in data}
        best = None
        for a in (0.01, 0.1, 1.0, 10.0):
            r = Ridge(alpha=a).fit(F_["train"], Y["train"])
            mae = np.abs(r.predict(F_["val"]) - Y["val"]).mean()
            if best is None or mae < best[0]:
                best = (mae, a, r)
        P = best[2].predict(F_["test"])
        res.update(alpha=best[1], test=regression_metrics(Y["test"], P, EDIT_PARAMS))
        np.savez(preds / f"edits_clip_{arch}.npz", Y=Y["test"], P=P)
        print(f"[edits/clip ridge] MAE {res['test']['mae_mean']:.4f}  R2 {res['test']['r2_mean']:.3f}")
    save_json(res, RESULTS / f"clip_{args.task}_{arch}.json")


if __name__ == "__main__":
    main()
