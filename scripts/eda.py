"""Exploratory data analysis: dataset sizes, simple colour statistics and the
average frequency spectrum of real vs. generated images.

    python scripts/eda.py
Writes results/eda.json and figures/fig_spectra.png, figures/fig_samples.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from forensics.config import FIGURES, GEN_SHORT, GENERATORS, RESULTS, save_json  # noqa: E402
from forensics.data import edit_items, genimage_items, iffi_items, load_cifake  # noqa: E402
from forensics.plotting import setup  # noqa: E402

N_SPEC = 400


def residual_spectrum(imgs):
    """Mean log-magnitude spectrum of the high-pass residual (gray - blur)."""
    acc = None
    for a in imgs:
        g = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
        r = g - cv2.GaussianBlur(g, (0, 0), 1.0)
        s = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(r))))
        acc = s if acc is None else acc + s
    return acc / len(imgs)


def color_stats(imgs):
    hsv = np.stack([cv2.cvtColor(a, cv2.COLOR_RGB2HSV).reshape(-1, 3).mean(0) for a in imgs])
    return {"saturation_mean": float(hsv[:, 1].mean() / 255), "value_mean": float(hsv[:, 2].mean() / 255)}


def load(paths):
    return [np.asarray(Image.open(p).convert("RGB")) for p in paths]


def main():
    setup()
    rng = np.random.default_rng(0)
    eda = {"cifake": {}, "genimage": {}, "iffi": {}, "edits": {}}
    for s in ("train", "val", "test"):
        x, y = load_cifake(s)
        eda["cifake"][s] = {"n": int(len(y)), "ai": int(y.sum()), "real": int((1 - y).sum())}
    for s in ("train", "val"):
        it = genimage_items(s)
        eda["genimage"][s] = {"n": len(it), "ai": sum(l for _, l in it)}
    eda["genimage"]["test"] = {g: len(genimage_items("test", g)) for g in GENERATORS}
    for s in ("train", "val", "test"):
        it, classes = iffi_items(s)
        eda["iffi"][s] = len(it)
        eda["edits"][s] = len(edit_items(s))
    eda["iffi"]["classes"] = classes

    # frequency spectra: CIFAKE + every GenImage generator
    spectra, stats = {}, {}
    x, y = load_cifake("test")
    idx_r = rng.choice(np.where(y == 0)[0], N_SPEC, replace=False)
    idx_f = rng.choice(np.where(y == 1)[0], N_SPEC, replace=False)
    spectra["CIFAKE (SD v1.4)"] = residual_spectrum(x[idx_f]) - residual_spectrum(x[idx_r])
    stats["CIFAKE"] = {"real": color_stats(x[idx_r]), "fake": color_stats(x[idx_f])}
    for g in GENERATORS:
        it = genimage_items("test", g)
        real = [p for p, l in it if l == 0]
        fake = [p for p, l in it if l == 1]
        r = load(rng.choice(real, min(N_SPEC, len(real)), replace=False))
        f = load(rng.choice(fake, min(N_SPEC, len(fake)), replace=False))
        spectra[GEN_SHORT[g]] = residual_spectrum(f) - residual_spectrum(r)
        stats[g] = {"real": color_stats(r), "fake": color_stats(f)}
    eda["color_stats"] = stats
    save_json(eda, RESULTS / "eda.json")

    fig, axes = plt.subplots(3, 3, figsize=(3.5, 3.75))
    for ax, (name, s) in zip(axes.ravel(), spectra.items()):
        v = np.percentile(np.abs(s), 99.5)
        ax.imshow(s, cmap="RdBu_r", vmin=-v, vmax=v)
        ax.set_title(name, fontsize=7, pad=2)
        ax.set_xticks([]), ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIGURES / "fig_spectra.png", dpi=300)
    plt.close(fig)

    # sample grid: one real and one fake per generator
    fig, axes = plt.subplots(2, 8, figsize=(7.16, 2.0))
    for j, g in enumerate(GENERATORS):
        it = genimage_items("test", g)
        for i, lab in enumerate((0, 1)):
            p = [q for q, l in it if l == lab][7]
            axes[i, j].imshow(Image.open(p))
            axes[i, j].set_xticks([]), axes[i, j].set_yticks([])
            if i == 0:
                axes[i, j].set_title(GEN_SHORT[g], fontsize=7)
        axes[0, 0].set_ylabel("real", fontsize=7)
        axes[1, 0].set_ylabel("generated", fontsize=7)
    fig.tight_layout(pad=0.2)
    fig.savefig(FIGURES / "fig_samples.png", dpi=250)
    plt.close(fig)
    print(eda)


if __name__ == "__main__":
    main()
