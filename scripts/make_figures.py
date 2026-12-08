"""Create every figure and the LaTeX/Markdown-ready tables used in the report.

    python scripts/make_figures.py

Reads the JSON files in results/ and writes PNGs to figures/ and a summary of
all numbers to results/summary.md.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from forensics.config import (CKPT, EDIT_PARAMS, FIGURES, GEN_SHORT, GENERATORS, RESULTS,  # noqa: E402
                              get_device, load_json, save_json)
from forensics.data import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from forensics.gradcam import GradCAM  # noqa: E402
from forensics.models import build_model  # noqa: E402
from forensics.plotting import GRID, METHOD_COLORS, MUTED, SLOTS, TEXT, setup  # noqa: E402

GEN_ORDER = GENERATORS


def maybe(path):
    p = RESULTS / path
    return load_json(p) if p.exists() else None


def detector_results():
    """method name -> {'cifake': metrics, 'genimage': {gen: metrics}}"""
    out = {}
    for ds in ("cifake", "genimage"):
        b = maybe(f"baseline_{ds}.json")
        if b:
            out.setdefault("SVM (hand-crafted)", {})[ds] = b["svm"]["test"]
            out.setdefault("XGBoost (hand-crafted)", {})[ds] = b["xgb"]["test"]
        for key, name in (("cnn", "Simple CNN"), ("resnet18", "ResNet-18"), ("effnet_b0", "EfficientNet-B0")):
            d = maybe(f"detector_{ds}_{key}.json")
            if d:
                out.setdefault(name, {})[ds] = d["test"]
        c = maybe(f"clip_{ds}_ViT-B-32.json")
        if c:
            out.setdefault("CLIP probe", {})[ds] = c["test"]
    return out


# --------------------------------------------------------------------------- Fig. 1
def fig_pipeline():
    """System overview, drawn for one IEEE column (3.5 in)."""
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    ax.set_xlim(0, 100), ax.set_ylim(0, 74), ax.axis("off")

    def box(x, y, w, h, title, body, color, lw=1.0):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.5",
                                    fc="white", ec=color, lw=lw))
        ax.text(x + w / 2, y + h - 1.4, title, ha="center", va="top", fontsize=6.6, weight="bold", color=TEXT)
        if body:
            ax.text(x + w / 2, y + h - 6.0, body, ha="center", va="top", fontsize=5.4, color=MUTED,
                    linespacing=1.2)

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=6, lw=0.7,
                                     color=MUTED, shrinkA=0, shrinkB=0))

    box(1, 57, 27, 15, "Input photo", "any size,\nJPEG or PNG", MUTED)
    box(36, 57, 63, 15, "Pre-processing (same as training)",
        "short side to 256 px, 256\u00d7256 center crop,\nJPEG q95 round trip, 224\u00d7224 center crop", MUTED)
    arrow(28.8, 64.5, 35.2, 64.5)
    cols = [(1, "AI-image detector", "frozen CLIP ViT-B/32\n512-d embedding\n+ logistic regression\n(ResNet-18 as a\nsecond opinion)", SLOTS[5]),
            (34.5, "Edit regressor", "ResNet-18,\nImageNet init,\n6 linear outputs:\nbrightness, contrast,\nsaturation, warmth,\nsharpen, blur", SLOTS[3]),
            (68, "Filter classifier", "ResNet-18,\nImageNet init,\n17-way softmax:\nOriginal + 16\nInstagram filters", SLOTS[0])]
    for x, t, b_, c in cols:
        box(x, 19, 31, 31, t, b_, c, lw=1.2)
        arrow(67.5, 56.2, x + 15.5, 50.8)
    box(1, 1, 98, 11, "Web-app report",
        "P(AI-generated)  |  six edit strengths  |  top-3 filters with probabilities", MUTED)
    for x, *_ in cols:
        arrow(x + 15.5, 18.2, x + 15.5, 12.8)
    fig.savefig(FIGURES / "fig1_pipeline.png", dpi=300)
    plt.close(fig)


# --------------------------------------------------------------------------- cross-generator
CROSS_METHODS = ["XGBoost (hand-crafted)", "Simple CNN", "ResNet-18", "EfficientNet-B0", "CLIP probe"]


def fig_cross_gen(res, key="auc"):
    methods = [m for m in CROSS_METHODS if m in res and "genimage" in res[m]]
    fig, ax = plt.subplots(figsize=(3.5, 2.15))
    n = len(methods)
    width = 0.84 / n
    x = np.arange(len(GEN_ORDER))
    for i, m in enumerate(methods):
        vals = [res[m]["genimage"][g][key] for g in GEN_ORDER]
        ax.bar(x + (i - (n - 1) / 2) * width, vals, width * 0.86, color=METHOD_COLORS[m], label=m,
               linewidth=0)
    chance = 0.5 if key == "auc" else 50
    ax.axhline(chance, color=MUTED, lw=0.6, ls=(0, (3, 3)))
    labels = [GEN_SHORT[g].replace("SD v", "SD ") for g in GEN_ORDER]
    labels[0] += " (train)"
    ax.set_xticks(x, labels, fontsize=6.3, rotation=30, ha="right", rotation_mode="anchor")
    ax.set_ylabel("ROC AUC" if key == "auc" else "Accuracy (%)")
    ax.set_ylim((0.0, 1.0) if key == "auc" else (0, 100))  # bars start at zero, so AUC < 0.5 stays visible
    ax.axvspan(-0.5, 0.5, color="#f2f2f2", zorder=0)
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=0.9, columnspacing=0.8,
              fontsize=6)
    fig.savefig(FIGURES / "fig_cross_generator.png", dpi=300)
    plt.close(fig)


# --------------------------------------------------------------------------- robustness
def fig_robustness():
    r = maybe("robustness.json")
    if not r:
        return
    r = r["results"]
    names = {"xgb": "XGBoost (hand-crafted)", "resnet18": "ResNet-18", "effnet_b0": "EfficientNet-B0",
             "clip": "CLIP probe"}
    perts = list(r)
    labels = {"clean": "clean", "jpeg_q90": "JPEG 90", "jpeg_q75": "JPEG 75", "jpeg_q50": "JPEG 50",
              "resize_0.5": "down x0.5", "blur_s1": "blur s=1", "sharpen": "sharpen", "brightness+": "bright +",
              "contrast+": "contrast +", "saturation+": "satur. +", "warm": "warmer"}
    dets = [k for k in names if k in r["clean"]]
    fig, ax = plt.subplots(figsize=(3.5, 2.0))
    n = len(dets)
    width = 0.8 / n
    x = np.arange(len(perts))
    for i, d in enumerate(dets):
        ax.bar(x + (i - (n - 1) / 2) * width, [r[p][d]["acc"] for p in perts], width * 0.88,
               color=METHOD_COLORS[names[d]], label=names[d])
    ax.axhline(50, color=MUTED, lw=0.7, ls=(0, (3, 3)))
    ax.set_xticks(x, [labels.get(p, p) for p in perts], rotation=45, ha="right")
    ax.set_ylabel("Accuracy on SD v1.4 test (%)")
    ax.set_ylim(0, 102)
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=1)
    fig.savefig(FIGURES / "fig_robustness.png", dpi=300)
    plt.close(fig)


# --------------------------------------------------------------------------- IFFI confusion
def fig_confusion():
    # the filter model used by the web app (chosen before testing, not by test accuracy)
    f = RESULTS / "filter_iffi_resnet18.json"
    if not f.exists():
        return
    best = load_json(f)
    cm = np.array(best["test"]["confusion"], dtype=float)
    cm = cm / cm.sum(1, keepdims=True) * 100
    cls = best["classes"]
    fig, ax = plt.subplots(figsize=(3.5, 3.2))
    ax.grid(False)
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(len(cls)), cls, rotation=90, fontsize=6)
    ax.set_yticks(range(len(cls)), cls, fontsize=6)
    for i in range(len(cls)):
        for j in range(len(cls)):
            if cm[i, j] >= 5:
                ax.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center", fontsize=4.8,
                        color="white" if cm[i, j] > 55 else TEXT)
    ax.set_xlabel("Predicted filter"), ax.set_ylabel("True filter")
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.ax.tick_params(labelsize=6)
    cb.set_label("% of true class", fontsize=6.5)
    fig.savefig(FIGURES / "fig_iffi_confusion.png", dpi=300)
    plt.close(fig)
    return best["tag"]


# --------------------------------------------------------------------------- edit scatter
def fig_edit_scatter():
    # the regressor the web app uses: lowest validation MAE of the two ResNet-18 variants
    from forensics.inference import Analyzer
    ck = Analyzer._best_edit_ckpt(CKPT)
    if ck is None:
        return
    d = np.load(RESULTS / "preds" / f"{ck.stem}.npz")
    Y, P = d["Y"], d["P"].copy()
    for j, k in enumerate(EDIT_PARAMS):  # clip to the label range, as in the metrics and the app
        P[:, j] = np.clip(P[:, j], 0.0 if k in ("sharpen", "blur") else -1.0, 1.0)
    fig, axes = plt.subplots(2, 3, figsize=(3.5, 2.55))
    rng = np.random.default_rng(0)
    for j, (ax, k) in enumerate(zip(axes.ravel(), EDIT_PARAMS)):
        active = Y[:, j] != 0
        idx = rng.permutation(np.where(active)[0])[:600]
        ax.scatter(Y[idx, j], P[idx, j], s=2, alpha=0.35, color=SLOTS[3], linewidths=0)
        lo = 0 if k in ("sharpen", "blur") else -1
        ax.plot([lo, 1], [lo, 1], color=MUTED, lw=0.7, ls=(0, (3, 2)))
        r = np.corrcoef(Y[active, j], P[active, j])[0, 1]
        ax.set_title(f"{k} (r={r:.2f})", fontsize=7, pad=2)
        ax.set_xlim(lo - 0.05, 1.05), ax.set_ylim(lo - 0.08, 1.08)
        ax.tick_params(labelsize=5.5, length=2, pad=1)
        ax.grid(True, axis="both", lw=0.4)
    fig.text(0.5, 0.0, "true edit strength", ha="center", fontsize=7)
    fig.text(0.0, 0.5, "predicted", va="center", rotation=90, fontsize=7)
    fig.tight_layout(pad=0.6, h_pad=0.6, w_pad=0.4)
    fig.savefig(FIGURES / "fig_edit_scatter.png", dpi=300)
    plt.close(fig)


# --------------------------------------------------------------------------- qualitative + Grad-CAM
def fig_qualitative():
    ck = CKPT / "genimage_resnet18.pt"
    if not ck.exists():
        return
    dev = get_device()
    model = build_model("resnet18", 1, pretrained=False)
    model.load_state_dict(torch.load(ck, map_location="cpu"))
    model.to(dev).eval()
    cam = GradCAM(model, model.layer4)
    clip_p = {}
    for g in GEN_ORDER:
        f = RESULTS / "preds" / f"genimage_clip_ViT-B-32_{g}.npz"
        if f.exists():
            d = np.load(f, allow_pickle=True)
            clip_p.update(dict(zip(d["paths"], d["p"])))
    picks = [("stable_diffusion_v_1_4", 0), ("stable_diffusion_v_1_4", 1), ("Midjourney", 1), ("BigGAN", 1)]
    fig, axes = plt.subplots(2, len(picks), figsize=(3.5, 2.05))
    shown = []
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    for j, (g, lab) in enumerate(picks):
        from forensics.data import genimage_items
        paths = [p for p, l in genimage_items("test", g) if l == lab]
        path = paths[11]
        img = Image.open(path).convert("RGB")
        crop = img.crop((16, 16, 240, 240))
        x = ((torch.from_numpy(np.asarray(crop).copy()).permute(2, 0, 1).float() / 255 - mean) / std).unsqueeze(0).to(dev)
        heat, logit = cam(x)
        p_res = float(torch.sigmoid(torch.tensor(logit)))
        axes[0, j].imshow(crop)
        axes[1, j].imshow(crop)
        axes[1, j].imshow(heat, cmap="inferno", alpha=0.5)
        title = ("ImageNet (real)" if lab == 0 else f"{GEN_SHORT[g]} (fake)")
        axes[0, j].set_title(title, fontsize=6.3, pad=2)
        txt = f"ResNet {p_res:.2f}"
        shown.append({"generator": g, "label": int(lab), "path": str(Path(path).name), "p_resnet": p_res,
                      "p_clip": float(clip_p[path]) if path in clip_p else None})
        if path in clip_p:
            txt = f"CLIP {clip_p[path]:.2f}\n" + txt
        axes[1, j].set_xlabel(txt, fontsize=5.8, labelpad=2, linespacing=1.1)
        for a in axes[:, j]:
            a.set_xticks([]), a.set_yticks([])
            a.grid(False)
            for s in a.spines.values():
                s.set_visible(False)
    fig.tight_layout(pad=0.3, w_pad=0.3, h_pad=0.4)
    fig.savefig(FIGURES / "fig2_qualitative.png", dpi=300)
    plt.close(fig)
    save_json(shown, RESULTS / "qualitative.json")  # the probabilities printed under the figure


# --------------------------------------------------------------------------- summary tables
def summary(res):
    lines = ["# Summary of results\n", "## AI detection (in-distribution)\n",
             "| Method | CIFAKE Acc | CIFAKE F1 | CIFAKE AUC | GenImage SD1.4 Acc | F1 | AUC |", "|---|---|---|---|---|---|---|"]
    for m in METHOD_COLORS:
        if m not in res:
            continue
        c = res[m].get("cifake")
        g = res[m].get("genimage", {}).get("stable_diffusion_v_1_4")
        fmt = lambda d: (f"{d['acc']:.2f} | {d['f1']:.2f} | {d.get('auc', float('nan')):.4f}" if d else "- | - | -")  # noqa: E731
        lines.append(f"| {m} | {fmt(c)} | {fmt(g)} |")
    lines += ["\n## Cross-generator accuracy / AUC (trained on SD v1.4)\n",
              "| Method | " + " | ".join(GEN_SHORT[g] for g in GEN_ORDER) + " | Mean acc (all 8) | Mean AUC (all 8) |",
              "|---" * (len(GEN_ORDER) + 3) + "|"]
    for m in METHOD_COLORS:
        if m in res and "genimage" in res[m]:
            accs = [res[m]["genimage"][g]["acc"] for g in GEN_ORDER]
            aucs = [res[m]["genimage"][g]["auc"] for g in GEN_ORDER]
            lines.append(f"| {m} | " + " | ".join(f"{a:.1f}/{u:.3f}" for a, u in zip(accs, aucs))
                         + f" | {np.mean(accs):.2f} | {np.mean(aucs):.4f} |")
            lines.append(f"| {m} (real/fake acc) | " + " | ".join(
                f"{res[m]['genimage'][g]['real_acc']:.0f}/{res[m]['genimage'][g]['fake_acc']:.0f}" for g in GEN_ORDER) + " | | |")
    unseen = GEN_ORDER[1:]
    lines += ["\n## Mean over the seven unseen generators\n", "| Method | Acc | AUC |", "|---|---|---|"]
    rows = [(m, res[m]["genimage"]) for m in METHOD_COLORS if m in res and "genimage" in res[m]]
    c16 = maybe("clip_genimage_ViT-B-16.json")
    if c16:
        rows.append(("CLIP probe, ViT-B/16 (ablation)", c16["test"]))
    sc = maybe("detector_genimage_resnet18_scratch.json")
    if sc:
        rows.append(("ResNet-18, random init (ablation)", sc["test"]))
    for m, t in rows:
        lines.append(f"| {m} | {np.mean([t[g]['acc'] for g in unseen]):.1f} | {np.mean([t[g]['auc'] for g in unseen]):.3f} |")

    # filters
    lines += ["\n## Instagram-filter classification (IFFI test, 17 classes)\n",
              "| Method | Acc | Macro-F1 | Top-3 |", "|---|---|---|---|"]
    b = maybe("baseline_iffi.json")
    if b:
        for k, n in (("svm", "SVM (hand-crafted)"), ("xgb", "XGBoost (hand-crafted)")):
            t = b[k]["test"]
            lines.append(f"| {n} | {t['acc']:.1f} | {t['macro_f1']:.1f} | {t['top3']:.1f} |" if "top3" in t
                         else f"| {n} | {t['acc']:.1f} | {t['macro_f1']:.1f} | - |")
    for k, n in (("cnn", "Simple CNN"), ("effnet_b0", "EfficientNet-B0"), ("resnet18", "ResNet-18")):
        d = maybe(f"filter_iffi_{k}.json")
        if d:
            t = d["test"]
            lines.append(f"| {n} | {t['acc']:.1f} | {t['macro_f1']:.1f} | {t['top3']:.1f} |")
    c = maybe("clip_iffi_ViT-B-32.json")
    if c:
        t = c["test"]
        lines.append(f"| CLIP probe | {t['acc']:.1f} | {t['macro_f1']:.1f} | {t['top3']:.1f} |")

    # edits
    cols = []
    e = maybe("edit_edits_resnet18.json")
    if e:
        cols.append(("Mean predictor", e["test"]["mean_predictor"]))
    c = maybe("clip_edits_ViT-B-32.json")
    if c:
        cols.append(("CLIP + ridge", c["test"]))
    for tag, n in (("resnet18", "ResNet-18 (ImageNet init)"), ("resnet18_scratch", "ResNet-18 (random init)")):
        d = maybe(f"edit_edits_{tag}.json")
        if d:
            cols.append((n, d["test"]))
    if cols:
        lines += ["\n## Edit-strength estimation (MAE and R2 on all test images, Pearson r on edited images only)\n",
                  "| Parameter | " + " | ".join(n for n, _ in cols) + " |", "|---" * (len(cols) + 1) + "|"]
        for k in EDIT_PARAMS:
            lines.append(f"| {k} | " + " | ".join(f"{t[k]['mae']:.3f}" for _, t in cols) + " |")
        lines.append("| mean MAE | " + " | ".join(f"{t['mae_mean']:.3f}" for _, t in cols) + " |")
        lines.append("| mean R2 | " + " | ".join(f"{abs(t['r2_mean']) if abs(t['r2_mean']) < 0.005 else t['r2_mean']:.2f}"
                                                  for _, t in cols) + " |")
        lines.append("| mean r (edited) | " + " | ".join(
            "-" if n == "Mean predictor" else f"{np.mean([t[k]['pearson'] for k in EDIT_PARAMS]):.2f}"
            for n, t in cols) + " |")

    # robustness
    r = maybe("robustness.json")
    if r:
        rr = r["results"]
        dets = list(rr["clean"])
        lines += ["\n## Robustness: accuracy on SD v1.4 test images after post-processing\n",
                  "| Perturbation | " + " | ".join(dets) + " |", "|---" * (len(dets) + 1) + "|"]
        for pert, v in rr.items():
            lines.append(f"| {pert} | " + " | ".join(f"{v[d]['acc']:.1f}" for d in dets) + " |")

    # cross-task
    x = maybe("cross_task.json")
    if x:
        lines += ["\n## Cross-task tests\n",
                  f"- Real IFFI photos flagged as AI: unfiltered {x['iffi_ai_rate_clip_original']:.1f}% (CLIP probe), "
                  f"{x['iffi_ai_rate_resnet_original']:.1f}% (ResNet-18); filtered {x['iffi_ai_rate_clip_filtered']:.1f}% / "
                  f"{x['iffi_ai_rate_resnet_filtered']:.1f}%",
                  f"- Unfiltered ImageNet photos flagged as AI: {x['imagenet_ai_rate']['clip']:.1f}% (CLIP), "
                  f"{x['imagenet_ai_rate']['resnet']:.1f}% (ResNet-18)",
                  f"- Unfiltered ImageNet photos classified as 'Original' by the filter model: {x['imagenet_pred_original']:.1f}%",
                  f"- Mean |predicted edit| on unedited ImageNet photos: {x['imagenet_edit_mean_abs_all']:.3f}"]
    (RESULTS / "summary.md").write_text("\n".join(lines))


def main():
    setup()
    res = detector_results()
    fig_pipeline()
    if res:
        fig_cross_gen(res, "auc")
    fig_robustness()
    fig_confusion()
    fig_edit_scatter()
    fig_qualitative()
    summary(res)
    print("figures written to", FIGURES)


if __name__ == "__main__":
    main()
