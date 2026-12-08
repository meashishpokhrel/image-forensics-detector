"""One object that runs every trained model on a single image.

Used by the web app (webapp/app.py) and by scripts/analyze_image.py.
"""
from __future__ import annotations

import io
from pathlib import Path

import joblib
import numpy as np
import torch
from PIL import Image

from .config import CKPT, EDIT_PARAMS, get_device, load_json, RESULTS
from .data import CLIP_MEAN, CLIP_STD, IMAGENET_MEAN, IMAGENET_STD
from .models import CLIPEncoder, build_model

SIZE = 256


def standardize(img: Image.Image) -> Image.Image:
    """Same preprocessing as the training data: shorter side 256, center crop,
    JPEG q95 round trip (removes PNG-vs-JPEG format cues)."""
    img = img.convert("RGB")
    w, h = img.size
    s = SIZE / min(w, h)
    img = img.resize((max(SIZE, round(w * s)), max(SIZE, round(h * s))), Image.BICUBIC)
    w, h = img.size
    l, t = (w - SIZE) // 2, (h - SIZE) // 2
    img = img.crop((l, t, l + SIZE, t + SIZE))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=95)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def to_tensor(img: Image.Image, mean, std, crop: int = 224) -> torch.Tensor:
    w, h = img.size
    l, t = (w - crop) // 2, (h - crop) // 2
    a = np.asarray(img.crop((l, t, l + crop, t + crop)), dtype=np.float32) / 255.0
    x = torch.from_numpy(a).permute(2, 0, 1)
    x = (x - torch.tensor(mean).view(3, 1, 1)) / torch.tensor(std).view(3, 1, 1)
    return x.unsqueeze(0)


class Analyzer:
    def __init__(self, ckpt_dir: Path = CKPT, device=None):
        self.dev = device or get_device()
        self.available = {}
        # 1) AI detection: CLIP linear probe (main model) + fine-tuned ResNet-18
        probe = ckpt_dir / "genimage_clip_ViT-B-32.joblib"
        if probe.exists():
            self.clip = CLIPEncoder("ViT-B-32", "openai").to(self.dev)
            self.probe = joblib.load(probe)
            self.available["clip"] = True
        res = ckpt_dir / "genimage_resnet18.pt"
        if res.exists():
            self.det_cnn = build_model("resnet18", 1, pretrained=False)
            self.det_cnn.load_state_dict(torch.load(res, map_location="cpu"))
            self.det_cnn.to(self.dev).eval()
            self.available["resnet"] = True
        # 2) edit-strength regressor: of the two ResNet-18 variants (ImageNet init / random init),
        #    use the one with the lower validation MAE (see results/edit_edits_*.json)
        ed = self._best_edit_ckpt(ckpt_dir)
        if ed is not None:
            self.edit = build_model("resnet18", len(EDIT_PARAMS), pretrained=False)
            self.edit.load_state_dict(torch.load(ed, map_location="cpu"))
            self.edit.to(self.dev).eval()
            self.available["edit"] = True
        # 3) Instagram-filter classifier
        flt = ckpt_dir / "iffi_resnet18.pt"
        meta = RESULTS / "filter_iffi_resnet18.json"
        if flt.exists() and meta.exists():
            self.filter_classes = load_json(meta)["classes"]
            self.filt = build_model("resnet18", len(self.filter_classes), pretrained=False)
            self.filt.load_state_dict(torch.load(flt, map_location="cpu"))
            self.filt.to(self.dev).eval()
            self.available["filter"] = True

    @staticmethod
    def _best_edit_ckpt(ckpt_dir: Path):
        best = None
        for tag in ("edits_resnet18", "edits_resnet18_scratch"):
            ck, meta = ckpt_dir / f"{tag}.pt", RESULTS / f"edit_{tag}.json"
            if not ck.exists():
                continue
            val = min(h["val"]["mae_mean"] for h in load_json(meta)["history"]) if meta.exists() else 1e9
            if best is None or val < best[0]:
                best = (val, ck)
        return best[1] if best else None

    @torch.no_grad()
    def analyze(self, img: Image.Image) -> dict:
        img = standardize(img)
        x_in = to_tensor(img, IMAGENET_MEAN, IMAGENET_STD).to(self.dev)
        out = {}
        scores = []
        if "clip" in self.available:
            f = self.clip(to_tensor(img, CLIP_MEAN, CLIP_STD).to(self.dev)).cpu().numpy()
            p = float(self.probe.predict_proba(f)[0, 1])
            out["ai_prob_clip"] = p
            scores.append(p)
        if "resnet" in self.available:
            p = float(torch.sigmoid(self.det_cnn(x_in)).item())
            out["ai_prob_resnet"] = p
            scores.append(p)
        if scores:
            out["ai_prob"] = out.get("ai_prob_clip", scores[0])
            out["verdict"] = "likely AI-generated" if out["ai_prob"] >= 0.5 else "likely a real photo"
            # the two detectors fail in different ways (CLIP: false alarms on studio/fashion photos,
            # ResNet-18: misses unfamiliar generators), so a disagreement is reported as such
            if len(scores) == 2 and (scores[0] >= 0.5) != (scores[1] >= 0.5):
                out["verdict"] = "uncertain: the two detectors disagree"
        if "edit" in self.available:
            v = self.edit(x_in).cpu().numpy()[0]
            lo = {"sharpen": 0.0, "blur": 0.0}
            out["edits"] = {k: float(np.clip(v[i], lo.get(k, -1.0), 1.0)) for i, k in enumerate(EDIT_PARAMS)}
        if "filter" in self.available:
            prob = torch.softmax(self.filt(x_in), 1).cpu().numpy()[0]
            top = np.argsort(-prob)[:3]
            out["filters"] = [{"name": self.filter_classes[i], "prob": float(prob[i])} for i in top]
        return out
