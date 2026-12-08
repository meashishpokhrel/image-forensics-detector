"""Parametric photo edits used to build the edit-strength dataset and the
robustness tests.

Every edit is controlled by one number:
    brightness, contrast, saturation, warmth  in [-1, 1]   (0 = untouched)
    sharpen, blur                             in [0, 1]    (0 = untouched)
"""
from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from .config import EDIT_PARAMS

# how strong a value of +/-1 is
BRIGHTNESS_RANGE = 0.40   # factor 0.6 .. 1.4
CONTRAST_RANGE = 0.40     # factor 0.6 .. 1.4
SATURATION_RANGE = 0.60   # factor 0.4 .. 1.6
WARMTH_RANGE = 0.12       # red gain 0.88 .. 1.12, blue gain the opposite
SHARPEN_MAX_PERCENT = 250 # unsharp-mask amount at sharpen = 1
BLUR_MAX_SIGMA = 2.5      # Gaussian radius at blur = 1


def adjust_warmth(img: Image.Image, w: float) -> Image.Image:
    if abs(w) < 1e-6:
        return img
    a = np.asarray(img).astype(np.float32)
    a[..., 0] *= 1 + WARMTH_RANGE * w
    a[..., 2] *= 1 - WARMTH_RANGE * w
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def apply_edits(img: Image.Image, p: dict) -> Image.Image:
    img = img.convert("RGB")
    if p.get("brightness", 0):
        img = ImageEnhance.Brightness(img).enhance(1 + BRIGHTNESS_RANGE * p["brightness"])
    if p.get("contrast", 0):
        img = ImageEnhance.Contrast(img).enhance(1 + CONTRAST_RANGE * p["contrast"])
    if p.get("saturation", 0):
        img = ImageEnhance.Color(img).enhance(1 + SATURATION_RANGE * p["saturation"])
    if p.get("warmth", 0):
        img = adjust_warmth(img, p["warmth"])
    if p.get("sharpen", 0) > 0:
        img = img.filter(ImageFilter.UnsharpMask(radius=2, percent=int(SHARPEN_MAX_PERCENT * p["sharpen"]), threshold=0))
    if p.get("blur", 0) > 0:
        img = img.filter(ImageFilter.GaussianBlur(radius=BLUR_MAX_SIGMA * p["blur"]))
    return img


def sample_edit(rng: np.random.Generator, untouched: bool = False) -> dict:
    p = {k: 0.0 for k in EDIT_PARAMS}
    if untouched:
        return p
    for k in ("brightness", "contrast", "saturation", "warmth"):
        if rng.random() < 0.5:
            p[k] = float(rng.uniform(-1, 1))
    r = rng.random()  # sharpening and blurring are never applied together
    if r < 0.25:
        p["sharpen"] = float(rng.uniform(0.1, 1))
    elif r < 0.5:
        p["blur"] = float(rng.uniform(0.1, 1))
    return p


def jpeg(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def downscale(img: Image.Image, factor: float) -> Image.Image:
    w, h = img.size
    small = img.resize((int(w * factor), int(h * factor)), Image.BICUBIC)
    return small.resize((w, h), Image.BICUBIC)


# perturbations used in the robustness study (name -> function)
PERTURBATIONS = {
    "clean": lambda im: im,
    "jpeg_q90": lambda im: jpeg(im, 90),
    "jpeg_q75": lambda im: jpeg(im, 75),
    "jpeg_q50": lambda im: jpeg(im, 50),
    "resize_0.5": lambda im: downscale(im, 0.5),
    "blur_s1": lambda im: im.filter(ImageFilter.GaussianBlur(1.0)),
    "sharpen": lambda im: apply_edits(im, {"sharpen": 0.6}),
    "brightness+": lambda im: apply_edits(im, {"brightness": 0.75}),
    "contrast+": lambda im: apply_edits(im, {"contrast": 0.75}),
    "saturation+": lambda im: apply_edits(im, {"saturation": 0.75}),
    "warm": lambda im: apply_edits(im, {"warmth": 0.75}),
}
