"""Hand-crafted image features for the classical baselines (SVM / XGBoost).

79 features per image, grouped as:
    colour statistics (RGB + HSV mean / std)                    12
    HSV histograms (12 hue, 6 saturation, 6 value bins)         24
    gradient statistics (Sobel magnitude) + edge density         5
    uniform LBP histogram (P = 8, R = 1)                        10
    radial (azimuthally averaged) log power spectrum            16
    high-frequency energy ratio                                  1
    noise residual statistics (image - Gaussian blur)            7
    clipped-pixel fractions                                      2
    JPEG 8x8 blockiness                                          2
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from scipy.stats import kurtosis, skew
from skimage.feature import local_binary_pattern

N_RADIAL = 16


def radial_spectrum(gray: np.ndarray, n_bins: int = N_RADIAL):
    f = np.fft.fftshift(np.fft.fft2(gray - gray.mean()))
    mag = np.log1p(np.abs(f))
    h, w = gray.shape
    yy, xx = np.indices((h, w))
    r = np.hypot(yy - h / 2, xx - w / 2)
    r = r / r.max()
    bins = np.minimum((r * n_bins).astype(int), n_bins - 1)
    prof = np.bincount(bins.ravel(), mag.ravel(), n_bins) / np.maximum(np.bincount(bins.ravel(), None, n_bins), 1)
    power = np.abs(f) ** 2
    hf = power[r > 0.5].sum() / (power.sum() + 1e-8)
    return prof / (prof.max() + 1e-8), hf


def blockiness(gray: np.ndarray):
    d_h = np.abs(np.diff(gray, axis=1))
    d_v = np.abs(np.diff(gray, axis=0))
    edge_h = d_h[:, 7::8].mean() if d_h.shape[1] > 8 else 0.0
    edge_v = d_v[7::8, :].mean() if d_v.shape[0] > 8 else 0.0
    return [edge_h / (d_h.mean() + 1e-8), edge_v / (d_v.mean() + 1e-8)]


def extract(img: np.ndarray) -> np.ndarray:
    """img: H x W x 3 uint8 RGB."""
    rgb = img.astype(np.float32) / 255.0
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
    gray8 = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    gray = gray8.astype(np.float32) / 255.0
    feats = []
    feats += list(rgb.reshape(-1, 3).mean(0)) + list(rgb.reshape(-1, 3).std(0))
    hsv_n = hsv / np.array([180.0, 255.0, 255.0], dtype=np.float32)
    feats += list(hsv_n.reshape(-1, 3).mean(0)) + list(hsv_n.reshape(-1, 3).std(0))
    for c, bins in zip(range(3), (12, 6, 6)):
        h, _ = np.histogram(hsv_n[..., c], bins=bins, range=(0, 1))
        feats += list(h / h.sum())
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    feats += [mag.mean(), mag.std(), np.percentile(mag, 50), np.percentile(mag, 90), (mag > 0.25).mean()]
    lbp = local_binary_pattern(gray8, P=8, R=1, method="uniform")
    h, _ = np.histogram(lbp, bins=10, range=(0, 10))
    feats += list(h / h.sum())
    prof, hf = radial_spectrum(gray)
    feats += list(prof) + [hf]
    res = gray - cv2.GaussianBlur(gray, (0, 0), 1.0)
    r = res.ravel()
    feats += [r.std(), np.abs(r).mean(), float(kurtosis(r)), float(skew(r))]
    res_c = rgb - cv2.GaussianBlur(rgb, (0, 0), 1.0)
    feats += list(res_c.reshape(-1, 3).std(0))
    feats += [(img <= 2).mean(), (img >= 253).mean()]
    feats += blockiness(gray * 255)
    return np.nan_to_num(np.asarray(feats, dtype=np.float32))


def _from_path(path):
    from PIL import Image

    return extract(np.array(Image.open(path).convert("RGB")))


def extract_many(images=None, paths=None, workers: int = 6, chunksize: int = 64) -> np.ndarray:
    with ProcessPoolExecutor(workers) as pool:
        if paths is not None:
            out = list(pool.map(_from_path, paths, chunksize=chunksize))
        else:
            out = list(pool.map(extract, images, chunksize=chunksize))
    return np.stack(out)
