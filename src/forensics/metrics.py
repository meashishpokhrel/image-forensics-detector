"""Evaluation metrics for the three tasks."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             mean_absolute_error, r2_score, roc_auc_score)


def binary_metrics(y_true, p_fake, thr: float = 0.5) -> dict:
    """y_true: 1 = AI-generated. p_fake: predicted probability of being AI-generated."""
    y_true = np.asarray(y_true).astype(int)
    p_fake = np.asarray(p_fake, dtype=float)
    pred = (p_fake >= thr).astype(int)
    out = {
        "acc": 100 * accuracy_score(y_true, pred),
        "f1": 100 * f1_score(y_true, pred, zero_division=0),
        "real_acc": 100 * float((pred[y_true == 0] == 0).mean()) if (y_true == 0).any() else float("nan"),
        "fake_acc": 100 * float((pred[y_true == 1] == 1).mean()) if (y_true == 1).any() else float("nan"),
        "n": int(len(y_true)),
    }
    if len(np.unique(y_true)) == 2:
        out["auc"] = float(roc_auc_score(y_true, p_fake))
        out["ap"] = float(average_precision_score(y_true, p_fake))
    return out


def multiclass_metrics(y_true, y_pred, labels=None) -> dict:
    return {
        "acc": 100 * accuracy_score(y_true, y_pred),
        "macro_f1": 100 * f1_score(y_true, y_pred, average="macro"),
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def topk_accuracy(y_true, scores, k: int = 3) -> float:
    top = np.argsort(-np.asarray(scores), axis=1)[:, :k]
    return 100 * float(np.mean([y in t for y, t in zip(y_true, top)]))


# label range of each edit parameter; predictions are clipped to it, as in the web app
EDIT_RANGE = {"sharpen": (0.0, 1.0), "blur": (0.0, 1.0)}


def regression_metrics(Y, P, names) -> dict:
    """MAE and R^2 over all images, Pearson r over the images where the edit was applied.

    Predictions are first clipped to the label range of each parameter
    ([-1, 1] for the colour edits, [0, 1] for sharpen and blur)."""
    Y = np.asarray(Y, dtype=float)
    P = np.asarray(P, dtype=float).copy()
    for j, n in enumerate(names):
        lo, hi = EDIT_RANGE.get(n, (-1.0, 1.0))
        P[:, j] = np.clip(P[:, j], lo, hi)
    out = {"mae_mean": float(mean_absolute_error(Y, P))}
    for j, n in enumerate(names):
        edited = Y[:, j] != 0
        out[n] = {
            "mae": float(mean_absolute_error(Y[:, j], P[:, j])),
            "r2": float(r2_score(Y[:, j], P[:, j])),
            "mae_edited": float(np.abs(Y[edited, j] - P[edited, j]).mean()),
            "mae_untouched": float(np.abs(P[~edited, j]).mean()),
            "pearson": float(np.corrcoef(Y[edited, j], P[edited, j])[0, 1]) if P[edited, j].std() > 0 else 0.0,
        }
    out["r2_mean"] = float(np.mean([out[n]["r2"] for n in names]))
    return out
