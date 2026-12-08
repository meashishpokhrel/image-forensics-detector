"""A small, task-agnostic training loop (binary / multiclass / regression)."""
from __future__ import annotations

import gc
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .metrics import binary_metrics, multiclass_metrics, regression_metrics


def loss_fn(task: str, out, y):
    if task == "binary":
        return F.binary_cross_entropy_with_logits(out.squeeze(1), y.float())
    if task == "multiclass":
        return F.cross_entropy(out, y.long())
    if task == "regression":
        return F.mse_loss(out, y.float())
    raise ValueError(task)


def to_output(task: str, out):
    if task == "binary":
        return torch.sigmoid(out.squeeze(1))
    if task == "multiclass":
        return torch.softmax(out, 1)
    return out


@torch.no_grad()
def predict(model, loader, task, device):
    model.eval()
    ys, outs = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        outs.append(to_output(task, model(x)).float().cpu())
        ys.append(y.cpu() if torch.is_tensor(y) else torch.as_tensor(y))
    return torch.cat(ys).numpy(), torch.cat(outs).numpy()


def evaluate(task, y, out, names=None):
    if task == "binary":
        return binary_metrics(y, out)
    if task == "multiclass":
        return multiclass_metrics(y, out.argmax(1))
    return regression_metrics(y, out, names)


def _score(task, m):
    """Higher is better (used for model selection on the validation set)."""
    if task == "binary":
        return m.get("auc", m["acc"] / 100)
    if task == "multiclass":
        return m["acc"]
    return -m["mae_mean"]


def fit(model, train_loader, val_loader, task, device, epochs=5, lr=3e-4, wd=1e-4,
        ckpt_path: Path | None = None, names=None, warmup_frac=0.05, log=print):
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    total = epochs * len(train_loader)
    warm = max(1, int(warmup_frac * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    best, best_state, history = -1e9, None, []
    for ep in range(1, epochs + 1):
        model.train()
        t0, run, n = time.time(), 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            loss = loss_fn(task, model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            run += loss.item() * len(x)
            n += len(x)
        yv, ov = predict(model, val_loader, task, device)
        m = evaluate(task, yv, ov, names)
        m.pop("confusion", None)
        rec = {"epoch": ep, "train_loss": run / n, "val": m, "time_s": time.time() - t0}
        history.append(rec)
        key = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items() if not isinstance(v, dict)}
        log(f"  epoch {ep}/{epochs}  loss {run / n:.4f}  val {key}  ({rec['time_s']:.0f}s)")
        s = _score(task, m)
        if s > best:
            best = s
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if str(device).startswith("mps"):
            # return cached GPU memory between epochs; on an 8 GB machine the MPS cache
            # can otherwise grow until the system starts swapping
            gc.collect()
            torch.mps.empty_cache()
    model.load_state_dict(best_state)
    if ckpt_path:
        Path(ckpt_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, ckpt_path)
    return history
