"""Matplotlib defaults for IEEE two-column figures (Times, 8 pt) and a fixed
colour per method, so a method keeps its colour in every figure."""
from __future__ import annotations

import matplotlib.pyplot as plt

# categorical slots in fixed order (validated colour-blind-safe reference palette)
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]

METHOD_COLORS = {
    "SVM (hand-crafted)": SLOTS[0],
    "XGBoost (hand-crafted)": SLOTS[1],
    "Simple CNN": SLOTS[2],
    "ResNet-18": SLOTS[3],
    "EfficientNet-B0": SLOTS[4],
    "CLIP probe": SLOTS[5],
}

TEXT = "#191919"
MUTED = "#666666"
GRID = "#e3e3e3"


def setup():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": TEXT,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })
