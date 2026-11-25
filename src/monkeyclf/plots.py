"""
Shared chart style for the analysis notebooks.

Colours follow a validated categorical palette (first three slots pass the
colour-vision-deficiency checks for every pair). Each model keeps its colour in
every chart; text is never drawn in a series colour, and series are labelled
directly so identity never depends on colour alone.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#e4e3df"
NEUTRAL = "#b4b2ab"   # "other" / context marks

MODEL_COLORS = {
    "dinov2_vits14": "#2a78d6",    # blue
    "convnext_tiny": "#eb6834",    # orange
    "efficientnet_b0": "#1baf7a",  # aqua
}
MODEL_LABELS = {
    "dinov2_vits14": "DINOv2 (frozen + linear head)",
    "convnext_tiny": "ConvNeXt-Tiny",
    "efficientnet_b0": "EfficientNet-B0",
}
MODEL_ORDER = list(MODEL_COLORS)
FIGURE_DIR = Path("reports/figures")


def apply_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "figure.dpi": 110, "savefig.dpi": 150,
        "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelsize": 10, "axes.labelcolor": INK_SECONDARY, "text.color": INK,
        "axes.edgecolor": GRID, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "xtick.color": INK_SECONDARY, "ytick.color": INK_SECONDARY,
        "xtick.major.size": 0, "ytick.major.size": 0,
        "lines.linewidth": 2, "lines.markersize": 6,
        "legend.frameon": False, "legend.fontsize": 9,
    })


def save(fig, name: str) -> Path:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURE_DIR / f"{name}.png"
    fig.savefig(path, bbox_inches="tight")
    return path


def label_line_end(ax, x, y, text, color=INK, dy=0.0) -> None:
    """Direct label at the right end of a line (text in ink, not the series colour)."""
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points",
                va="center", ha="left", fontsize=9, color=color)


def image_pairs(pairs, root: str | Path, titles=None, size: int = 220):
    """Side-by-side thumbnails, one row per (path_a, path_b) pair."""
    root = Path(root)
    fig, axes = plt.subplots(len(pairs), 2, figsize=(5.2, 2.6 * len(pairs)), squeeze=False)
    for r, (a, b) in enumerate(pairs):
        for c, p in enumerate((a, b)):
            img = Image.open(root / p).convert("RGB")
            img.thumbnail((size, size))
            ax = axes[r, c]
            ax.imshow(np.asarray(img))
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.set_title(titles[r][c] if titles else p, fontsize=8, fontweight="normal", color=INK_SECONDARY)
    fig.tight_layout()
    return fig
