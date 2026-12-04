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

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#e4e3df"
NEUTRAL = "#b4b2ab"   # "other" / context marks

MODEL_COLORS = {
    "dinov2_vits14": "#2a78d6",    # blue
    "convnext_tiny": "#eb6834",    # orange
}
MODEL_LABELS = {
    "dinov2_vits14": "DINOv2 (frozen + linear head)",
    "convnext_tiny": "ConvNeXt-Tiny",
}
GENERATION_COLORS = {"Gen 1": "#b4b2ab", "Gen 2": "#2a78d6", "Gen 3": "#1baf7a"}   # grey, blue, aqua


def species_label(name: str) -> str:
    """Display name for a species code: 'white_headed_capuchin' -> 'White-headed capuchin'."""
    return name.replace("_headed", "-headed").replace("_", " ").capitalize()


FIGURE_DIR = Path("results/figures")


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

