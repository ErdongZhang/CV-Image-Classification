"""
Production use: identify the species on new photos and route each photo.

A routing policy (written by notebooks/04_human_in_the_loop.ipynb) names the
trained run to use and the confidence threshold:

* confidence >= threshold  -> "auto": the predicted species is accepted
* confidence <  threshold  -> "review": the photo goes to an expert

Images are preprocessed exactly as during training (bicubic resize of the
short side, centre crop).
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import torch
from PIL import Image

from .data import IMAGE_SUFFIXES, build_transforms, class_names, load_manifest, resize_short_side
from .engine import load_run_model, resolve_device


def load_policy(path: str | Path) -> dict:
    policy = json.loads(Path(path).read_text())
    for key in ("run_dir", "threshold"):
        if key not in policy:
            raise KeyError(f"Routing policy {path} has no '{key}'")
    return policy


def find_images(inputs: list[str | Path]) -> list[Path]:
    """Image files given directly or found (recursively) in the given folders."""
    found = []
    for item in map(Path, inputs):
        if item.is_dir():
            found += sorted(p for p in item.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
        elif item.suffix.lower() in IMAGE_SUFFIXES:
            found.append(item)
        else:
            raise ValueError(f"Not an image or folder: {item}")
    return found


@torch.no_grad()
def predict_images(run_dir: str | Path, images: list[str | Path], threshold: float,
                   device: str = "auto", batch_size: int = 32) -> pd.DataFrame:
    """One row per image: predicted species, confidence, runner-up and routing decision."""
    device = resolve_device(device)
    model, cfg = load_run_model(run_dir, device)
    names = class_names(load_manifest(cfg.data.processed_dir))
    transform = build_transforms(cfg.data, train=False)

    rows = []
    for start in range(0, len(images), batch_size):
        batch = images[start:start + batch_size]
        x = torch.stack([transform(resize_short_side(Image.open(p), cfg.data.short_side)) for p in batch])
        probs = torch.softmax(model(x.to(device)).float(), dim=1).cpu()
        top2 = probs.topk(2, dim=1)
        for path, values, indices in zip(batch, top2.values, top2.indices):
            confidence = float(values[0])
            rows.append({
                "image": str(path),
                "species": names[indices[0]],
                "confidence": confidence,
                "runner_up": names[indices[1]],
                "runner_up_confidence": float(values[1]),
                "decision": "auto" if confidence >= threshold else "review",
            })
    return pd.DataFrame(rows)
