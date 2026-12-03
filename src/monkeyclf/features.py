"""
Frozen DINOv2 ViT-S/14 features: one 384-number vector per photo, computed once and cached.

All three generations use these features: the 10-class head (generation 1), the
known/unknown gate (generation 2) and the 11-class head (generation 3) are linear
layers trained on them, so the backbone runs once per photo, never during training.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch

from .data import IMAGE_SIZE, make_loader

BACKBONE = "vit_small_patch14_dinov2.lvd142m"   # self-supervised on 142 million unlabelled images
CACHE_DIR = Path("cache/features")
KNOWN_CACHE = CACHE_DIR / "dinov2_vits14_s256_i224.npz"
NEW_SPECIES_CACHE = CACHE_DIR / "gq_dinov2_vits14_s256_i224.npz"


def resolve_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_backbone(device: torch.device) -> torch.nn.Module:
    """DINOv2 without a classification head: returns the 384-number feature vector."""
    return timm.create_model(BACKBONE, pretrained=True, num_classes=0, img_size=IMAGE_SIZE).to(device).eval()


@torch.no_grad()
def compute_features(df: pd.DataFrame, root: str | Path, device: torch.device, batch_size: int = 32) -> np.ndarray:
    """Features of the resized photos in `df`, without the cache."""
    backbone = load_backbone(device)
    feats = []
    for images, _ in make_loader(df, root, batch_size):
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            feats.append(backbone(images.to(device)).float().cpu().numpy())
    return np.concatenate(feats)


def dinov2_features(df: pd.DataFrame, root: str | Path, cache_path: str | Path,
                    device: torch.device | None = None, batch_size: int = 32) -> np.ndarray:
    """Features of the photos in `df` (rows in df order); photos missing from the cache are computed and added."""
    cache_path = Path(cache_path)
    cache = {}
    if cache_path.exists():
        saved = np.load(cache_path, allow_pickle=True)
        cache = dict(zip(saved["paths"], saved["features"]))
    missing = df[~df["path"].isin(set(cache))]
    if len(missing):
        device = device or resolve_device()
        print(f"Computing DINOv2 features of {len(missing)} photos in {root}", flush=True)
        cache.update(zip(missing["path"], compute_features(missing, root, device, batch_size)))
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_path, paths=np.array(list(cache)), features=np.stack(list(cache.values())))
    return np.stack([cache[p] for p in df["path"]]).astype(np.float32)
