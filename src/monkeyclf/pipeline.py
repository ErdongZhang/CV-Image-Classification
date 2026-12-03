"""
The screening model in use: train it once, save it, run it on a folder of new photos.

It is generation 3 (gate + 11-class classifier), trained by the same function as the runs of
notebook 03. The only difference: the 177 unknown training photos come from all 7 new species,
because no species has to be held out. How well it catches a species it has never seen is
therefore measured by the leave-one-species-out runs of notebook 03, not by this model.

A photo is filed automatically only if the gate and the classifier both call it known.
Everything else, including files that cannot be read, goes to manual review.
"""
from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image

from .data import (NEW_SPECIES_PROCESSED_DIR, NEW_SPECIES_SUFFIXES, PROCESSED_DIR, load_known,
                   load_new_species, resize_short_side, species_names, to_rgb)
from .features import KNOWN_CACHE, NEW_SPECIES_CACHE, compute_features, dinov2_features, resolve_device
from .models import predict_proba
from .screening import UNKNOWN_TRAIN_SHARE, draw_unknown, fit_screening

MODEL_PATH = Path("models/screening_model.pt")
FILED, REVIEW = "filed automatically", "manual review"


@dataclass
class ScreeningModel:
    gate: nn.Linear             # 384 features -> known / unknown
    threshold: float            # a photo with a higher unknown score goes to review
    classifier: nn.Linear       # 384 features -> the species + unknown (last output)
    species: list[str]

    def decide(self, x: np.ndarray, device: torch.device) -> pd.DataFrame:
        """One row per feature vector: decision, species (filed photos only), reason for review, scores."""
        unknown_score = predict_proba(self.gate, x, device)[:, 1]
        probs = predict_proba(self.classifier, x, device)
        pred = probs.argmax(1)
        gate_flag, unknown11 = unknown_score > self.threshold, pred == len(self.species)
        review = gate_flag | unknown11
        return pd.DataFrame({
            "decision": np.where(review, REVIEW, FILED),
            "species": [None if r else self.species[p] for r, p in zip(review, pred)],
            "reason": np.select([gate_flag, unknown11], ["gate: unknown species", "classifier: unknown species"], ""),
            "gate_unknown_score": unknown_score,
            "classifier_score": probs.max(1),
        })

    def save(self, path: str | Path = MODEL_PATH) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"gate": {k: v.cpu() for k, v in self.gate.state_dict().items()},
                    "classifier": {k: v.cpu() for k, v in self.classifier.state_dict().items()},
                    "threshold": self.threshold, "species": self.species}, path)

    @classmethod
    def load(cls, path: str | Path = MODEL_PATH, device: torch.device | None = None) -> "ScreeningModel":
        if not Path(path).exists():
            raise FileNotFoundError(f"{path} not found - run `python scripts/train.py` first")
        saved = torch.load(path, map_location="cpu", weights_only=True)

        def head(state):
            n_out, n_in = state["weight"].shape
            layer = nn.Linear(n_in, n_out)
            layer.load_state_dict(state)
            return layer.to(device or resolve_device()).eval()
        return cls(head(saved["gate"]), saved["threshold"], head(saved["classifier"]), saved["species"])


def train_screening_model(seed: int = 0, device: torch.device | None = None) -> tuple[ScreeningModel, pd.DataFrame]:
    """The final model, and its decisions on the 272 known test photos (a check, see the module text)."""
    device = device or resolve_device()
    known, new = load_known(), load_new_species()
    x_known = dinov2_features(known, PROCESSED_DIR, KNOWN_CACHE, device)
    x_new = dinov2_features(new, NEW_SPECIES_PROCESSED_DIR, NEW_SPECIES_CACHE, device)
    train, val, test = (known["split"].eq(s).to_numpy() for s in ("train", "val", "test"))
    names = species_names(known)
    chosen = draw_unknown(new[new["split"].eq("pool")], round(UNKNOWN_TRAIN_SHARE * train.sum()), seed)
    gate, threshold, classifier = fit_screening(x_known[train], known.loc[train, "label"].to_numpy(), x_new[chosen],
                                                x_known[val], len(names), seed, device)
    model = ScreeningModel(gate, threshold, classifier, names)
    check = model.decide(x_known[test], device).assign(true_species=known.loc[test, "species"].to_numpy())
    return model, check


def predict_folder(model: ScreeningModel, photo_dir: str | Path, device: torch.device | None = None) -> pd.DataFrame:
    """One row per photo in `photo_dir` (subfolders included). Photos get the same resizing as the training photos."""
    device, photo_dir = device or resolve_device(), Path(photo_dir)
    files = sorted(p for p in photo_dir.rglob("*") if p.is_file() and p.suffix.lower() in NEW_SPECIES_SUFFIXES)
    if not files:
        raise FileNotFoundError(f"No photos in {photo_dir}")
    names = [p.relative_to(photo_dir).as_posix() for p in files]
    with tempfile.TemporaryDirectory() as tmp:
        resized = {}                                     # row number -> resized copy
        for i, src in enumerate(files):
            try:
                with Image.open(src) as img:
                    resize_short_side(to_rgb(img)).save(Path(tmp) / f"{i}.jpg", quality=95)
                resized[i] = f"{i}.jpg"
            except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
                pass
        result = pd.DataFrame({"photo": names, "decision": REVIEW, "species": None, "reason": "file cannot be read",
                               "gate_unknown_score": np.nan, "classifier_score": np.nan}).astype({"species": object})
        if resized:
            decided = model.decide(compute_features(pd.DataFrame({"path": list(resized.values())}), tmp, device), device)
            decided.index = list(resized)
            for column in decided:
                result.loc[decided.index, column] = decided[column]
    return result
