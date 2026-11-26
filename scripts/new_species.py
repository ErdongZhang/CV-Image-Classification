"""
What happens when a new species is added: label budget per new species.

Each of the 10 species in turn plays the "new" species. The other nine keep
their full training data (the system already in production); the new species
gets k labelled photos. Validation and test sets are unchanged, so the numbers
are comparable with the learning curve (notebook 03).

* k = 0: the new species is not yet labelled; a 9-species model sees it at the
  cameras. Measures how often it is confidently mislabelled (open-set risk).
* k = 1 ... 50: 10-species model, measured on the clean test set: recall of
  the new species, photos of other species wrongly called the new one, and
  accuracy on the nine existing species.
* k = all: reference, every species with full data.

Two training variants for k >= 1: plain cross-entropy (what happens without
any change) and class-weighted cross-entropy (weights inversely proportional
to class size), since 9 x ~90 photos vs. k photos is heavily imbalanced.

Training recipe = the DINOv2 learning-curve runs (frozen backbone, cached
features, linear head, AdamW, cosine schedule, >= 300 steps, last epoch kept).
The script first reproduces the full-data learning-curve runs as a check.

    python scripts/new_species.py            # 700 head trainings, about an hour on a GPU
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from monkeyclf import metrics
from monkeyclf.config import load_config
from monkeyclf.data import class_names, load_manifest, load_splits
from monkeyclf.engine import _feature_cache_path, _n_epochs, _predict_features, _train_linear_probe, resolve_device
from monkeyclf.seed import configure_determinism, set_seed

BUDGETS = [0, 1, 2, 5, 10, 20, 50, "all"]
SEEDS = [0, 1, 2, 3, 4]
REFERENCE = "runs/lc_dinov2_vits14_kall/seed{seed}/metrics.json"


def pick_new_species_photos(train: pd.DataFrame, label: int, k, seed: int) -> pd.DataFrame:
    """Keep k photos of `label` (distinct photos first, as in the learning curve), all others."""
    if k == "all":
        return train
    cls = train[train["label"] == label]
    shuffled = cls.loc[np.random.default_rng(seed).permutation(cls.index.to_numpy())]
    repeat = shuffled["group"].duplicated()
    order = np.concatenate([shuffled.index[~repeat], shuffled.index[repeat]])
    return train.drop(index=order[k:])


def train_head(cfg, features, train, val, n_classes, seed, device, weighted=False):
    def tensors(df):
        x = torch.tensor(np.stack([features[p] for p in df["path"]]), device=device)
        return x, torch.tensor(df["y"].to_numpy(), device=device)

    data = {"train": tensors(train), "val": tensors(val)}
    set_seed(seed)
    head = nn.Linear(next(iter(features.values())).shape[0], n_classes).to(device)
    head.reset_parameters()
    generator = torch.Generator().manual_seed(seed)
    weight = None
    if weighted:
        counts = np.bincount(train["y"], minlength=n_classes)
        weight = torch.tensor(len(train) / (n_classes * counts), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=cfg.train.label_smoothing)
    optimizer = torch.optim.AdamW(head.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    n_epochs = _n_epochs(cfg, len(train))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)
    _, _, state = _train_linear_probe(cfg, n_epochs, head, data, criterion, optimizer, scheduler,
                                      generator, verbose=False)
    head.load_state_dict(state)
    return head, tensors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="runs/lc_dinov2_vits14_k2/seed0/config.yaml")
    parser.add_argument("--policy", default="reports/routing_policy.json")
    parser.add_argument("--output", default="runs/new_species")
    args = parser.parse_args()

    configure_determinism()
    cfg = load_config(args.config)
    cfg.data.train_per_class = 0           # the script chooses the training photos itself
    device = resolve_device(cfg.device)
    cached = np.load(_feature_cache_path(cfg), allow_pickle=True)
    features = dict(zip(cached["paths"], cached["features"]))
    names = class_names(load_manifest(cfg.data.processed_dir))
    threshold = json.loads(Path(args.policy).read_text())["threshold"]
    df = load_splits(cfg.data)
    df["y"] = df["label"]
    train_all, val = df[df["split"] == "train"], df[df["split"] == "val"]
    test = df[(df["split"] == "test") & ~df["leaked"]]   # clean test set

    # Check: the recipe reproduces the full-data learning-curve runs
    for seed in SEEDS:
        head, tensors = train_head(cfg, features, train_all, val, len(names), seed, device)
        probs, y, _ = _predict_features(head, *tensors(test))
        expected = json.loads(Path(REFERENCE.format(seed=seed)).read_text())["test_clean"]["accuracy"]
        got = metrics.accuracy(y, probs.argmax(1))
        assert abs(got - expected) < 1e-9, f"seed {seed}: {got} != {expected} - recipe differs from the learning curve"
    print(f"Recipe check passed: reproduces the full-data learning-curve runs ({len(SEEDS)} seeds)")

    rows, unseen = [], []
    for new in range(len(names)):
        for seed in SEEDS:
            # k = 0: nine-species model, the new species is unknown to it
            keep = [c for c in range(len(names)) if c != new]
            remap = {c: i for i, c in enumerate(keep)}
            old = lambda d: d[d["label"] != new].assign(y=lambda x: x["label"].map(remap))
            head, tensors = train_head(cfg, features, old(train_all), old(val), len(keep), seed, device)
            x_new = torch.tensor(np.stack([features[p] for p in test.loc[test["label"] == new, "path"]]), device=device)
            with torch.no_grad():
                p_new = torch.softmax(head.eval()(x_new), 1).cpu().numpy()
            p_old, y_old, _ = _predict_features(head, *tensors(old(test)))
            for conf, pred in zip(p_new.max(1), p_new.argmax(1)):
                unseen.append({"new_species": names[new], "seed": seed, "confidence": float(conf),
                               "predicted_as": names[keep[pred]], "auto": bool(conf >= threshold)})
            rows.append({"new_species": names[new], "k": 0, "variant": "plain", "seed": seed,
                         "old_accuracy": metrics.accuracy(y_old, p_old.argmax(1)),
                         "unseen_auto_rate": float((p_new.max(1) >= threshold).mean()),
                         "old_auto_rate": float((p_old.max(1) >= threshold).mean())})

            # k >= 1: ten-species model with k photos of the new species
            for k in BUDGETS[1:]:
                train = pick_new_species_photos(train_all, new, k, seed)
                for variant in (["plain", "weighted"] if k != "all" else ["plain"]):
                    head, tensors = train_head(cfg, features, train, val, len(names), seed, device,
                                               weighted=variant == "weighted")
                    probs, y, _ = _predict_features(head, *tensors(test))
                    pred, conf = probs.argmax(1), probs.max(1)
                    is_new, is_old = y == new, y != new
                    wrong_as = pd.Series(pred[is_new & (pred != new)]).map(dict(enumerate(names)))
                    rows.append({
                        "new_species": names[new], "k": k, "variant": variant, "seed": seed,
                        "new_recall": float((pred[is_new] == new).mean()),
                        "false_alarms": int((pred[is_old] == new).sum()),     # other species called the new one
                        "old_accuracy": float((pred[is_old] == y[is_old]).mean()),
                        "accuracy": metrics.accuracy(y, pred),
                        "macro_f1": metrics.macro_f1(y, pred),
                        "new_auto_rate": float((conf[is_new] >= threshold).mean()),
                        "new_auto_accuracy": float((pred[is_new & (conf >= threshold)] == new).mean())
                        if (is_new & (conf >= threshold)).any() else math.nan,
                        "most_confused_with": wrong_as.mode().iat[0] if len(wrong_as) else "",
                    })
        print(f"  {names[new]:<26} done")

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "results.csv", index=False)
    pd.DataFrame(unseen).to_csv(out / "unseen_predictions.csv", index=False)
    (out / "settings.json").write_text(json.dumps(
        {"config": args.config, "threshold": threshold, "seeds": SEEDS, "budgets": BUDGETS,
         "n_test_new_species": test.groupby("label").size().rename(dict(enumerate(names))).to_dict()}, indent=2))
    print(f"{len(rows)} results -> {out / 'results.csv'}")


if __name__ == "__main__":
    main()
