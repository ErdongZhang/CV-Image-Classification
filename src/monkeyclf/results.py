"""Load finished runs (runs/<name>/seed<k>/) for analysis."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

RUN_NAME = re.compile(r"^(?P<experiment>compare|lc)_(?P<model>[a-z0-9_]+?)(?:_k(?P<k>\d+|all))?(?:_(?P<lr>lr[\d.]+x))?$")


def parse_run_name(name: str) -> dict:
    m = RUN_NAME.match(name)
    if not m:
        raise ValueError(f"Unrecognised run name: {name}")
    k = m["k"]
    return {
        "experiment": m["experiment"],
        "model": m["model"],
        "per_class": None if k in (None, "all") else int(k),
        "lr_multiplier": {"lr0.33x": 1 / 3, "lr3x": 3.0}.get(m["lr"], 1.0),
    }


def load_runs(runs_dir: str | Path = "runs", pattern: str = "*") -> pd.DataFrame:
    """One row per (run, seed) with the headline numbers from metrics.json."""
    rows = []
    for path in sorted(Path(runs_dir).glob(f"{pattern}/seed*/metrics.json")):
        m = json.loads(path.read_text())
        rows.append({
            "run": path.parent.parent.name,
            **parse_run_name(path.parent.parent.name),
            "seed": m["seed"],
            "n_train": m["n_train"],
            "val_acc": m["val"]["accuracy"],
            "test_acc": m["test"]["accuracy"],
            "test_f1": m["test"]["macro_f1"],
            "test_ece": m["test"]["ece"],
            "clean_acc": m["test_clean"]["accuracy"],
            "clean_f1": m["test_clean"]["macro_f1"],
            "train_seconds": m["train_seconds"],
            "latency_ms_gpu": m["latency_ms_gpu"],
            "latency_ms_cpu": m["latency_ms_cpu"],
            "model_size_mb": m["model_size_mb"],
            "params_total": m["params_total"],
            "params_trainable": m["params_trainable"],
            "path": str(path.parent),
        })
    return pd.DataFrame(rows)


def load_predictions(run_dir: str | Path, split: str = "test") -> dict[str, np.ndarray]:
    """Softmax probabilities, labels, paths (and `leaked` flags for test) of one run."""
    with np.load(Path(run_dir) / f"predictions_{split}.npz", allow_pickle=True) as f:
        return {k: f[k] for k in f.files}
