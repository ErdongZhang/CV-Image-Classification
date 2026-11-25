"""
Experiment configuration.

A run is fully described by an `ExperimentConfig`, loaded from a YAML file and
optionally overridden from the command line with dotted keys, e.g.
`model.name=efficientnet_b0 train.epochs=20 data.train_per_class=10`.
The resolved config is saved next to the run's results.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    raw_dir: str = "data"                   # Kaggle layout: training/, validation/, monkey_labels.txt
    processed_dir: str = "data/processed"   # resized copy written by scripts/prepare_data.py
    short_side: int = 256                   # images are resized once so the short side is this long
    image_size: int = 224                   # model input size
    val_fraction: float = 0.15              # share of the official training set used for validation
    split_seed: int = 42                    # fixed: every run uses the same train/val/test split
    dedup_max_distance: int = 12            # pHash distance treated as the same photo (< 0: off)
    train_fraction: float = 1.0             # < 1.0 subsamples the training split (learning curve)
    train_per_class: int = 0                # > 0: keep this many training images per class instead
    resample_per_seed: bool = False         # draw a different training subset for every seed
    batch_size: int = 32
    num_workers: int = 4                    # results are reproducible for a fixed value only


@dataclass
class ModelConfig:
    name: str = "convnext_tiny"  # efficientnet_b0 | convnext_tiny | dinov2_vits14
    pretrained: bool = True
    finetune: str = "partial"    # head | partial | full (head = frozen backbone, cached features)


@dataclass
class TrainConfig:
    epochs: int = 15
    lr: float = 3e-4
    weight_decay: float = 1e-4
    label_smoothing: float = 0.0
    amp: bool = True                # mixed precision on CUDA
    channels_last: bool = True      # faster convolutions with AMP (CNNs only)
    feature_cache_dir: str = "cache/features"  # backbone features for finetune=head
    save_checkpoint: bool = True    # sweeps turn this off to save disk space
    min_steps: int = 0              # raise epochs until at least this many optimizer steps (tiny subsets)
    select_best: bool = True        # pick the best epoch on val; False = use the last epoch


@dataclass
class ExperimentConfig:
    name: str = "convnext_tiny"
    seed: int = 0                   # training randomness (init, shuffling, augmentation, dropout)
    output_dir: str = "runs"
    device: str = "auto"            # auto | cpu | cuda
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @property
    def run_dir(self) -> Path:
        return Path(self.output_dir) / self.name / f"seed{self.seed}"

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _parse_value(text: str) -> Any:
    """Parse a command-line value with YAML rules (numbers, booleans, strings)."""
    return yaml.safe_load(text)


def _apply(section: Any, key: str, value: Any) -> None:
    head, _, rest = key.partition(".")
    if not hasattr(section, head):
        raise KeyError(f"Unknown config key: {key}")
    if rest:
        _apply(getattr(section, head), rest, value)
        return
    current = getattr(section, head)
    if dataclasses.is_dataclass(current):
        raise KeyError(f"'{head}' is a section; set one of its fields instead")
    if isinstance(current, float) and isinstance(value, int) and not isinstance(value, bool):
        value = float(value)
    if current is not None and not isinstance(value, type(current)):
        raise TypeError(f"{key}: expected {type(current).__name__}, got {value!r}")
    setattr(section, head, value)


def _apply_dict(cfg: Any, values: dict[str, Any], prefix: str = "") -> None:
    for key, value in values.items():
        if isinstance(value, dict):
            _apply_dict(cfg, value, f"{prefix}{key}.")
        else:
            _apply(cfg, f"{prefix}{key}", value)


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> ExperimentConfig:
    """Build a config from defaults, an optional YAML file and `key=value` overrides."""
    cfg = ExperimentConfig()
    if path is not None:
        with open(path, encoding="utf-8") as f:
            _apply_dict(cfg, yaml.safe_load(f) or {})
    for item in overrides or []:
        key, sep, text = item.partition("=")
        if not sep:
            raise ValueError(f"Override must look like key=value, got {item!r}")
        _apply(cfg, key.strip(), _parse_value(text))
    return cfg


def save_config(cfg: ExperimentConfig, path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg.to_dict(), f, sort_keys=False)
