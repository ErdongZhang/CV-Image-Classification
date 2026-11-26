"""
Training and evaluation of one experiment.

`run_experiment(cfg)` trains a model, keeps the best epoch on the validation
split (or the last epoch with `train.select_best=false`), evaluates once on the
test split and writes everything needed for the analysis notebooks to
`cfg.run_dir`:

    config.yaml            resolved configuration
    history.csv            per-epoch loss / accuracy / learning rate
    metrics.json           summary metrics, timing, model size
    predictions_val.npz    softmax probabilities, labels and paths (val split)
    predictions_test.npz   same for the test split, plus `leaked` flags
    train_files.csv        images used for training (depends on the subset and seed)
    best.pt                best weights of the full model (if train.save_checkpoint)

Two training paths:

* fine-tuning (`finetune` = partial / full): images go through the network
  every epoch, with data augmentation.
* linear probe (`finetune` = head): the backbone is frozen, so its features
  never change. They are computed once (no augmentation), cached on disk and
  only the linear head is trained - seconds instead of minutes per run.
"""
from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from . import metrics
from .config import ExperimentConfig, load_config, save_config
from .data import build_loaders, class_names, load_manifest, load_splits, make_loader
from .models import (
    apply_finetune,
    build_model,
    count_parameters,
    feature_extractor,
    freeze_norm_statistics,
    is_vit,
    set_head,
)
from .seed import configure_determinism, set_seed

CLASSES_FILE = "classes.json"   # species names in output order, saved with every run


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _autocast(device: torch.device, enabled: bool):
    return torch.autocast(device_type=device.type, dtype=torch.float16, enabled=enabled and device.type == "cuda")


# --------------------------------------------------------------- fine-tuning
def train_one_epoch(model, loader, criterion, optimizer, scaler, device, amp, memory_format) -> tuple[float, float]:
    model.train()
    freeze_norm_statistics(model)
    total_loss, correct, seen = 0.0, 0, 0
    for inputs, labels in loader:
        inputs = inputs.to(device, non_blocking=True, memory_format=memory_format)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with _autocast(device, amp):
            outputs = model(inputs)
            loss = criterion(outputs, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * len(labels)
        correct += (outputs.argmax(1) == labels).sum().item()
        seen += len(labels)
    return total_loss / seen, correct / seen


@torch.no_grad()
def predict(model, loader, device, amp=False, memory_format=torch.contiguous_format) -> tuple[np.ndarray, np.ndarray, float]:
    """Softmax probabilities, labels and mean cross-entropy over a loader."""
    model.eval()
    probs, labels, total_loss = [], [], 0.0
    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True, memory_format=memory_format)
        targets = targets.to(device, non_blocking=True)
        with _autocast(device, amp):
            logits = model(inputs)
        logits = logits.float()
        total_loss += nn.functional.cross_entropy(logits, targets, reduction="sum").item()
        probs.append(torch.softmax(logits, dim=1).cpu().numpy())
        labels.append(targets.cpu().numpy())
    labels = np.concatenate(labels)
    return np.concatenate(probs), labels, total_loss / len(labels)


# -------------------------------------------------------------- linear probe
def _feature_cache_path(cfg: ExperimentConfig) -> Path:
    d = cfg.data
    return Path(cfg.train.feature_cache_dir) / f"{cfg.model.name}_s{d.short_side}_i{d.image_size}.npz"


@torch.no_grad()
def cached_features(cfg: ExperimentConfig, backbone: nn.Module, device: torch.device) -> tuple[dict[str, np.ndarray], float]:
    """Backbone features of every image in the manifest (path -> vector), computed once."""
    path = _feature_cache_path(cfg)
    manifest = load_manifest(cfg.data.processed_dir)
    if path.exists():
        cached = np.load(path, allow_pickle=True)
        if set(cached["paths"]) >= set(manifest["path"]):
            return dict(zip(cached["paths"], cached["features"])), 0.0
    start = time.perf_counter()
    loader = make_loader(manifest, cfg.data, train=False)
    backbone.eval()
    feats = []
    for inputs, _ in loader:
        with _autocast(device, cfg.train.amp):
            feats.append(backbone(inputs.to(device, non_blocking=True)).float().cpu().numpy())
    feats = np.concatenate(feats)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, paths=manifest["path"].to_numpy(), features=feats)
    return dict(zip(manifest["path"], feats)), time.perf_counter() - start


def _feature_tensors(features: dict, df: pd.DataFrame, device) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.tensor(np.stack([features[p] for p in df["path"]]), device=device)
    y = torch.tensor(df["label"].to_numpy(), device=device)
    return x, y


@torch.no_grad()
def _predict_features(head, x, y) -> tuple[np.ndarray, np.ndarray, float]:
    head.eval()
    logits = head(x)
    loss = nn.functional.cross_entropy(logits, y).item()
    return torch.softmax(logits, 1).cpu().numpy(), y.cpu().numpy(), loss


def _train_linear_probe(cfg, n_epochs, head, data, criterion, optimizer, scheduler, generator, verbose):
    x_train, y_train = data["train"]
    history, best, best_state = [], None, None
    for epoch in range(1, n_epochs + 1):
        lr = optimizer.param_groups[0]["lr"]
        head.train()
        order = torch.randperm(len(y_train), generator=generator).to(x_train.device)
        total_loss, correct = 0.0, 0
        for start in range(0, len(order), cfg.data.batch_size):
            idx = order[start:start + cfg.data.batch_size]
            optimizer.zero_grad(set_to_none=True)
            logits = head(x_train[idx])
            loss = criterion(logits, y_train[idx])
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(idx)
            correct += (logits.argmax(1) == y_train[idx]).sum().item()
        scheduler.step()
        if not _is_eval_epoch(epoch, n_epochs):
            continue
        val_probs, val_labels, val_loss = _predict_features(head, *data["val"])
        history.append(_epoch_row(epoch, lr, total_loss / len(order), correct / len(order), val_loss,
                                  metrics.accuracy(val_labels, val_probs.argmax(1))))
        best, best_state = _keep_best(history[-1], best, best_state, head, cfg.train.select_best)
        if verbose:
            _print_epoch(history[-1])
    return history, best, best_state


# ---------------------------------------------------------------- shared bits
def _epoch_row(epoch, lr, train_loss, train_acc, val_loss, val_acc) -> dict:
    return {"epoch": epoch, "lr": lr, "train_loss": train_loss, "train_acc": train_acc,
            "val_loss": val_loss, "val_acc": val_acc}


def _n_epochs(cfg: ExperimentConfig, n_train: int) -> int:
    """Configured epochs, raised so tiny training sets still get `min_steps` optimizer steps."""
    steps_per_epoch = math.ceil(n_train / cfg.data.batch_size)
    return max(cfg.train.epochs, math.ceil(cfg.train.min_steps / steps_per_epoch))


def _is_eval_epoch(epoch: int, n_epochs: int, n_evals: int = 15) -> bool:
    """Evaluate on val about `n_evals` times per run (every epoch for short runs)."""
    return epoch == n_epochs or epoch % max(1, n_epochs // n_evals) == 0


def _keep_best(row, best, best_state, module, select_best=True):
    """
    Model selection on validation only: higher accuracy, ties broken by lower
    loss. With select_best=False the last evaluated epoch is kept (learning
    curve: a team with 10 labels would not have 148 more to select epochs on).
    """
    better = best is None or (row["val_acc"], -row["val_loss"]) > (best["val_acc"], -best["val_loss"])
    if better or not select_best:
        return row, copy.deepcopy({k: v.detach().cpu() for k, v in module.state_dict().items()})
    return best, best_state


def _print_epoch(row) -> None:
    print(f"  epoch {row['epoch']:3d}  lr {row['lr']:.2e}  train loss {row['train_loss']:.4f} "
          f"acc {row['train_acc']:.4f}  val loss {row['val_loss']:.4f} acc {row['val_acc']:.4f}")


@torch.no_grad()
def measure_latency(model, device, image_size: int, n_runs: int = 30) -> float:
    """Milliseconds per image at batch size 1 (the camera-trap use case), fp32."""
    model = model.to(device).eval()
    x = torch.randn(1, 3, image_size, image_size, device=device)
    for _ in range(5):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(n_runs):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - start) / n_runs * 1000


def _summarize(probs, labels) -> dict:
    preds = probs.argmax(1)
    lo, hi = metrics.bootstrap_ci(labels, preds)
    return {
        "accuracy": metrics.accuracy(labels, preds),
        "accuracy_ci95": [lo, hi],
        "macro_f1": metrics.macro_f1(labels, preds),
        "ece": metrics.expected_calibration_error(probs, labels),
        "n": int(len(labels)),
    }


# ------------------------------------------------------------------- run
def run_experiment(cfg: ExperimentConfig, verbose: bool = True) -> dict:
    configure_determinism()
    device = resolve_device(cfg.device)
    run_dir = cfg.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_dir / "config.yaml")

    names = class_names(load_manifest(cfg.data.processed_dir))
    (run_dir / CLASSES_FILE).write_text(json.dumps(names, indent=2))
    set_seed(cfg.seed)
    model = build_model(cfg.model.name, len(names), cfg.model.pretrained, cfg.data.image_size)
    model = apply_finetune(model, cfg.model.finetune).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.train.label_smoothing)
    linear_probe = cfg.model.finetune == "head"
    memory_format = (torch.channels_last if cfg.train.channels_last and not is_vit(model)
                     else torch.contiguous_format)
    model = model.to(memory_format=memory_format)
    n_trainable, n_total = count_parameters(model, True), count_parameters(model)

    start = time.perf_counter()
    if linear_probe:
        df = load_splits(cfg.data, cfg.seed)
        backbone, head = feature_extractor(model)
        features, feature_seconds = cached_features(cfg, backbone, device)
        data = {s: _feature_tensors(features, df[df["split"] == s], device) for s in ("train", "val", "test")}
        set_seed(cfg.seed)  # head init and shuffling do not depend on feature extraction
        head.reset_parameters()
        generator = torch.Generator().manual_seed(cfg.seed)
        optimizer = torch.optim.AdamW(head.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
        n_epochs = _n_epochs(cfg, len(data["train"][1]))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)
        if verbose:
            _print_header(cfg, device, df, n_trainable, n_total,
                          f"linear probe, features {'cached' if feature_seconds == 0 else f'computed in {feature_seconds:.0f}s'}")
        start = time.perf_counter()
        history, best, best_state = _train_linear_probe(cfg, n_epochs, head, data, criterion, optimizer,
                                                        scheduler, generator, verbose)
        train_seconds = time.perf_counter() - start
        head.load_state_dict(best_state)
        results = {s: _predict_features(head, *data[s]) for s in ("val", "test")}
        paths = {s: df.loc[df["split"] == s, "path"].to_numpy() for s in ("val", "test")}
        set_head(backbone, head)
        model = backbone
    else:
        generator = set_seed(cfg.seed)
        loaders, df = build_loaders(cfg.data, generator, cfg.seed)
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
        n_epochs = _n_epochs(cfg, len(loaders["train"].dataset))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)
        use_amp = cfg.train.amp and device.type == "cuda"
        scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
        feature_seconds = None
        if verbose:
            _print_header(cfg, device, df, n_trainable, n_total, f"fine-tune ({cfg.model.finetune})")
        history, best, best_state = [], None, None
        for epoch in range(1, n_epochs + 1):
            lr = optimizer.param_groups[0]["lr"]
            train_loss, train_acc = train_one_epoch(model, loaders["train"], criterion, optimizer, scaler,
                                                    device, use_amp, memory_format)
            scheduler.step()
            if not _is_eval_epoch(epoch, n_epochs):
                continue
            val_probs, val_labels, val_loss = predict(model, loaders["val"], device, use_amp, memory_format)
            history.append(_epoch_row(epoch, lr, train_loss, train_acc, val_loss,
                                      metrics.accuracy(val_labels, val_probs.argmax(1))))
            best, best_state = _keep_best(history[-1], best, best_state, model, cfg.train.select_best)
            if verbose:
                _print_epoch(history[-1])
        train_seconds = time.perf_counter() - start
        model.load_state_dict(best_state)
        results = {s: predict(model, loaders[s], device, use_amp, memory_format) for s in ("val", "test")}
        paths = {s: loaders[s].dataset.df["path"].to_numpy() for s in ("val", "test")}

    summaries = {}
    leaked = df.loc[df["split"] == "test", "leaked"].to_numpy(dtype=bool)
    for split, (probs, labels, loss) in results.items():
        extra = {"leaked": leaked} if split == "test" else {}
        np.savez_compressed(run_dir / f"predictions_{split}.npz", probs=probs, labels=labels,
                            paths=paths[split], **extra)
        summaries[split] = {"loss": loss, **_summarize(probs, labels)}
    # Test images without a near-duplicate in the official training data
    probs, labels, _ = results["test"]
    summaries["test_clean"] = _summarize(probs[~leaked], labels[~leaked])
    df[df["split"] == "train"][["path", "label"]].to_csv(run_dir / "train_files.csv", index=False)
    pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
    model = model.to(memory_format=torch.contiguous_format)
    if cfg.train.save_checkpoint:
        torch.save({k: v.cpu() for k, v in model.state_dict().items()}, run_dir / "best.pt")

    summary = {
        "name": cfg.name,
        "model": cfg.model.name,
        "finetune": cfg.model.finetune,
        "seed": cfg.seed,
        "train_fraction": cfg.data.train_fraction,
        "train_per_class": cfg.data.train_per_class,
        "epochs_run": n_epochs,
        "n_train": int((df["split"] == "train").sum()),
        "params_total": n_total,
        "params_trainable": n_trainable,
        "model_size_mb": sum(p.numel() * p.element_size() for p in model.parameters()) / 2**20,
        "best_epoch": best["epoch"],
        "train_seconds": train_seconds,
        "feature_seconds": feature_seconds,   # linear probe: one-off feature extraction (0 = cached)
        "latency_ms_gpu": measure_latency(model, device, cfg.data.image_size) if device.type == "cuda" else None,
        "latency_ms_cpu": measure_latency(model, torch.device("cpu"), cfg.data.image_size, n_runs=10),
        "val": summaries["val"],
        "test": summaries["test"],
        "test_clean": summaries["test_clean"],
    }
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    if verbose:
        t, c = summaries["test"], summaries["test_clean"]
        print(f"  best epoch {best['epoch']} | test acc {t['accuracy']:.4f} "
              f"(95% CI {t['accuracy_ci95'][0]:.4f}-{t['accuracy_ci95'][1]:.4f}) | "
              f"clean test acc {c['accuracy']:.4f} (n={c['n']}) | macro F1 {t['macro_f1']:.4f} | "
              f"ECE {t['ece']:.4f} | train {train_seconds:.0f}s")
    return summary


def _print_header(cfg, device, df, n_trainable, n_total, mode) -> None:
    counts = df["split"].value_counts()
    print(f"[{cfg.name} seed={cfg.seed}] {cfg.model.name} on {device} | {mode} | "
          f"train {counts.get('train', 0)} / val {counts.get('val', 0)} / test {counts.get('test', 0)} | "
          f"trainable params {n_trainable:,} / {n_total:,}")


def run_class_names(run_dir: str | Path, cfg: ExperimentConfig | None = None) -> list[str]:
    """
    Species names in the order of the model's outputs, as saved with the run.

    The saved list keeps a trained model's predictions correct even after the
    dataset changes (e.g. a species is added). Runs saved before the list was
    stored fall back to the current manifest.
    """
    path = Path(run_dir) / CLASSES_FILE
    if path.exists():
        return json.loads(path.read_text())
    cfg = cfg or load_config(Path(run_dir) / "config.yaml")
    return class_names(load_manifest(cfg.data.processed_dir))


def load_run_model(run_dir: str | Path, device: str | torch.device = "cpu") -> tuple[nn.Module, ExperimentConfig]:
    """Rebuild a trained model from a run directory (for Grad-CAM and error analysis)."""
    run_dir = Path(run_dir)
    cfg = load_config(run_dir / "config.yaml")
    names = run_class_names(run_dir, cfg)
    model = build_model(cfg.model.name, len(names), pretrained=False, image_size=cfg.data.image_size)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu"))
    return model.to(device).eval(), cfg
