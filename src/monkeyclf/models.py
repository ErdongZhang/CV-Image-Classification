"""
Models of the three generations.

* fit_linear_head: a linear layer on frozen DINOv2 features. With 10 outputs it is the
  generation-1 classifier, with 2 outputs the generation-2 gate (known / unknown), with
  11 outputs the generation-3 classifier (10 species + unknown).
* train_convnext: ConvNeXt-Tiny, partly fine-tuned; the generation-1 comparison model.

Epoch choice: the generation-1 classifiers keep the epoch with the highest validation
accuracy (ties: lower validation loss). The gate and the 11-class head keep the last epoch:
the validation photos show only known species, so they cannot tell which epoch catches
unknown photos best.
"""
from __future__ import annotations

import copy
import os
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision

from .data import make_loader


def _validation_scores(probs: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Validation accuracy and loss (cross-entropy) from softmax probabilities."""
    accuracy = float((probs.argmax(1) == labels).mean())
    loss = float(-np.log(np.clip(probs[np.arange(len(labels)), labels], 1e-12, None)).mean())
    return accuracy, loss


def _is_better(accuracy: float, loss: float, best: dict | None) -> bool:
    """Best epoch = highest validation accuracy; ties go to the lower validation loss."""
    return best is None or (accuracy, -loss) > (best["validation accuracy"], -best["validation loss"])


def configure_determinism() -> None:
    """Deterministic GPU kernels, so a seed always gives the same model. Call before CUDA starts."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def set_seed(seed: int) -> torch.Generator:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    return torch.Generator().manual_seed(seed)


# ----------------------------------------------------- heads on DINOv2 features
def fit_linear_head(x: np.ndarray, y: np.ndarray, n_classes: int, seed: int, device: torch.device,
                    class_weighted: bool = False, epochs: int = 100, lr: float = 1e-3,
                    weight_decay: float = 1e-4, batch_size: int = 32,
                    x_val: np.ndarray | None = None, y_val: np.ndarray | None = None) -> nn.Linear:
    """
    Linear layer 384 features -> n_classes, trained with cross-entropy, AdamW and a cosine
    learning-rate schedule. `class_weighted` weights each class by n_photos / (n_classes * n_in_class),
    so a small class (the unknown photos) counts as much in the loss as a large one.

    With validation photos (x_val, y_val) the weights of the best epoch are kept and the head
    gets `best_epoch` and `history` (validation accuracy and loss per epoch); otherwise the last epoch.
    """
    torch.manual_seed(seed)                                   # initial weights
    generator = torch.Generator().manual_seed(seed)           # batch order
    x = torch.as_tensor(np.array(x), dtype=torch.float32, device=device)   # copy: inputs may be read-only
    y = torch.as_tensor(np.array(y), dtype=torch.long, device=device)
    weight = None
    if class_weighted:
        counts = torch.bincount(y, minlength=n_classes).float()
        weight = counts.sum() / (n_classes * counts)
    criterion = nn.CrossEntropyLoss(weight=weight)
    head = nn.Linear(x.shape[1], n_classes).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    history, best = [], None
    for epoch in range(1, epochs + 1):
        head.train()
        order = torch.randperm(len(y), generator=generator).to(device)
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            criterion(head(x[idx]), y[idx]).backward()
            optimizer.step()
        scheduler.step()
        if x_val is not None:
            accuracy, loss = _validation_scores(predict_proba(head, x_val, device), np.asarray(y_val))
            history.append({"epoch": epoch, "validation accuracy": accuracy, "validation loss": loss})
            if _is_better(accuracy, loss, best):
                best = {**history[-1], "state": copy.deepcopy(head.state_dict())}
    if best is not None:
        head.load_state_dict(best["state"])
        head.best_epoch, head.history = best["epoch"], pd.DataFrame(history)
    return head.eval()


@torch.no_grad()
def predict_proba(head: nn.Linear, x: np.ndarray, device: torch.device) -> np.ndarray:
    """Softmax probabilities, one row per photo."""
    logits = head(torch.as_tensor(x, dtype=torch.float32, device=device))
    return torch.softmax(logits, dim=1).cpu().numpy()


# ------------------------------------------------------------- ConvNeXt-Tiny
def build_convnext(n_classes: int) -> nn.Module:
    """ImageNet ConvNeXt-Tiny with a new last layer; stem and stages 1-2 frozen, stages 3-4 trained."""
    model = torchvision.models.convnext_tiny(weights="DEFAULT")
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, n_classes)
    for block in model.features[: len(model.features) // 2]:   # stem, stage 1, downsample, stage 2
        for p in block.parameters():
            p.requires_grad = False
    return model


@torch.no_grad()
def _predict_images(model: nn.Module, loader, device: torch.device) -> np.ndarray:
    model.eval()
    probs = []
    for images, _ in loader:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(images.to(device, memory_format=torch.channels_last))
        probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
    return np.concatenate(probs)


def train_convnext(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, root, n_classes: int,
                   seed: int, device: torch.device, epochs: int = 15, lr: float = 1e-4,
                   weight_decay: float = 1e-4, batch_size: int = 32, num_workers: int = 2) -> dict:
    """
    Fine-tune ConvNeXt-Tiny (augmented training photos, mixed precision on the GPU) and keep the
    weights of the best validation epoch. Returns test probabilities, the best epoch, and
    validation accuracy and loss per epoch.
    """
    generator = set_seed(seed)
    model = build_convnext(n_classes).to(device, memory_format=torch.channels_last)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    criterion = nn.CrossEntropyLoss()
    loader = make_loader(train_df, root, batch_size, shuffle=True, augment=True, generator=generator,
                         num_workers=num_workers)
    val_batches, test_batches = list(make_loader(val_df, root)), list(make_loader(test_df, root))   # not augmented
    history, best = [], None
    for epoch in range(1, epochs + 1):
        model.train()
        total, seen = 0.0, 0
        for images, labels in loader:
            images = images.to(device, non_blocking=True, memory_format=torch.channels_last)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                loss = criterion(model(images), labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += loss.item() * len(labels)
            seen += len(labels)
        scheduler.step()
        accuracy, loss = _validation_scores(_predict_images(model, val_batches, device), val_df["label"].to_numpy())
        history.append({"epoch": epoch, "train loss": total / seen, "validation accuracy": accuracy,
                        "validation loss": loss})
        if _is_better(accuracy, loss, best):
            best = {**history[-1], "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
    model.load_state_dict(best["state"])
    return {"test_probs": _predict_images(model, test_batches, device), "best_epoch": best["epoch"],
            "history": pd.DataFrame(history),
            "trainable_params": sum(p.numel() for p in trainable),
            "total_params": sum(p.numel() for p in model.parameters())}
