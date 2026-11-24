"""Reproducibility helpers."""
import os
import random

import numpy as np
import torch


def configure_determinism() -> None:
    """Use deterministic kernels. Call before the first CUDA operation."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def set_seed(seed: int) -> torch.Generator:
    """Seed Python, NumPy and PyTorch; return a seeded generator for DataLoader shuffling."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    return torch.Generator().manual_seed(seed)


def seed_worker(worker_id: int) -> None:
    """Seed Python/NumPy inside each DataLoader worker (torch is seeded by PyTorch)."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
