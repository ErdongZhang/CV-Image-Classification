"""
Reproducibility helpers.

`seed_worker` lives in a top-level module (not in the notebook, and not inside
the `utils` package to keep worker start-up light) because DataLoader
workers are started with `forkserver` on Python 3.14+, and worker processes
can only receive functions they are able to import.
"""
import random

import numpy as np
import torch


def seed_worker(worker_id):
    """Seed Python/NumPy inside each DataLoader worker process."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
