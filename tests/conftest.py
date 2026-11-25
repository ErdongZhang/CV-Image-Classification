"""Synthetic dataset in the Kaggle layout, so tests do not need the real data."""
import shutil

import numpy as np
import pytest
import torch
from PIL import Image

# The test models are tiny; on a many-core machine the default thread count
# spends more time synchronising than computing (about 19x slower under load).
torch.set_num_threads(min(4, torch.get_num_threads()))

FOLDERS = ["n0", "n1", "n2"]
SPECIES = ["mantled_howler", "patas_monkey", "bald_uakari"]
N_TRAIN, N_TEST = 20, 4
LEAKED_COPY = "training/n0/n0_leak.jpg"        # copy of validation/n0/n0_000.jpg
TRAIN_DUPLICATE = "training/n1/n1_dup.jpg"     # copy of training/n1/n1_000.jpg
N_EXTRA = 2


@pytest.fixture
def raw_dir(tmp_path):
    root = tmp_path / "raw"
    rng = np.random.default_rng(0)
    # Same quirks as the real file: padded columns, tabs, CRLF line endings
    lines = ["Label,  Latin Name           , Common Name                   , Train Images , Validation Images"]
    for folder, species in zip(FOLDERS, SPECIES):
        lines.append(f"{folder}   , latin_{species}\t , {species:<30}, {N_TRAIN}          , {N_TEST}")
        for sub, n in (("training", N_TRAIN), ("validation", N_TEST)):
            d = root / sub / folder
            d.mkdir(parents=True)
            for k in range(n):
                w, h = rng.integers(60, 120, size=2)
                pixels = rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)
                Image.fromarray(pixels).save(d / f"{folder}_{k:03d}.jpg")
    (root / "monkey_labels.txt").write_bytes(("\r\n".join(lines) + "\r\n").encode())
    # Same quirks as the real data: a test photo copied into training (leak) and
    # a photo that appears twice within training
    shutil.copy(root / "validation/n0/n0_000.jpg", root / LEAKED_COPY)
    shutil.copy(root / "training/n1/n1_000.jpg", root / TRAIN_DUPLICATE)
    return root


@pytest.fixture
def processed_dir(raw_dir, tmp_path):
    from monkeyclf.data import prepare_dataset

    out = tmp_path / "processed"
    prepare_dataset(raw_dir, out, short_side=40)
    return out
