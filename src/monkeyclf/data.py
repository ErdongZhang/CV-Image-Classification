"""
Data preparation, splitting and loading.

Split policy
------------
* test  = the official Kaggle `validation/` folder, unchanged. Never used for
          training or model selection; evaluated once per run.
* Near-duplicates (same photo re-cropped or re-watermarked: perceptual-hash
  Hamming distance <= `dedup_max_distance` and the same species) are linked
  into groups. Close pairs with different species are hash collisions (checked
  by eye) and are not linked.
    - excluded: training images whose group contains a test image. Keeping
      them would leak test answers into training (21.7% of the official test
      set has a copy in the official training set).
    - leaked:   test images that had such a copy. Results are reported on the
      full test set (comparable with published numbers) and on the clean
      subset without leaked images (honest generalisation estimate).
* train / val = stratified split of the remaining official `training/` images
  by duplicate group, so copies of one photo never end up on both sides
  (`val_fraction`, fixed `split_seed`: every run sees the same split).
* Learning curve: `train_per_class = k` keeps k training photos per species
  (`train_fraction < 1` keeps a share instead). For a given sampling seed the
  subsets are nested (the 5-per-species subset contains the 2-per-species
  one); `resample_per_seed` draws a different subset for every training seed.
"""
from __future__ import annotations

import io
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import imagehash
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .config import DataConfig
from .seed import seed_worker

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
MANIFEST = "manifest.csv"
PREPARE_INFO = "prepare_info.json"
SOURCE_DIRS = {"train": "training", "test": "validation"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


# ---------------------------------------------------------------- preparation
def resize_short_side(img: Image.Image, short_side: int) -> Image.Image:
    """RGB copy resized (bicubic) so the shorter side is `short_side`; used for training and inference."""
    img = img.convert("RGB")
    scale = short_side / min(img.size)
    size = (max(1, round(img.width * scale)), max(1, round(img.height * scale)))
    return img.resize(size, Image.Resampling.BICUBIC)


def read_label_file(raw_dir: str | Path) -> pd.DataFrame:
    """Parse Kaggle's monkey_labels.txt (folder label -> species names, stated counts)."""
    df = pd.read_csv(Path(raw_dir) / "monkey_labels.txt", skipinitialspace=True)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    for col in df.columns:
        if pd.api.types.is_string_dtype(df[col]):
            df[col] = df[col].str.strip()
    return df.rename(columns={"label": "folder"})


def folder_order(folder: str) -> list:
    """Natural sort key: n0, n1, ..., n9, n10 (plain sorting would put n10 before n2)."""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", folder)]


def prepare_dataset(raw_dir: str | Path, processed_dir: str | Path, short_side: int = 256) -> pd.DataFrame:
    """
    Resize every image once (short side = `short_side`) and write a manifest.

    Decoding the original images (up to ~1900 px) dominated data loading time;
    the resized copy makes repeated experiments much faster. Existing files are
    reused, so the function is cheap to call again.
    """
    raw_dir, processed_dir = Path(raw_dir), Path(processed_dir)
    info_path = processed_dir / PREPARE_INFO
    if info_path.exists():
        previous = json.loads(info_path.read_text())["short_side"]
        if previous != short_side:
            raise ValueError(
                f"{processed_dir} holds images resized to short_side={previous}, not {short_side}. "
                f"Delete the directory (or choose another one) to regenerate."
            )
    labels = read_label_file(raw_dir).set_index("folder")
    # Label = position in natural folder order, so adding a species folder (n10)
    # appends a new label instead of renumbering the existing ones.
    folders = sorted(labels.index, key=folder_order)
    rows = []
    for source, sub in SOURCE_DIRS.items():
        for label, folder in enumerate(folders):
            src_dir = raw_dir / sub / folder
            for src in sorted(p for p in src_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES):
                rel = Path(sub) / folder / (src.stem + ".jpg")
                dst = processed_dir / rel
                with Image.open(src) as img:
                    width, height = img.size
                    if not dst.exists():
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        resize_short_side(img, short_side).save(dst, quality=95)
                with Image.open(dst) as small:
                    phash = str(imagehash.phash(small))
                rows.append({
                    "path": rel.as_posix(),
                    "source": source,
                    "folder": folder,
                    "label": label,
                    "species": labels.loc[folder, "common_name"],
                    "orig_path": src.relative_to(raw_dir).as_posix(),
                    "orig_width": width,
                    "orig_height": height,
                    "phash": phash,
                })
    manifest = pd.DataFrame(rows)
    manifest.to_csv(processed_dir / MANIFEST, index=False)
    info_path.write_text(json.dumps({"short_side": short_side}))
    return manifest


def load_manifest(processed_dir: str | Path) -> pd.DataFrame:
    path = Path(processed_dir) / MANIFEST
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run `python scripts/prepare_data.py` first")
    return pd.read_csv(path, dtype={"phash": str})


def class_names(manifest: pd.DataFrame) -> list[str]:
    return manifest.drop_duplicates("label").sort_values("label")["species"].tolist()


# --------------------------------------------------------------------- splits
def hash_distances(manifest: pd.DataFrame) -> np.ndarray:
    """Pairwise Hamming distances (0-64) between the images' perceptual hashes."""
    bits = np.stack([imagehash.hex_to_hash(h).hash.flatten() for h in manifest["phash"]]).astype(np.uint8)
    return (bits[:, None, :] != bits[None, :, :]).sum(axis=2)


def duplicate_groups(manifest: pd.DataFrame, max_distance: int) -> np.ndarray:
    """
    Group id per image; images linked by a chain of near-duplicate pairs share a group.

    A pair counts as a duplicate only if the species also match: a copy of the
    same photo has the same label, so a close pair with different labels is a
    hash collision (or a labelling error, which scripts/check_duplicates.py lists).
    """
    n = len(manifest)
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    if max_distance >= 0:
        labels = manifest["label"].to_numpy()
        close = np.triu(hash_distances(manifest) <= max_distance, k=1) & (labels[:, None] == labels[None, :])
        for i, j in zip(*np.nonzero(close)):
            parent[find(i)] = find(j)
    roots = np.array([find(i) for i in range(n)])
    return np.unique(roots, return_inverse=True)[1]  # relabel 0..k-1


def make_splits(manifest: pd.DataFrame, val_fraction: float, split_seed: int,
                dedup_max_distance: int = 12) -> pd.DataFrame:
    """
    Return the manifest with columns `split` (train / val / test / excluded),
    `group` (near-duplicate group) and `leaked` (test image with a copy in training).
    `dedup_max_distance < 0` turns de-duplication off.
    """
    df = manifest.reset_index(drop=True).copy()
    df["group"] = duplicate_groups(df, dedup_max_distance)
    is_test = df["source"] == "test"
    test_groups = set(df.loc[is_test, "group"])
    train_groups = set(df.loc[~is_test, "group"])
    df["split"] = np.where(is_test, "test", "train")
    df.loc[~is_test & df["group"].isin(test_groups), "split"] = "excluded"
    df["leaked"] = is_test & df["group"].isin(train_groups)

    pool = df.index[df["split"] == "train"]
    folds = StratifiedGroupKFold(n_splits=max(2, round(1 / val_fraction)), shuffle=True, random_state=split_seed)
    _, val_pos = next(folds.split(pool, df.loc[pool, "label"], groups=df.loc[pool, "group"]))
    df.loc[pool[val_pos], "split"] = "val"
    return df


def subsample_train(df: pd.DataFrame, fraction: float, sample_seed: int, per_class: int = 0) -> pd.DataFrame:
    """
    Keep a stratified subset of the train split (val/test untouched).

    `per_class > 0` keeps that many images per class, otherwise `fraction` of
    each class. For a given `sample_seed`, smaller subsets are contained in
    larger ones. Distinct photos come first, so a 2-per-class subset is never
    two copies of the same photo.
    """
    if not 0 < fraction <= 1:
        raise ValueError(f"train_fraction must be in (0, 1], got {fraction}")
    if per_class <= 0 and fraction == 1:
        return df
    rng = np.random.default_rng(sample_seed)
    drop = []
    for _, cls in df[df["split"] == "train"].groupby("label"):
        shuffled = cls.loc[rng.permutation(cls.index.to_numpy())]
        repeat = shuffled["group"].duplicated() if "group" in shuffled else pd.Series(False, index=shuffled.index)
        order = np.concatenate([shuffled.index[~repeat], shuffled.index[repeat]])
        keep = per_class if per_class > 0 else max(1, math.ceil(fraction * len(order)))
        drop.extend(order[keep:])
    return df.drop(index=drop)


# -------------------------------------------------------------------- loading
def build_transforms(cfg: DataConfig, train: bool) -> transforms.Compose:
    normalize = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(cfg.image_size, scale=(0.6, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            # Small hue shift only: coat colour is a key cue for several species
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
            transforms.ToTensor(),
            normalize,
        ])
    return transforms.Compose([
        transforms.Resize(cfg.short_side),
        transforms.CenterCrop(cfg.image_size),
        transforms.ToTensor(),
        normalize,
    ])


class ImageDataset(Dataset):
    """Images listed in a manifest slice. Encoded bytes are cached in memory."""

    def __init__(self, df: pd.DataFrame, root: str | Path, transform):
        self.df = df.reset_index(drop=True)
        self.root = Path(root)
        self.transform = transform
        self._cache: dict[int, bytes] = {}

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        if idx not in self._cache:
            self._cache[idx] = (self.root / self.df.at[idx, "path"]).read_bytes()
        img = Image.open(io.BytesIO(self._cache[idx])).convert("RGB")
        return self.transform(img), int(self.df.at[idx, "label"])


def load_splits(cfg: DataConfig, seed: int = 0) -> pd.DataFrame:
    """Manifest with the `split` column for this config (after train subsampling)."""
    df = make_splits(load_manifest(cfg.processed_dir), cfg.val_fraction, cfg.split_seed, cfg.dedup_max_distance)
    df = df[df["split"] != "excluded"]
    sample_seed = seed if cfg.resample_per_seed else cfg.split_seed
    return subsample_train(df, cfg.train_fraction, sample_seed, cfg.train_per_class)


def make_loader(df: pd.DataFrame, cfg: DataConfig, train: bool, generator: torch.Generator | None = None) -> DataLoader:
    return DataLoader(
        ImageDataset(df, cfg.processed_dir, build_transforms(cfg, train)),
        batch_size=cfg.batch_size,
        shuffle=train,
        num_workers=cfg.num_workers,
        persistent_workers=cfg.num_workers > 0,  # keep workers (and their image cache) across epochs
        pin_memory=torch.cuda.is_available(),
        generator=generator if train else None,
        worker_init_fn=seed_worker,
    )


def build_loaders(cfg: DataConfig, generator: torch.Generator, seed: int = 0) -> tuple[dict[str, DataLoader], pd.DataFrame]:
    """DataLoaders for train / val / test plus the split table actually used."""
    df = load_splits(cfg, seed)
    loaders = {split: make_loader(df[df["split"] == split], cfg, split == "train", generator)
               for split in ("train", "val", "test")}
    return loaders, df
