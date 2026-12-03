"""
Photos, near-duplicate groups and data splits.

Known species (Kaggle 10 Monkey Species, data/raw/kaggle)
---------------------------------------------------------
* test      = Kaggle's validation/ folder, all 272 photos.
* excluded  = training-folder photos that are near-identical to a test photo
              (65 photos). Keeping them would leak test answers into training.
* train/val = the remaining training-folder photos, 85% / 15% (884 / 148), split by
              near-duplicate group so near-identical photos stay on one side.

New species (data/raw/new_species, one folder per species, cleaned)
-------------------------------------------------------------------
Used only as "unknown" photos for the screening models. Per species, whole
near-duplicate groups go 20% to test and 80% to the training pool.

Near-identical: pHash Hamming distance <= 12 and the same species (notebook 01).
"""
from __future__ import annotations

import io
import json
import re
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

KAGGLE_DIR = Path("data/raw/kaggle")           # training/, validation/, monkey_labels.txt
PROCESSED_DIR = Path("data/processed/kaggle")  # resized Kaggle photos + manifest.csv
NEW_SPECIES_DIR = Path("data/raw/new_species") # cleaned new species: m4/, m5/, ... + monkeylabel.txt
NEW_SPECIES_PROCESSED_DIR = Path("data/processed/new_species")

SHORT_SIDE = 256            # photos are resized once so the shorter side is 256 px
IMAGE_SIZE = 224            # square crop fed to the models
VAL_FRACTION = 0.15
SPLIT_SEED = 42             # fixes every split: all runs see the same photos
DEDUP_MAX_DISTANCE = 12     # pHash distance at which two same-species photos are near-identical
NEW_SPECIES_TEST_FRACTION = 0.20
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

MANIFEST = "manifest.csv"
SOURCE_DIRS = {"train": "training", "test": "validation"}
KAGGLE_SUFFIXES = {".jpg", ".jpeg", ".png"}
NEW_SPECIES_SUFFIXES = {".jpg", ".jpeg", ".png", ".gif", ".webp"}


# ---------------------------------------------------------------- preparation
def resize_short_side(img: Image.Image, short_side: int = SHORT_SIDE) -> Image.Image:
    """RGB copy resized (bicubic) so the shorter side is `short_side`."""
    img = img.convert("RGB")
    scale = short_side / min(img.size)
    size = (max(1, round(img.width * scale)), max(1, round(img.height * scale)))
    return img.resize(size, Image.Resampling.BICUBIC)


def folder_order(folder: str) -> list:
    """Natural sort key: n0, n1, ..., n9, n10 (plain sorting would put n10 before n2)."""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", folder)]


def read_label_file(raw_dir: str | Path = KAGGLE_DIR) -> pd.DataFrame:
    """Kaggle's monkey_labels.txt: folder, species names and the photo counts it states."""
    df = pd.read_csv(Path(raw_dir) / "monkey_labels.txt", skipinitialspace=True)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    for col in df.columns:
        if pd.api.types.is_string_dtype(df[col]):
            df[col] = df[col].str.strip()
    return df.rename(columns={"label": "folder"})


def prepare_dataset(raw_dir: str | Path = KAGGLE_DIR, processed_dir: str | Path = PROCESSED_DIR,
                    short_side: int = SHORT_SIDE) -> pd.DataFrame:
    """Resize every Kaggle photo once and write a manifest (existing files are reused)."""
    raw_dir, processed_dir = Path(raw_dir), Path(processed_dir)
    labels = read_label_file(raw_dir).set_index("folder")
    folders = sorted(labels.index, key=folder_order)
    rows = []
    for source, sub in SOURCE_DIRS.items():
        for label, folder in enumerate(folders):
            for src in sorted(p for p in (raw_dir / sub / folder).iterdir() if p.suffix.lower() in KAGGLE_SUFFIXES):
                rel = Path(sub) / folder / (src.stem + ".jpg")
                dst = processed_dir / rel
                with Image.open(src) as img:
                    width, height = img.size
                    if not dst.exists():
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        resize_short_side(img, short_side).save(dst, quality=95)
                with Image.open(dst) as small:
                    phash = str(imagehash.phash(small))
                rows.append({"path": rel.as_posix(), "source": source, "folder": folder, "label": label,
                             "species": labels.loc[folder, "common_name"],
                             "orig_path": src.relative_to(raw_dir).as_posix(),
                             "orig_width": width, "orig_height": height, "phash": phash})
    manifest = pd.DataFrame(rows)
    manifest.to_csv(processed_dir / MANIFEST, index=False)
    (processed_dir / "prepare_info.json").write_text(json.dumps({"short_side": short_side}))
    return manifest


def load_manifest(processed_dir: str | Path = PROCESSED_DIR) -> pd.DataFrame:
    path = Path(processed_dir) / MANIFEST
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run `python scripts/prepare_data.py` first")
    return pd.read_csv(path, dtype={"phash": str})


# ------------------------------------------------------- near-duplicate groups
def hash_distances(manifest: pd.DataFrame, other: pd.DataFrame | None = None) -> np.ndarray:
    """Hamming distances (0-64) between perceptual hashes: within `manifest`, or manifest x other."""
    def bits(df):
        return np.stack([imagehash.hex_to_hash(h).hash.flatten() for h in df["phash"]]).astype(np.uint8)
    a = bits(manifest)
    b = a if other is None else bits(other)
    return (a[:, None, :] != b[None, :, :]).sum(axis=2)


def duplicate_groups(manifest: pd.DataFrame, max_distance: int = DEDUP_MAX_DISTANCE) -> np.ndarray:
    """
    Group id per photo. Two photos are linked when their pHash distance is <= max_distance
    and their species match; chains of links form one group (union-find).
    """
    n = len(manifest)
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    labels = manifest["label"].to_numpy()
    close = np.triu(hash_distances(manifest) <= max_distance, k=1) & (labels[:, None] == labels[None, :])
    for i, j in zip(*np.nonzero(close)):
        parent[find(i)] = find(j)
    roots = np.array([find(i) for i in range(n)])
    return np.unique(roots, return_inverse=True)[1]


# --------------------------------------------------------------------- splits
def make_splits(manifest: pd.DataFrame, val_fraction: float = VAL_FRACTION, split_seed: int = SPLIT_SEED,
                dedup_max_distance: int = DEDUP_MAX_DISTANCE) -> pd.DataFrame:
    """
    Manifest plus `group`, `split` (train / val / test / excluded) and `leaked`
    (test photo that had a near-identical photo in the training folder).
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


def load_known() -> pd.DataFrame:
    """The 10 known species with their split (884 train / 148 val / 272 test); excluded photos dropped."""
    df = make_splits(load_manifest(PROCESSED_DIR))
    return df[df["split"] != "excluded"].reset_index(drop=True)


def species_names(df: pd.DataFrame) -> list[str]:
    """Species names in label order."""
    return df.drop_duplicates("label").sort_values("label")["species"].tolist()


# ----------------------------------------------------------------- new species
def to_rgb(img: Image.Image) -> Image.Image:
    """First frame (GIF / MPO files); transparency flattened onto white (PNG / GIF files)."""
    img.seek(0)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background
    return img.convert("RGB")


def read_new_species_names(raw_dir: str | Path = NEW_SPECIES_DIR) -> dict[str, str]:
    """monkeylabel.txt: one 'folder name' pair per line, e.g. 'm5 baboon'."""
    path = Path(raw_dir) / "monkeylabel.txt"
    if not path.exists():
        return {}
    pairs = (line.split(maxsplit=1) for line in path.read_text(encoding="utf-8").splitlines())
    return {p[0]: p[1].strip() for p in pairs if len(p) == 2}


def prepare_new_species(raw_dir: str | Path = NEW_SPECIES_DIR,
                        processed_dir: str | Path = NEW_SPECIES_PROCESSED_DIR,
                        short_side: int = SHORT_SIDE) -> pd.DataFrame:
    """
    Resize every new-species photo once and write a manifest (path, folder, label, species,
    orig_path, phash). Reused as long as the set of source files is unchanged.
    """
    raw_dir, processed_dir = Path(raw_dir), Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = processed_dir / MANIFEST
    sources = sorted(p for p in raw_dir.glob("*/*") if p.is_file() and p.suffix.lower() in NEW_SPECIES_SUFFIXES)
    if not sources:
        raise FileNotFoundError(f"No photos in {raw_dir}/<species folder>/")
    names = read_new_species_names(raw_dir)
    if manifest_path.exists():
        manifest = pd.read_csv(manifest_path, dtype={"phash": str})
        if sorted(manifest["orig_path"]) == sorted(p.relative_to(raw_dir).as_posix() for p in sources):
            return manifest.assign(species=manifest["folder"].map(names).fillna(manifest["folder"]))
    folders = sorted({p.parent.name for p in sources}, key=folder_order)
    rows = []
    for src in sources:
        folder = src.parent.name
        rel = Path(folder) / f"{src.stem}_{src.suffix[1:].lower()}.jpg"   # pic_027.jpg and pic_027.jpeg stay apart
        dst = processed_dir / rel
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(src) as img:
                resize_short_side(to_rgb(img), short_side).save(dst, quality=95)
        with Image.open(dst) as small:
            phash = str(imagehash.phash(small))
        rows.append({"path": rel.as_posix(), "folder": folder, "label": folders.index(folder),
                     "species": names.get(folder, folder), "orig_path": src.relative_to(raw_dir).as_posix(),
                     "phash": phash})
    manifest = pd.DataFrame(rows)
    manifest.to_csv(manifest_path, index=False)
    return manifest


def split_new_species(manifest: pd.DataFrame, test_fraction: float = NEW_SPECIES_TEST_FRACTION,
                      seed: int = SPLIT_SEED, dedup_max_distance: int = DEDUP_MAX_DISTANCE) -> pd.DataFrame:
    """Per species, whole near-duplicate groups in random order fill the test split; the rest is the pool."""
    df = manifest.reset_index(drop=True).copy()
    df["group"] = duplicate_groups(df, dedup_max_distance)
    df["split"] = "pool"
    rng = np.random.default_rng(seed)
    for _, species in df.groupby("folder", sort=False):
        sizes = species.groupby("group").size()
        target, filled = round(test_fraction * len(species)), 0
        for group in rng.permutation(sizes.index.to_numpy()):
            if filled >= target:
                break
            df.loc[df["group"] == group, "split"] = "test"
            filled += int(sizes[group])
    return df


def load_new_species() -> pd.DataFrame:
    """The 7 new species (799 photos) with their split: 'pool' (training pool) or 'test'."""
    return split_new_species(prepare_new_species())


# -------------------------------------------------------------------- loading
def image_transform(augment: bool) -> transforms.Compose:
    """Random crops / flips / rotation / small colour changes for training; centre crop otherwise."""
    normalize = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    if augment:
        return transforms.Compose([
            transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.6, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),  # coat colour matters
            transforms.ToTensor(),
            normalize,
        ])
    return transforms.Compose([transforms.Resize(SHORT_SIDE), transforms.CenterCrop(IMAGE_SIZE),
                               transforms.ToTensor(), normalize])


class Photos(Dataset):
    """Photos listed in a manifest slice; encoded bytes are kept in memory across epochs."""

    def __init__(self, df: pd.DataFrame, root: str | Path, augment: bool = False):
        self.paths = df["path"].tolist()
        self.labels = df["label"].tolist() if "label" in df else [0] * len(df)
        self.root = Path(root)
        self.transform = image_transform(augment)
        self._cache: dict[int, bytes] = {}

    def __len__(self) -> int:
        return len(self.paths)

    def _bytes(self, i: int) -> bytes:
        if i not in self._cache:
            self._cache[i] = (self.root / self.paths[i]).read_bytes()
        return self._cache[i]

    def preload(self) -> "Photos":
        """Read every photo from disk now, so nothing is read during training."""
        for i in range(len(self)):
            self._bytes(i)
        return self

    def __getitem__(self, i: int):
        image = Image.open(io.BytesIO(self._bytes(i))).convert("RGB")
        return self.transform(image), self.labels[i]


def make_loader(df: pd.DataFrame, root: str | Path, batch_size: int = 32, shuffle: bool = False,
                augment: bool = False, generator: torch.Generator | None = None, num_workers: int = 0) -> DataLoader:
    """
    With workers, photos are decoded and augmented in parallel and the workers live across epochs. The photos are
    read before the workers start: on WSL, reading from a Windows drive can fail once memory is nearly full.
    """
    photos = Photos(df, root, augment)
    if num_workers > 0:
        photos.preload()
    return DataLoader(photos, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      persistent_workers=num_workers > 0,
                      pin_memory=torch.cuda.is_available(), generator=generator if shuffle else None)
