import math

import pandas as pd
import pytest
from PIL import Image

from conftest import FOLDERS, LEAKED_COPY, N_EXTRA, N_TEST, N_TRAIN, SPECIES, TRAIN_DUPLICATE
from monkeyclf.data import class_names, load_manifest, make_splits, prepare_dataset, read_label_file, subsample_train


def splits(processed_dir, **kwargs):
    return make_splits(load_manifest(processed_dir), val_fraction=0.2, split_seed=1, **kwargs)


def row(df, path):
    return df.loc[df["path"] == path].iloc[0]


def test_label_file_is_parsed_despite_padding_tabs_and_crlf(raw_dir):
    labels = read_label_file(raw_dir)
    assert labels["folder"].tolist() == FOLDERS
    assert labels["common_name"].tolist() == SPECIES


def test_prepare_resizes_and_writes_manifest(processed_dir):
    manifest = load_manifest(processed_dir)
    assert len(manifest) == len(FOLDERS) * (N_TRAIN + N_TEST) + N_EXTRA
    assert class_names(manifest) == SPECIES
    assert manifest["phash"].str.len().eq(16).all()
    for path in manifest["path"].sample(5, random_state=0):
        assert min(Image.open(processed_dir / path).size) == 40


def test_prepare_is_idempotent(raw_dir, processed_dir):
    before = load_manifest(processed_dir)
    after = prepare_dataset(raw_dir, processed_dir, short_side=40)
    pd.testing.assert_frame_equal(before, after.astype({"phash": str}))


def test_prepare_refuses_to_mix_image_sizes(raw_dir, processed_dir):
    with pytest.raises(ValueError, match="short_side=40"):
        prepare_dataset(raw_dir, processed_dir, short_side=64)


def test_test_split_is_exactly_the_official_validation_folder(processed_dir):
    df = splits(processed_dir)
    test = df[df["split"] == "test"]
    assert (test["source"] == "test").all()
    assert len(test) == len(FOLDERS) * N_TEST


def test_training_copy_of_a_test_image_is_excluded_and_flagged(processed_dir):
    df = splits(processed_dir)
    leaked_copy = row(df, LEAKED_COPY)
    original = row(df, "validation/n0/n0_000.jpg")
    assert leaked_copy["split"] == "excluded"
    assert original["leaked"] and original["group"] == leaked_copy["group"]
    assert df["leaked"].sum() == 1


def test_duplicates_within_training_stay_on_the_same_side(processed_dir):
    df = splits(processed_dir)
    a, b = row(df, TRAIN_DUPLICATE), row(df, "training/n1/n1_000.jpg")
    assert a["group"] == b["group"] and a["split"] == b["split"]
    pool = df[df["split"].isin(["train", "val"])]
    assert pool.groupby("group")["split"].nunique().max() == 1


def test_deduplication_can_be_switched_off(processed_dir):
    df = splits(processed_dir, dedup_max_distance=-1)
    assert not (df["split"] == "excluded").any() and not df["leaked"].any()


def test_train_val_split_is_disjoint_stratified_and_deterministic(processed_dir):
    a, b = splits(processed_dir), splits(processed_dir)
    pd.testing.assert_series_equal(a["split"], b["split"])
    train, val = set(a.loc[a["split"] == "train", "path"]), set(a.loc[a["split"] == "val", "path"])
    assert not train & val
    val_counts = a[a["split"] == "val"].groupby("label").size()
    assert len(val_counts) == len(FOLDERS) and val_counts.max() - val_counts.min() <= 1
    assert 0.15 <= len(val) / (len(train) + len(val)) <= 0.25


def test_subsample_is_stratified_nested_and_leaves_val_test_alone(processed_dir):
    df = splits(processed_dir)
    small = subsample_train(df, 0.25, 1)
    large = subsample_train(df, 0.5, 1)

    small_train = set(small.loc[small["split"] == "train", "path"])
    large_train = set(large.loc[large["split"] == "train", "path"])
    assert small_train < large_train
    full_counts = df[df["split"] == "train"].groupby("label").size()
    small_counts = small[small["split"] == "train"].groupby("label").size()
    assert (small_counts == full_counts.map(lambda n: math.ceil(0.25 * n))).all()
    for split in ("val", "test"):
        assert (small["split"] == split).sum() == (df["split"] == split).sum()


def test_close_pair_with_different_species_is_not_a_duplicate(processed_dir):
    manifest = load_manifest(processed_dir)
    manifest.loc[manifest["path"] == TRAIN_DUPLICATE, "label"] = 2  # pretend a hash collision
    df = make_splits(manifest, val_fraction=0.2, split_seed=1)
    assert row(df, TRAIN_DUPLICATE)["group"] != row(df, "training/n1/n1_000.jpg")["group"]


def train_paths(df):
    return set(df.loc[df["split"] == "train", "path"])


def test_per_class_subsets_are_exact_nested_and_seed_dependent(processed_dir):
    df = splits(processed_dir)
    one, five = subsample_train(df, 1.0, 7, per_class=1), subsample_train(df, 1.0, 7, per_class=5)
    assert one[one["split"] == "train"].groupby("label").size().eq(1).all()
    assert five[five["split"] == "train"].groupby("label").size().eq(5).all()
    assert train_paths(one) < train_paths(five)
    draws = {frozenset(train_paths(subsample_train(df, 1.0, s, per_class=5))) for s in range(5)}
    assert len(draws) > 1  # different seeds label different photos


def test_per_class_subsets_prefer_distinct_photos(processed_dir):
    df = splits(processed_dir)
    pair = df["path"].isin([TRAIN_DUPLICATE, "training/n1/n1_000.jpg"])
    df.loc[pair, "split"] = "train"  # make sure the duplicate pair is in the train split
    n1_train = df[(df["split"] == "train") & (df["label"] == 1)]
    distinct = n1_train["group"].nunique()
    assert distinct < len(n1_train)  # the duplicate pair is in train
    for seed in range(10):
        sub = subsample_train(df, 1.0, seed, per_class=distinct)
        kept = sub[(sub["split"] == "train") & (sub["label"] == 1)]
        assert kept["group"].nunique() == distinct


def test_new_species_folder_gets_the_next_label(raw_dir, tmp_path):
    # Plain sorting would put n10 between n1 and n2 and renumber n2
    with open(raw_dir / "monkey_labels.txt", "a") as f:
        f.write("n10   , latin_new\t , new_species                   , 2          , 1\r\n")
    for sub, n in (("training", 2), ("validation", 1)):
        d = raw_dir / sub / "n10"
        d.mkdir()
        for k in range(n):
            Image.new("RGB", (64, 64), (k * 90, 30, 200)).save(d / f"n10_{k:03d}.jpg")
    manifest = prepare_dataset(raw_dir, tmp_path / "with_n10", short_side=40)
    assert class_names(manifest) == SPECIES + ["new_species"]
    assert manifest.groupby("folder")["label"].first().to_dict() == {"n0": 0, "n1": 1, "n2": 2, "n10": 3}
