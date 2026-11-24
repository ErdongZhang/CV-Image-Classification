"""
Resize the raw Kaggle images once and write data/processed/manifest.csv.

    python scripts/prepare_data.py
"""
import argparse

from monkeyclf.data import make_splits, prepare_dataset, read_label_file


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", default="data")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--short-side", type=int, default=256)
    args = parser.parse_args()

    manifest = prepare_dataset(args.raw_dir, args.processed_dir, args.short_side)
    print(f"Wrote {len(manifest)} images to {args.processed_dir}")

    # Data audit: compare image counts with the counts stated in monkey_labels.txt
    stated = read_label_file(args.raw_dir).set_index("folder")
    counts = manifest.groupby(["folder", "source"]).size().unstack(fill_value=0)
    audit = stated[["common_name", "train_images", "validation_images"]].join(counts)
    audit = audit.rename(columns={"train": "train_found", "test": "validation_found"})
    print("\nImages per class (stated in monkey_labels.txt vs. found on disk):")
    print(audit.to_string())
    mismatch = (audit["train_images"] != audit["train_found"]) | (audit["validation_images"] != audit["validation_found"])
    if mismatch.any():
        print(f"\nNote: {mismatch.sum()} classes differ from the stated counts.")

    split = make_splits(manifest, val_fraction=0.15, split_seed=42, dedup_max_distance=12)
    print("\nDefault split (val_fraction=0.15, split_seed=42, near-duplicates within pHash distance 12):")
    print(split.groupby("split").size().to_string())
    print(f"Leaked test images (copy in training data): {split['leaked'].sum()} - "
          f"see scripts/check_duplicates.py")


if __name__ == "__main__":
    main()
