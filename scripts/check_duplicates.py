"""
Report near-duplicate images and how they affect the train / val / test split.

A duplicate shared by training and test data leaks the answer and inflates the
test score. Images are compared by perceptual hash (computed in
prepare_data.py); pairs whose 64-bit hashes differ in at most `--max-distance`
bits are treated as the same photo. Visual inspection: same-species pairs up to
distance 12 are the same photo (re-cropped / re-watermarked), distance 14 is
mostly different photos. Close pairs with *different* species are listed for
review: a real duplicate would mean a labelling error, otherwise it is a hash
collision. They are not treated as duplicates.

    python scripts/check_duplicates.py
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from monkeyclf.data import hash_distances, load_manifest, make_splits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--max-distance", type=int, default=12, help="max Hamming distance (0-64)")
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--output", default="reports/duplicates.csv")
    args = parser.parse_args()

    manifest = load_manifest(args.processed_dir)
    original = np.where(manifest["source"] == "test", "test", "train")  # official Kaggle folders
    dist = hash_distances(manifest)

    upper = np.triu(np.ones_like(dist, dtype=bool), k=1)
    print("Image pairs per Hamming distance:")
    print({d: int(((dist == d) & upper).sum()) for d in range(0, 17, 2)})

    i, j = np.nonzero(upper & (dist <= args.max_distance))
    pairs = pd.DataFrame({
        "path_a": manifest["path"].to_numpy()[i], "folder_a": original[i],
        "species_a": manifest["species"].to_numpy()[i],
        "path_b": manifest["path"].to_numpy()[j], "folder_b": original[j],
        "species_b": manifest["species"].to_numpy()[j],
        "distance": dist[i, j],
    }).sort_values(["distance", "path_a"])
    pairs["folders"] = ["-".join(sorted(s)) for s in zip(pairs["folder_a"], pairs["folder_b"])]
    pairs["same_species"] = pairs["species_a"] == pairs["species_b"]
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(args.output, index=False)

    conflicts = pairs[pairs["species_a"] != pairs["species_b"]]
    pairs = pairs[pairs["species_a"] == pairs["species_b"]]
    print(f"\n{len(pairs)} near-duplicate pairs (distance <= {args.max_distance}, same species) "
          f"among {len(manifest)} images")
    print("Pairs by official folder (train = Kaggle training/, test = Kaggle validation/):")
    print(pairs.groupby("folders").size().to_string())
    if len(conflicts):
        print(f"\nClose pairs with different species - review by eye (label error or hash collision):")
        print(conflicts[["path_a", "species_a", "path_b", "species_b", "distance"]].to_string(index=False))

    df = make_splits(manifest, args.val_fraction, args.split_seed, args.max_distance)
    n_test = (df["split"] == "test").sum()
    print(f"\nTest images with a copy in the training data (leaked): "
          f"{df['leaked'].sum()} / {n_test} ({df['leaked'].sum() / n_test:.1%})")
    print(f"Training images removed because they copy a test image: {(df['split'] == 'excluded').sum()}")
    print("\nResulting split:")
    print(df.groupby("split").size().to_string())
    print(f"\nPairs saved to {args.output}")


if __name__ == "__main__":
    main()
