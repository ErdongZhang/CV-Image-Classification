"""
Resize every photo once (short side 256 px) and write the manifests.

    python scripts/prepare_data.py

Known species: data/raw/kaggle (training/, validation/, monkey_labels.txt)   -> data/processed/kaggle
New species:   data/raw/new_species (<species folder>/, monkeylabel.txt)     -> data/processed/new_species
"""
from monkeyclf.data import load_known, load_new_species, prepare_dataset


def main() -> None:
    prepare_dataset()
    known = load_known()
    print("Known species (excluded photos dropped):")
    print(known.groupby("split").size().to_string())
    new = load_new_species()
    print(f"\nNew species: {len(new)} photos")
    print(new.groupby(["folder", "species", "split"]).size().unstack().to_string())


if __name__ == "__main__":
    main()
