"""
Train the final screening model (gate + 11-class classifier) and save it.

    python scripts/train.py [--seed 0] [--output models/screening_model.pt]

Needs the photos prepared by scripts/prepare_data.py.
"""
import argparse

from monkeyclf.models import configure_determinism
from monkeyclf.pipeline import FILED, MODEL_PATH, train_screening_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and save the screening model.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default=str(MODEL_PATH))
    args = parser.parse_args()

    configure_determinism()
    model, check = train_screening_model(args.seed)
    model.save(args.output)
    filed = check["decision"].eq(FILED)
    wrong = filed & check["species"].ne(check["true_species"])
    print(f"Saved {args.output} (gate threshold {model.threshold:.4f})")
    print(f"Check on {len(check)} known test photos: {filed.mean():.1%} filed automatically, "
          f"{wrong.sum()} of them under a wrong species")


if __name__ == "__main__":
    main()
