"""
Screen a folder of photos: file known species automatically, send the rest to manual review.

    python scripts/predict.py path/to/photos [--output predictions.csv] [--model models/screening_model.pt]

Writes one row per photo: decision, species, reason for review, scores.
"""
import argparse

from monkeyclf.pipeline import MODEL_PATH, REVIEW, ScreeningModel, predict_folder


def main() -> None:
    parser = argparse.ArgumentParser(description="Screen a folder of photos.")
    parser.add_argument("photo_dir")
    parser.add_argument("--output", default="predictions.csv")
    parser.add_argument("--model", default=str(MODEL_PATH))
    args = parser.parse_args()

    result = predict_folder(ScreeningModel.load(args.model), args.photo_dir)
    result.to_csv(args.output, index=False, float_format="%.4f")
    review = result["decision"].eq(REVIEW)
    print(f"{len(result)} photos: {(~review).sum()} filed automatically, {review.sum()} sent to manual review "
          f"({(~review).mean():.1%} of manual review saved)")
    print(f"Details: {args.output}")


if __name__ == "__main__":
    main()
