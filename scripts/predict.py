"""
Identify the species on new photos and route each one: accepted automatically
or sent to an expert, according to the routing policy chosen in
notebooks/04_human_in_the_loop.ipynb.

    python scripts/predict.py path/to/photos/ --output predictions.csv
    python scripts/predict.py img1.jpg img2.jpg --threshold 0.9   # override the policy
"""
import argparse

from monkeyclf.inference import find_images, load_policy, predict_images


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="+", help="image files and/or folders")
    parser.add_argument("--policy", default="reports/routing_policy.json",
                        help="JSON with run_dir and threshold (written by notebook 04)")
    parser.add_argument("--run", help="override the policy's run directory")
    parser.add_argument("--threshold", type=float, help="override the policy's confidence threshold")
    parser.add_argument("--output", default="predictions.csv")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    policy = load_policy(args.policy) if (args.run is None or args.threshold is None) else {}
    run_dir = args.run or policy["run_dir"]
    threshold = args.threshold if args.threshold is not None else policy["threshold"]

    images = find_images(args.inputs)
    if not images:
        parser.error("no images found")
    result = predict_images(run_dir, images, threshold, args.device)
    result.to_csv(args.output, index=False)

    auto = result["decision"].eq("auto")
    print(f"{len(result)} photos -> {auto.sum()} identified automatically ({auto.mean():.0%}), "
          f"{(~auto).sum()} sent to expert review | model {run_dir}, threshold {threshold:.3f}")
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
