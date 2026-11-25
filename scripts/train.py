"""
Train one experiment (optionally for several seeds) and write results to runs/.

    python scripts/train.py --config configs/convnext_tiny.yaml
    python scripts/train.py --config configs/convnext_tiny.yaml --seeds 0 1 2
    python scripts/train.py --config configs/dinov2_vits14.yaml --name lc_dinov2_k5 \\
        --set data.train_per_class=5 data.resample_per_seed=true train.min_steps=300 train.select_best=false

For the full experiment grid use scripts/run_experiments.py.
"""
import argparse

from monkeyclf.seed import configure_determinism

configure_determinism()  # before anything touches CUDA

from monkeyclf.config import load_config  # noqa: E402
from monkeyclf.engine import run_experiment  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="YAML experiment config")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="override config values, e.g. train.epochs=20 model.finetune=full")
    parser.add_argument("--seeds", nargs="*", type=int, help="run once per seed (overrides `seed`)")
    parser.add_argument("--name", help="run name (default: from config)")
    args = parser.parse_args()

    overrides = list(args.set)
    if args.name:
        overrides.append(f"name={args.name}")
    seeds = args.seeds if args.seeds else [None]
    for seed in seeds:
        cfg = load_config(args.config, overrides + ([f"seed={seed}"] if seed is not None else []))
        run_experiment(cfg)


if __name__ == "__main__":
    main()
