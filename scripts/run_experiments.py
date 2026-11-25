"""
Run the experiment grid behind the analysis notebooks. Finished runs (metrics.json present) are
skipped, so the script can be interrupted and restarted.

    python scripts/run_experiments.py                 # everything
    python scripts/run_experiments.py compare         # model comparison only
    python scripts/run_experiments.py learning_curve  # learning curve only
    python scripts/run_experiments.py lr_sensitivity  # learning-rate check
    python scripts/run_experiments.py --dry-run       # list the runs

compare         3 models x 5 seeds, full training data, best epoch chosen on val.
                -> model choice (accuracy with uncertainty, speed, size)
learning_curve  3 models x {1, 2, 5, 10, 20, 50, all} labelled images per class
                x 5 seeds. Each seed labels a different random subset, every
                run trains for at least 300 optimizer steps and keeps its last
                epoch (a team with 10 labels has no large validation set to
                pick epochs on).
                -> how many images need to be labelled
lr_sensitivity  learning rate x1/3 and x3 of each model's default at 5 and 10
                images per class (where DINOv2 and ConvNeXt are 1-2 points
                apart), same protocol as learning_curve; x1 = learning_curve runs.
                -> would a better-tuned learning rate change the model choice?
"""
import argparse
import gc
import time
from pathlib import Path

from monkeyclf.seed import configure_determinism

configure_determinism()  # before anything touches CUDA

import torch  # noqa: E402

from monkeyclf.config import load_config  # noqa: E402
from monkeyclf.engine import run_experiment  # noqa: E402

MODELS = ["dinov2_vits14", "efficientnet_b0", "convnext_tiny"]
SEEDS = [0, 1, 2, 3, 4]
PER_CLASS = [1, 2, 5, 10, 20, 50, 0]  # 0 = all training images
LR_CHECK_PER_CLASS = [5, 10]
LR_MULTIPLIERS = {"lr0.33x": 1 / 3, "lr3x": 3}
LC_OVERRIDES = ["data.resample_per_seed=true", "train.min_steps=300", "train.select_best=false",
                "train.save_checkpoint=false"]


def grid(experiment: str):
    if experiment == "compare":
        for model in MODELS:
            yield f"compare_{model}", model, []
    elif experiment == "learning_curve":
        for k in PER_CLASS:
            for model in MODELS:
                yield f"lc_{model}_k{k if k else 'all'}", model, [f"data.train_per_class={k}", *LC_OVERRIDES]
    elif experiment == "lr_sensitivity":
        for k in LR_CHECK_PER_CLASS:
            for model in MODELS:
                base_lr = load_config(f"configs/{model}.yaml").train.lr
                for tag, mult in LR_MULTIPLIERS.items():
                    yield f"lc_{model}_k{k}_{tag}", model, [
                        f"data.train_per_class={k}", f"train.lr={base_lr * mult:.6g}", *LC_OVERRIDES]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiments", nargs="*", default=["compare", "learning_curve", "lr_sensitivity"],
                        choices=["compare", "learning_curve", "lr_sensitivity"])
    parser.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    runs = [(name, model, overrides, seed)
            for experiment in args.experiments
            for name, model, overrides in grid(experiment)
            for seed in args.seeds]
    todo = [r for r in runs if not (Path("runs") / r[0] / f"seed{r[3]}" / "metrics.json").exists()]
    print(f"{len(runs)} runs, {len(runs) - len(todo)} already done, {len(todo)} to go")
    if args.dry_run:
        for name, _, overrides, seed in todo:
            print(f"  {name} seed={seed} {' '.join(overrides)}")
        return

    start = time.perf_counter()
    for i, (name, model, overrides, seed) in enumerate(todo, 1):
        cfg = load_config(f"configs/{model}.yaml", overrides + [f"name={name}", f"seed={seed}"])
        print(f"\n### run {i}/{len(todo)}  ({(time.perf_counter() - start) / 60:.1f} min elapsed)")
        run_experiment(cfg)
        gc.collect()
        torch.cuda.empty_cache()
    print(f"\nAll done in {(time.perf_counter() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
