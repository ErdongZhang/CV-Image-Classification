import json

import numpy as np
import pytest
import torch

from monkeyclf.config import load_config
from monkeyclf.engine import load_run_model, run_experiment


def tiny_config(processed_dir, tmp_path, model="efficientnet_b0", finetune="partial", **extra):
    overrides = [
        f"data.processed_dir={processed_dir}", "data.num_workers=0",
        "data.short_side=40", "data.image_size=28", "data.batch_size=8", "data.val_fraction=0.2",
        f"model.name={model}", "model.pretrained=false", f"model.finetune={finetune}",
        "train.epochs=2", "train.amp=false", f"train.feature_cache_dir={tmp_path / 'cache'}",
        f"output_dir={tmp_path / 'runs'}", "device=cpu", "name=tiny",
    ] + [f"{k}={v}" for k, v in extra.items()]
    return load_config(None, overrides)


def test_run_writes_all_artifacts(processed_dir, tmp_path):
    cfg = tiny_config(processed_dir, tmp_path)
    summary = run_experiment(cfg, verbose=False)
    for name in ("config.yaml", "history.csv", "metrics.json", "predictions_val.npz",
                 "predictions_test.npz", "train_files.csv", "best.pt"):
        assert (cfg.run_dir / name).exists(), name
    saved = json.loads((cfg.run_dir / "metrics.json").read_text())
    assert saved["test"]["n"] == 12 and saved["test_clean"]["n"] == 11  # one leaked test image
    leaked = np.load(cfg.run_dir / "predictions_test.npz", allow_pickle=True)["leaked"]
    assert leaked.sum() == 1
    train_files = (cfg.run_dir / "train_files.csv").read_text()
    assert "n0_leak" not in train_files
    probs = np.load(cfg.run_dir / "predictions_test.npz", allow_pickle=True)["probs"]
    np.testing.assert_allclose(probs.sum(1), 1, atol=1e-5)
    assert 1 <= summary["best_epoch"] <= 2


@pytest.mark.parametrize("model,finetune", [("efficientnet_b0", "partial"), ("dinov2_vits14", "head")])
def test_same_seed_gives_identical_results(processed_dir, tmp_path, model, finetune):
    runs = []
    for sub in ("a", "b"):
        cfg = tiny_config(processed_dir, tmp_path / sub, model, finetune)
        summary = run_experiment(cfg, verbose=False)
        runs.append((summary, np.load(cfg.run_dir / "predictions_test.npz", allow_pickle=True)["probs"]))
    np.testing.assert_array_equal(runs[0][1], runs[1][1])
    assert runs[0][0]["test"] == runs[1][0]["test"]


def test_linear_probe_caches_features_and_trains_only_the_head(processed_dir, tmp_path):
    first = run_experiment(tiny_config(processed_dir, tmp_path, "dinov2_vits14", "head"), verbose=False)
    assert first["feature_seconds"] > 0
    assert list((tmp_path / "cache").glob("dinov2_vits14_*.npz"))
    second = run_experiment(tiny_config(processed_dir, tmp_path, "dinov2_vits14", "head", seed=1), verbose=False)
    assert second["feature_seconds"] == 0  # reused from disk
    assert first["params_trainable"] == 384 * 3 + 3


@pytest.mark.parametrize("model,finetune", [("efficientnet_b0", "partial"), ("dinov2_vits14", "head")])
def test_saved_model_reproduces_saved_predictions(processed_dir, tmp_path, model, finetune):
    from monkeyclf.data import load_splits, make_loader
    from monkeyclf.engine import predict

    cfg = tiny_config(processed_dir, tmp_path, model, finetune)
    run_experiment(cfg, verbose=False)
    restored, restored_cfg = load_run_model(cfg.run_dir)
    df = load_splits(restored_cfg.data)
    probs, _, _ = predict(restored, make_loader(df[df["split"] == "test"], restored_cfg.data, train=False),
                          torch.device("cpu"))
    saved = np.load(cfg.run_dir / "predictions_test.npz", allow_pickle=True)["probs"]
    np.testing.assert_allclose(probs, saved, atol=1e-4)


def test_train_fraction_shrinks_only_the_training_set(processed_dir, tmp_path):
    extra = {"train.save_checkpoint": "false"}
    full = run_experiment(tiny_config(processed_dir, tmp_path / "f", **extra), verbose=False)
    half = run_experiment(tiny_config(processed_dir, tmp_path / "h", **extra, **{"data.train_fraction": 0.5}),
                          verbose=False)
    assert half["n_train"] < full["n_train"]
    assert half["test"]["n"] == full["test"]["n"]
    assert not (tmp_path / "h/runs/tiny/seed0/best.pt").exists()


def test_tiny_subset_gets_min_steps_and_can_skip_epoch_selection(processed_dir, tmp_path):
    cfg = tiny_config(processed_dir, tmp_path, **{
        "data.train_per_class": 2, "data.resample_per_seed": "true",
        "train.min_steps": 10, "train.select_best": "false", "train.save_checkpoint": "false"})
    summary = run_experiment(cfg, verbose=False)
    assert summary["n_train"] == 6
    assert summary["epochs_run"] == 10  # 6 images, batch 8 -> 1 step per epoch
    assert summary["best_epoch"] == summary["epochs_run"]


def test_resample_per_seed_labels_different_images(processed_dir, tmp_path):
    files = []
    for seed in (0, 1):
        cfg = tiny_config(processed_dir, tmp_path, model="dinov2_vits14", finetune="head", seed=seed, **{
            "data.train_per_class": 2, "data.resample_per_seed": "true", "train.save_checkpoint": "false"})
        run_experiment(cfg, verbose=False)
        files.append((cfg.run_dir / "train_files.csv").read_text())
    assert files[0] != files[1]
