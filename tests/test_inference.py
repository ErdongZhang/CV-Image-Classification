import json

import numpy as np
import pytest

from monkeyclf.engine import run_experiment
from monkeyclf.inference import find_images, load_policy, predict_images
from test_engine import tiny_config


@pytest.fixture
def trained_run(processed_dir, tmp_path):
    cfg = tiny_config(processed_dir, tmp_path)
    run_experiment(cfg, verbose=False)
    return cfg


def test_inference_reproduces_the_saved_test_predictions(trained_run, processed_dir):
    saved = np.load(trained_run.run_dir / "predictions_test.npz", allow_pickle=True)
    images = [processed_dir / p for p in saved["paths"]]
    result = predict_images(trained_run.run_dir, images, threshold=0.5, device="cpu")
    np.testing.assert_allclose(result["confidence"], saved["probs"].max(1), atol=1e-4)
    assert (result["species"].nunique() <= 3) and len(result) == len(images)


def test_threshold_routes_photos_to_review(trained_run, processed_dir):
    images = find_images([processed_dir / "validation"])
    everything = predict_images(trained_run.run_dir, images, threshold=0.0, device="cpu")
    nothing = predict_images(trained_run.run_dir, images, threshold=1.01, device="cpu")
    assert everything["decision"].eq("auto").all() and nothing["decision"].eq("review").all()
    assert (everything["confidence"] >= everything["runner_up_confidence"]).all()


def test_policy_file_needs_run_and_threshold(tmp_path):
    good, bad = tmp_path / "good.json", tmp_path / "bad.json"
    good.write_text(json.dumps({"run_dir": "runs/x/seed0", "threshold": 0.9}))
    bad.write_text(json.dumps({"run_dir": "runs/x/seed0"}))
    assert load_policy(good)["threshold"] == 0.9
    with pytest.raises(KeyError):
        load_policy(bad)


def test_find_images_rejects_other_files(tmp_path):
    (tmp_path / "notes.txt").write_text("x")
    with pytest.raises(ValueError):
        find_images([tmp_path / "notes.txt"])


def test_saved_class_list_survives_a_changed_dataset(trained_run, processed_dir):
    saved = json.loads((trained_run.run_dir / "classes.json").read_text())
    assert saved == ["mantled_howler", "patas_monkey", "bald_uakari"]
    images = find_images([processed_dir / "validation"])[:4]
    before = predict_images(trained_run.run_dir, images, threshold=0.5, device="cpu")
    # Renaming the species in the manifest must not change what the trained model reports
    manifest = processed_dir / "manifest.csv"
    manifest.write_text(manifest.read_text().replace("bald_uakari", "renamed").replace("patas_monkey", "other"))
    after = predict_images(trained_run.run_dir, images, threshold=0.5, device="cpu")
    assert before["species"].tolist() == after["species"].tolist()
