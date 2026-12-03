import numpy as np
import pandas as pd
import pytest
import torch

from monkeyclf.models import fit_linear_head, predict_proba
from monkeyclf.screening import batch_metrics, decisions, known_pass_threshold, pool_order, quotas, rates


def test_known95_threshold_passes_at_least_95_percent_of_validation_photos():
    scores = np.random.default_rng(0).random(148)
    threshold = known_pass_threshold(scores, 0.95)
    assert (scores <= threshold).mean() >= 0.95
    assert (scores <= threshold - 1e-12).mean() < 0.95   # the lowest such threshold


def test_quotas_spread_photos_evenly_and_respect_what_each_species_has():
    assert quotas(44, {"m4": 100, "m5": 100, "m7": 100, "m8": 100, "m11": 100, "m13": 100}) == \
        {"m4": 8, "m5": 8, "m7": 7, "m8": 7, "m11": 7, "m13": 7}
    capped = quotas(30, {"m4": 5, "m5": 100})
    assert capped == {"m4": 5, "m5": 25}
    with pytest.raises(ValueError):
        quotas(10, {"m4": 3, "m5": 3})


def test_pool_order_takes_one_photo_per_near_duplicate_group_first():
    pool = pd.DataFrame({"folder": ["m4"] * 5, "group": [0, 0, 0, 1, 2]})
    order = pool_order(pool, seed=3)["m4"]
    assert sorted(pool.loc[order[:3], "group"]) == [0, 1, 2]


def test_same_seed_gives_the_same_head():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(40, 8)), rng.integers(0, 2, 40)
    a = fit_linear_head(x, y, 2, seed=1, device=torch.device("cpu"), epochs=3)
    b = fit_linear_head(x, y, 2, seed=1, device=torch.device("cpu"), epochs=3)
    assert torch.equal(a.weight, b.weight)


def test_validation_photos_keep_the_best_epoch():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(60, 8)), rng.integers(0, 3, 60)
    head = fit_linear_head(x, y, 3, seed=0, device=torch.device("cpu"), epochs=5, x_val=x[:20], y_val=y[:20])
    best = head.history.loc[head.history["epoch"] == head.best_epoch].iloc[0]
    assert best["validation accuracy"] == head.history["validation accuracy"].max()
    accuracy = (predict_proba(head, x[:20], torch.device("cpu")).argmax(1) == y[:20]).mean()
    assert accuracy == pytest.approx(best["validation accuracy"])


def test_generations_and_batch_mix():
    # one run: 4 known photos (labels 0, 0, 1, 1) and 2 photos of an unseen species
    photos = pd.DataFrame({
        "held_out": "m5", "draw": 0, "path": list("abcdef"),
        "kind": ["known"] * 4 + ["unseen"] * 2, "label": [0, 0, 1, 1, -1, -1],
        "gate_flag": [False, False, False, True, True, False],
        "gen1_pred": [0, 0, 0, 1, 1, 0],          # third known photo named wrongly
        "gen3_pred": [0, 0, 1, 1, 0, 10],         # 10 = unknown: catches the unseen photo the gate missed
    })
    r = rates(decisions(photos, n_classes=10)).set_index("generation")
    assert r.loc["Gen 1", ["known_review", "known_auto_right", "known_auto_wrong", "unseen_caught"]].tolist() == \
        [0, 0.75, 0.25, 0]
    assert r.loc["Gen 2", ["known_review", "known_auto_right", "known_auto_wrong", "unseen_caught"]].tolist() == \
        [0.25, 0.5, 0.25, 0.5]
    assert r.loc["Gen 3", ["known_review", "known_auto_right", "known_auto_wrong", "unseen_caught"]].tolist() == \
        [0.25, 0.75, 0, 1]

    batches = batch_metrics(r.reset_index(), shares=(0.0, 0.2)).set_index(["generation", "other_species_share"])
    gen1 = batches.loc[("Gen 1", 0.2)]
    assert gen1["sent_to_review"] == 0 and gen1["manual_review_saved"] == 1
    assert gen1["wrong_records_per_1000"] == pytest.approx(1000 * (0.8 * 0.25 + 0.2))
    gen3 = batches.loc[("Gen 3", 0.2)]
    assert gen3["sent_to_review"] == pytest.approx(0.8 * 0.25 + 0.2)
    assert gen3["accuracy_of_automatic_labels"] == 1
