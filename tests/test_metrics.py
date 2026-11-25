import numpy as np
import pytest

from monkeyclf import metrics


def one_hot(idx, k=3, conf=1.0):
    p = np.full((len(idx), k), (1 - conf) / (k - 1))
    p[np.arange(len(idx)), idx] = conf
    return p


def test_ece_is_zero_when_confident_and_correct():
    labels = np.array([0, 1, 2, 1])
    assert metrics.expected_calibration_error(one_hot(labels), labels) == pytest.approx(0)


def test_ece_measures_overconfidence():
    labels = np.array([0, 0, 0, 0])
    preds = np.array([0, 0, 1, 1])  # 50% right while claiming 90%
    assert metrics.expected_calibration_error(one_hot(preds, conf=0.9), labels) == pytest.approx(0.4)


def test_bootstrap_ci_contains_point_estimate():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 3, 300)
    preds = np.where(rng.random(300) < 0.8, labels, (labels + 1) % 3)
    lo, hi = metrics.bootstrap_ci(labels, preds, n_boot=500)
    assert lo < metrics.accuracy(labels, preds) < hi


def test_mcnemar_counts_disagreements_and_is_symmetric():
    labels = np.zeros(20, dtype=int)
    a = np.zeros(20, dtype=int)
    b = np.zeros(20, dtype=int)
    b[:8] = 1  # B wrong on 8 images where A is right
    result = metrics.mcnemar_test(labels, a, b)
    assert (result["a_only_correct"], result["b_only_correct"]) == (8, 0)
    assert result["p_value"] < 0.01
    assert metrics.mcnemar_test(labels, b, a)["p_value"] == pytest.approx(result["p_value"])
    assert metrics.mcnemar_test(labels, a, a)["p_value"] == 1.0


def test_selective_curve_accepts_most_confident_first():
    labels = np.array([0, 0, 0, 0])
    probs = np.array([[0.9, 0.1, 0], [0.8, 0.2, 0], [0.3, 0.7, 0], [0.6, 0.4, 0]])
    curve = metrics.selective_curve(probs, labels)
    np.testing.assert_allclose(curve["coverage"], [0.25, 0.5, 0.75, 1.0])
    np.testing.assert_allclose(curve["accuracy"], [1, 1, 2 / 3, 3 / 4])


def test_threshold_for_accuracy_maximises_coverage_and_transfers():
    labels = np.array([0, 0, 0, 0])
    probs = np.array([[0.9, 0.1, 0], [0.8, 0.2, 0], [0.3, 0.7, 0], [0.6, 0.4, 0]])
    chosen = metrics.threshold_for_accuracy(probs, labels, target=1.0)
    assert chosen["coverage"] == 0.5 and chosen["threshold"] == 0.8
    applied = metrics.apply_threshold(probs, labels, chosen["threshold"])
    assert applied["n_accepted"] == 2 and applied["n_review"] == 2 and applied["accuracy"] == 1.0


def test_unreachable_accuracy_target_accepts_nothing():
    labels = np.array([1, 1])
    probs = one_hot(np.array([0, 0]))
    assert metrics.threshold_for_accuracy(probs, labels, target=0.99)["coverage"] == 0.0


def test_lower_bound_is_below_observed_accuracy_and_tightens_with_n():
    lb_small = metrics.accuracy_lower_bound(19, 20)
    lb_large = metrics.accuracy_lower_bound(950, 1000)
    assert lb_small < 0.95 and lb_large < 0.95
    assert lb_large > lb_small
    assert metrics.accuracy_lower_bound(0, 10) == 0.0


@pytest.mark.parametrize("target,expected", [(0.95, 59), (0.98, 149), (0.99, 299)])
def test_reviews_needed_to_certify_a_target(target, expected):
    n = metrics.min_reviewed_to_certify(target)
    assert n == expected
    assert metrics.accuracy_lower_bound(n, n) >= target > metrics.accuracy_lower_bound(n - 1, n - 1)


def test_conservative_threshold_needs_enough_evidence():
    labels = np.zeros(100, dtype=int)
    probs = one_hot(labels, conf=0.9)  # 100 confident, correct predictions
    assert metrics.threshold_for_accuracy(probs, labels, 0.95, confidence=0.95)["coverage"] == 1.0
    assert metrics.threshold_for_accuracy(probs, labels, 0.98, confidence=0.95)["coverage"] == 0.0  # needs 149
