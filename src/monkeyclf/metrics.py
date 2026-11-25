"""
Evaluation metrics and statistical tests.

Inputs are NumPy arrays: `labels` (n,), `preds` (n,) and `probs` (n, k) with
softmax probabilities.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.stats import beta, binomtest
from sklearn.metrics import f1_score


def accuracy(labels: np.ndarray, preds: np.ndarray) -> float:
    return float(np.mean(labels == preds))


def macro_f1(labels: np.ndarray, preds: np.ndarray) -> float:
    return float(f1_score(labels, preds, average="macro"))


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """
    Gap between confidence and accuracy, averaged over confidence bins.

    0 means "when the model says 90%, it is right 90% of the time". Matters
    here because confidence decides which images skip human review.
    """
    confidence = probs.max(axis=1)
    correct = probs.argmax(axis=1) == labels
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (confidence > lo) & (confidence <= hi)
        if in_bin.any():
            ece += in_bin.mean() * abs(correct[in_bin].mean() - confidence[in_bin].mean())
    return float(ece)


def bootstrap_ci(
    labels: np.ndarray,
    preds: np.ndarray,
    metric: Callable[[np.ndarray, np.ndarray], float] = accuracy,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval of `metric` over test images."""
    rng = np.random.default_rng(seed)
    n = len(labels)
    stats = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        stats[i] = metric(labels[idx], preds[idx])
    return float(np.quantile(stats, alpha / 2)), float(np.quantile(stats, 1 - alpha / 2))


def mcnemar_test(labels: np.ndarray, preds_a: np.ndarray, preds_b: np.ndarray) -> dict:
    """
    Exact McNemar test: do models A and B have different error rates on the same images?

    Only images where exactly one model is right carry information:
    b = A right / B wrong, c = A wrong / B right. Under H0, b ~ Binomial(b + c, 0.5).
    """
    a_right = preds_a == labels
    b_right = preds_b == labels
    b = int(np.sum(a_right & ~b_right))
    c = int(np.sum(~a_right & b_right))
    p_value = 1.0 if b + c == 0 else binomtest(b, b + c, 0.5).pvalue
    return {"a_only_correct": b, "b_only_correct": c, "p_value": float(p_value)}


def selective_curve(probs: np.ndarray, labels: np.ndarray) -> dict[str, np.ndarray]:
    """
    Accuracy of the automatically handled images vs. the share handled (coverage).

    Images are accepted in order of decreasing confidence; the rest would go to
    a human. Entry i describes accepting the i+1 most confident images.
    """
    confidence = probs.max(axis=1)
    correct = probs.argmax(axis=1) == labels
    order = np.argsort(-confidence, kind="stable")
    n_accepted = np.arange(1, len(labels) + 1)
    return {
        "threshold": confidence[order],
        "coverage": n_accepted / len(labels),
        "accuracy": np.cumsum(correct[order]) / n_accepted,
    }


def accuracy_lower_bound(n_correct, n, confidence: float = 0.95):
    """
    One-sided Clopper-Pearson lower bound on accuracy from `n_correct` of `n`.

    "With 95% confidence the true accuracy is at least this." Works on arrays.
    """
    n_correct, n = np.asarray(n_correct), np.asarray(n)
    bound = beta.ppf(1 - confidence, n_correct, n - n_correct + 1)
    return np.where(n_correct > 0, np.nan_to_num(bound), 0.0)


def min_reviewed_to_certify(target: float, confidence: float = 0.95) -> int:
    """
    Smallest number of error-free reviewed predictions whose accuracy lower
    bound reaches `target` (n with target**n <= 1 - confidence). Any error
    raises the number further.
    """
    return int(np.ceil(np.log(1 - confidence) / np.log(target)))


def threshold_for_accuracy(probs: np.ndarray, labels: np.ndarray, target: float,
                           confidence: float | None = None) -> dict:
    """
    Lowest confidence threshold whose accepted images reach `target` accuracy.

    Choose it on calibration data that resembles production, then check it on
    other data with `apply_threshold` - checking on the same data would
    overstate the result. With `confidence` (e.g. 0.95) the accepted images
    must reach the target in the Clopper-Pearson lower bound, not just on
    average: a conservative threshold that needs enough calibration data.
    """
    curve = selective_curve(probs, labels)
    if confidence is None:
        reached = curve["accuracy"]
    else:
        n = np.arange(1, len(labels) + 1)
        reached = accuracy_lower_bound(np.round(curve["accuracy"] * n), n, confidence)
    ok = np.flatnonzero(reached >= target)
    if len(ok) == 0:
        return {"threshold": 1.0, "coverage": 0.0, "accuracy": float("nan")}
    i = ok[-1]
    return {
        "threshold": float(curve["threshold"][i]),
        "coverage": float(curve["coverage"][i]),
        "accuracy": float(curve["accuracy"][i]),
    }


def apply_threshold(probs: np.ndarray, labels: np.ndarray, threshold: float) -> dict:
    """Coverage and accuracy when images with confidence >= threshold are auto-accepted."""
    accepted = probs.max(axis=1) >= threshold
    coverage = float(accepted.mean())
    acc = float(np.mean(probs[accepted].argmax(axis=1) == labels[accepted])) if accepted.any() else float("nan")
    return {"threshold": float(threshold), "coverage": coverage, "accuracy": acc,
            "n_accepted": int(accepted.sum()), "n_review": int((~accepted).sum())}
