"""
Generations 2 and 3: keeping photos of other species away from the 10-species classifier.

  Gen 1  10-class head                     every photo gets one of the 10 names
  Gen 2  gate + 10-class head              the gate sends photos it calls "unknown" to manual review
  Gen 3  gate + 11-class head              also sends photos the 11-class head calls "unknown" to review

The species under test must be new to the screening models, so each of the 7 new species
is held out in turn (7 rounds). In each round the gate and the 11-class head learn from the
known training photos plus unknown photos drawn from the other 6 new species; the held-out
species is mixed into the test only. Each round is repeated with 5 draws of the unknown
training photos (repeated stratified nested subsampling with near-duplicate control):
7 x 5 = 35 runs. Seed s also trains the generation-1 classifier of draw s.

Gate threshold ("known95"): set on the 148 known validation photos so that 95% of them pass.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from .data import folder_order
from .models import fit_linear_head, predict_proba

UNKNOWN_TRAIN_SHARE = 0.20      # unknown training photos = 20% of the 884 known training photos (177)
MIN_KNOWN_PASS = 0.95           # known95: share of known validation photos that must pass the gate
DRAW_SEEDS = (0, 1, 2, 3, 4)
BATCH_SHARES = (0.0, 0.10, 0.20, 0.30)   # share of other-species photos in a batch (scenarios)
GENERATIONS = {
    "Gen 1": "10 classes only",
    "Gen 2": "gate + 10 classes",
    "Gen 3": "gate + 11 classes",
}


# ------------------------------------------------------------------ sampling
def pool_order(pool: pd.DataFrame, seed: int) -> dict[str, np.ndarray]:
    """Per species, pool photos in random order, one photo per near-duplicate group first."""
    rng = np.random.default_rng(seed)
    order = {}
    for folder, species in pool.groupby("folder"):
        shuffled = species.loc[rng.permutation(species.index.to_numpy())]
        repeat = shuffled["group"].duplicated()
        order[folder] = np.concatenate([shuffled.index[~repeat], shuffled.index[repeat]])
    return order


def quotas(n: int, available: dict[str, int]) -> dict[str, int]:
    """Spread n photos as evenly as possible over the species, capped by what each species has."""
    folders = sorted(available, key=folder_order)
    quota, left = dict.fromkeys(folders, 0), n
    while left > 0:
        open_ = [f for f in folders if quota[f] < available[f]]
        if not open_:
            raise ValueError(f"{n} unknown training photos requested, only {sum(available.values())} in the pool")
        each, extra = divmod(left, len(open_))
        for i, f in enumerate(open_):
            add = min(each + (i < extra), available[f] - quota[f])
            quota[f] += add
            left -= add
    return quota


def known_pass_threshold(known_val_scores: np.ndarray, min_pass: float = MIN_KNOWN_PASS) -> float:
    """Lowest threshold at which at least `min_pass` of the known validation photos pass (score <= threshold)."""
    s = np.sort(known_val_scores)
    return float(s[max(int(np.ceil(min_pass * len(s))) - 1, 0)])


def draw_unknown(pool: pd.DataFrame, n: int, seed: int) -> np.ndarray:
    """Index labels of n unknown training photos, spread evenly over the pool's species."""
    allocation = quotas(n, pool["folder"].value_counts().to_dict())
    order = pool_order(pool, seed)
    return np.concatenate([order[f][:count] for f, count in allocation.items()])


# ------------------------------------------------------------------ training
def fit_screening(x_known: np.ndarray, y_known: np.ndarray, x_unknown: np.ndarray, x_known_val: np.ndarray,
                  n_classes: int, seed: int, device: torch.device, min_known_pass: float = MIN_KNOWN_PASS):
    """Gate, its threshold (known95) and the 11-class head, all learned from the same photos."""
    x = np.concatenate([x_known, x_unknown])
    gate = fit_linear_head(x, np.r_[np.zeros(len(x_known)), np.ones(len(x_unknown))], 2, seed, device,
                           class_weighted=True)
    threshold = known_pass_threshold(predict_proba(gate, x_known_val, device)[:, 1], min_known_pass)
    head11 = fit_linear_head(x, np.r_[y_known, np.full(len(x_unknown), n_classes)], n_classes + 1, seed, device,
                             class_weighted=True)
    return gate, threshold, head11


# ----------------------------------------------------------------- experiment
def run_screening(known: pd.DataFrame, x_known: np.ndarray, new: pd.DataFrame, x_new: np.ndarray,
                  device: torch.device, unknown_train_share: float = UNKNOWN_TRAIN_SHARE,
                  seeds=DRAW_SEEDS, min_known_pass: float = MIN_KNOWN_PASS, progress=None) -> pd.DataFrame:
    """
    One row per test photo per run (held-out species x draw): the 272 known test photos and
    all photos of the held-out species, with what each generation does with the photo.

    Columns: held_out, draw, path, kind ("known" / "unseen"), label (-1 for unseen photos),
    gate_score, threshold, gate_flag, gen1_pred, gen3_pred (n_classes = "unknown").
    """
    y = known["label"].to_numpy()
    train, val, test = (known["split"].eq(s).to_numpy() for s in ("train", "val", "test"))
    n_classes = int(y[train].max()) + 1
    n_unknown = round(unknown_train_share * train.sum())

    classifiers = {seed: fit_linear_head(x_known[train], y[train], n_classes, seed, device,   # best epoch
                                         x_val=x_known[val], y_val=y[val]) for seed in seeds}
    folders = sorted(new["folder"].unique(), key=folder_order)
    runs = [(folder, seed) for folder in folders for seed in seeds]
    frames = []
    for folder, seed in (progress or (lambda it, **_: it))(runs, desc="screening runs", unit="run"):
        unseen = new["folder"].eq(folder).to_numpy()
        pool = new[~unseen & new["split"].eq("pool").to_numpy()]
        chosen = draw_unknown(pool, n_unknown, seed)
        assert not unseen[chosen].any(), "the held-out species must not be in training"

        x_test = np.concatenate([x_known[test], x_new[unseen]])
        gate, threshold, head11 = fit_screening(x_known[train], y[train], x_new[chosen], x_known[val],
                                                n_classes, seed, device, min_known_pass)
        gate_score = predict_proba(gate, x_test, device)[:, 1]

        n_known, n_unseen = int(test.sum()), int(unseen.sum())
        frames.append(pd.DataFrame({
            "held_out": folder, "draw": seed,
            "path": np.r_[known.loc[test, "path"].to_numpy(), new.loc[unseen, "path"].to_numpy()],
            "kind": np.r_[np.full(n_known, "known"), np.full(n_unseen, "unseen")],
            "label": np.r_[y[test], np.full(n_unseen, -1)],
            "gate_score": gate_score, "threshold": threshold, "gate_flag": gate_score > threshold,
            "gen1_pred": predict_proba(classifiers[seed], x_test, device).argmax(1),
            "gen3_pred": predict_proba(head11, x_test, device).argmax(1),
        }))
    photos = pd.concat(frames, ignore_index=True)
    photos.attrs["n_classes"] = n_classes
    return photos


def decisions(photos: pd.DataFrame, n_classes: int) -> pd.DataFrame:
    """Per photo and generation: sent to review, or the species name filed automatically."""
    unknown11 = photos["gen3_pred"].eq(n_classes)
    review = {"Gen 1": np.zeros(len(photos), bool), "Gen 2": photos["gate_flag"].to_numpy(),
              "Gen 3": (photos["gate_flag"] | unknown11).to_numpy()}
    named = {"Gen 1": photos["gen1_pred"], "Gen 2": photos["gen1_pred"], "Gen 3": photos["gen3_pred"]}
    return pd.concat([photos.assign(generation=g, review=review[g], named=named[g].to_numpy())
                      for g in GENERATIONS], ignore_index=True)


def rates(decided: pd.DataFrame) -> pd.DataFrame:
    """
    Per run and generation:
      known_review       known photos sent to review
      known_auto_right   known photos filed automatically under the right species
      known_auto_wrong   known photos filed automatically under a wrong species
      unseen_caught      other-species photos sent to review (filed automatically = always wrong)
    """
    known = decided["kind"].eq("known")
    auto = ~decided["review"]
    frame = decided.assign(known_review=decided["review"] & known,
                           known_auto_right=auto & known & decided["named"].eq(decided["label"]),
                           known_auto_wrong=auto & known & decided["named"].ne(decided["label"]),
                           unseen_caught=decided["review"] & ~known)
    keys = ["generation", "held_out", "draw"]
    known_rates = frame[known].groupby(keys)[["known_review", "known_auto_right", "known_auto_wrong"]].mean()
    unseen_rates = frame[~known].groupby(keys)[["unseen_caught"]].mean()
    return known_rates.join(unseen_rates).reset_index()


def batch_metrics(run_rates: pd.DataFrame, shares=BATCH_SHARES) -> pd.DataFrame:
    """
    Results for a batch in which a share p of the photos shows other species. Each photo is
    handled on its own, so per-photo rates carry over to any mix:
      sent to review       (1 - p) * known_review + p * unseen_caught
      manual review saved  1 - sent to review (all photos were reviewed by hand before)
      wrong records        (1 - p) * known_auto_wrong + p * (1 - unseen_caught)
      accuracy of automatic labels   right automatic labels / all automatic labels
      screening accuracy   known photos filed automatically + other species sent to review
    """
    rows = []
    for p in shares:
        r = run_rates
        review = (1 - p) * r["known_review"] + p * r["unseen_caught"]
        wrong = (1 - p) * r["known_auto_wrong"] + p * (1 - r["unseen_caught"])
        right = (1 - p) * r["known_auto_right"]
        rows.append(r[["generation", "held_out", "draw"]].assign(
            other_species_share=p,
            sent_to_review=review,
            manual_review_saved=1 - review,
            accuracy_of_automatic_labels=right / (right + wrong),
            wrong_records_per_1000=1000 * wrong,
            screening_accuracy=(1 - p) * (1 - r["known_review"]) + p * r["unseen_caught"]))
    return pd.concat(rows, ignore_index=True)
