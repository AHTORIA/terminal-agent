"""Explore global shrinkage versus evidence in earlier actions. Training dialogues only."""
from __future__ import annotations

import argparse
from pathlib import Path

import run
import numpy as np
from sklearn.model_selection import KFold

import audit
import evaluation as ev
from structural import Config, DIGESTS, K, Sample, Transitions, history, keys, load_split

ALPHAS = (4, 16, 64)
METHODS = ("base", "global", "recent", "equal", "last", "older")


def components(prefix, pi):
    past = history(prefix)
    m = len(past.prev)
    w = float(past.weighted.sum())
    old = np.bincount(past.prev[3:], minlength=K, weights=.7**np.arange(max(0, m-3)))
    q = {
        "global": pi,
        "recent": past.weighted/w if m else pi,
        "equal": np.bincount(past.prev, minlength=K)/m if m else pi,
        "last": np.eye(K)[past.prev[0]] if m else pi,
        "older": old / old.sum() if m > 3 else pi,
    }
    return w, q


def mixed_probabilities(model, sample):
    base = model.predict(sample.prefixes)
    probabilities = {name: np.empty_like(base) for name in METHODS}
    probabilities["base"] = base
    support = np.zeros(len(base), dtype=int)
    for i, prefix in enumerate(sample.prefixes):
        w, alternatives = components(prefix, model.pi)
        for name, vector in alternatives.items():
            probabilities[name][i] = (12*base[i]+w*vector)/(12+w)
        deepest = list(keys(history(prefix), model.config))[-1]
        if deepest in model.counts:
            support[i] = model.counts[deepest].sum()
    return support, probabilities


def strata(sample, support):
    m = np.asarray([len(history(p).prev) for p in sample.prefixes])
    return {"all": m >= 0, "prior_gt3": m > 3, "unseen": support == 0,
            "n1_4": (support >= 1) & (support <= 4),
            "n5_19": (support >= 5) & (support < 20), "n20plus": support >= 20}


def contrast(sample, loss_a, loss_b, mask, boot, folds):
    group = sample.group[mask]
    diff = np.bincount(group, weights=(loss_b-loss_a)[mask], minlength=sample.dialogues)
    n = np.bincount(group, minlength=sample.dialogues)
    denominator = boot @ n
    numerator = boot @ diff
    return {"method_gain_nats": float(diff.sum()/n.sum()),
            "descriptive_ci_95": ev.interval(numerator[denominator > 0]/denominator[denominator > 0]),
            "fold_nats": [float(diff[folds == f].sum()/n[folds == f].sum()) for f in range(5)]}


def investigate(rows, alpha, boot):
    full = Sample.make(rows)
    folds = np.full(full.dialogues, -1)
    support = np.zeros(len(full.labels), dtype=int)
    metrics = {key: {col: np.zeros(len(full.labels), dtype=np.int64 if col == "y" else float)
                     for col in ("y", "loss", "max_prob")} for key in METHODS}
    split = KFold(n_splits=5, shuffle=True, random_state=771)
    config = Config("prefix", depth=3, alpha=alpha, tilt=.5)
    for f, (training, held) in enumerate(split.split(rows)):
        assert not set(training) & set(held)
        train = Sample.make(tuple(rows[i] for i in training))
        target = Sample.make(tuple(rows[i] for i in held))
        indexes = np.isin(full.group, held)
        np.testing.assert_array_equal(full.labels[indexes], target.labels)
        np.testing.assert_array_equal(full.group[indexes], held[target.group])
        folds[held] = f
        model = Transitions(train, config)
        n, probabilities = mixed_probabilities(model, target)
        support[indexes] = n
        # Check exact equivalence to the original finite-beta estimator.
        nominal = Transitions(train, Config("prefix", depth=3, alpha=alpha, beta=12, tilt=.5))
        np.testing.assert_allclose(nominal.predict(target.prefixes), probabilities["recent"], atol=1e-12)
        for name, p in probabilities.items():
            y, loss = ev.outcomes(target, p, model.pi, config)
            metrics[name]["y"][indexes] = y
            metrics[name]["loss"][indexes] = loss
            metrics[name]["max_prob"][indexes] = p.max(1)
    np.testing.assert_equal(np.bincount(folds), np.full(5, 182))
    breakdown = {}
    masks = strata(full, support)
    for label, mask in masks.items():
        scores = {}
        for name, values in metrics.items():
            matrix = np.zeros((K, K), dtype=int)
            np.add.at(matrix, (full.labels[mask], values["y"][mask]), 1)
            scores[name] = {"nll": float(values["loss"][mask].mean()),
                            "macro_f1": float(ev.macro(matrix)), "accuracy": float(ev.accuracy(matrix)),
                            "mean_untilted_max_probability": float(values["max_prob"][mask].mean())}
        breakdown[label] = {"n": int(mask.sum()), "scores": scores}
    pairs = []
    for a, b, segment in (("recent", "base", "all"), ("global", "base", "all"),
                          ("recent", "global", "all"), ("recent", "equal", "all"),
                          ("recent", "last", "all"), ("older", "global", "prior_gt3")):
        delta = contrast(full, metrics[a]["loss"], metrics[b]["loss"], masks[segment], boot, folds)
        pairs.append({"method": a, "versus": b, "scope": segment, **delta})
    return {"alpha": alpha, "strata": breakdown, "contrasts": pairs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh output path")
    rows = load_split(args.cache, "train")
    boot = np.random.default_rng(711).multinomial(len(rows), np.full(len(rows), 1/len(rows)), 5000).astype(float)
    doc = {"scope": "Post-test exploratory five-fold CV on training dialogues only",
           "train_sha256": DIGESTS["train"], "dialogues": len(rows), "environment": run.environment(),
           "core_lf_sha256": run.frozen_files(), "script_lf_sha256": audit.digest(Path(__file__)),
           "diagnostic_lf_sha256": audit.digest(Path(__file__).with_name("STYLE_DIAGNOSTIC.md")),
           "experiments": []}
    for alpha in ALPHAS:
        result = investigate(rows, alpha, boot)
        doc["experiments"].append(result)
        print(alpha, {name: round(row["nll"], 5)
                      for name, row in result["strata"]["all"]["scores"].items()}, flush=True)
    run.dump(args.out, doc)


if __name__ == "__main__":
    main()
