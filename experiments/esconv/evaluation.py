"""Conversation-clustered statistical summaries and paired diagnostics."""
from __future__ import annotations

import numpy as np

from structural import K, Sample, decide, history


def ratios(num, den):
    return np.divide(num, den, out=np.zeros_like(num, dtype=float), where=np.asarray(den) > 0)


def class_f1(matrix):
    return ratios(2 * np.diagonal(matrix, axis1=-1, axis2=-2), matrix.sum(-1) + matrix.sum(-2))


def macro(matrix):
    return class_f1(matrix).mean(axis=-1)


def accuracy(matrix):
    return ratios(np.trace(matrix, axis1=-1, axis2=-2), matrix.sum(axis=(-1, -2)))


def interval(samples):
    return np.quantile(samples, [.025, .975]).tolist()


def confusion(sample: Sample, predicted):
    cubes = np.zeros((sample.dialogues, K, K), dtype=np.int64)
    np.add.at(cubes, (sample.group, sample.labels, predicted), 1)
    return cubes


def outcomes(sample, prob, pi, config, mask_loss=False):
    if (prob.shape != (len(sample.labels), K) or not np.isfinite(prob).all()
            or np.any(prob < 0) or not np.allclose(prob.sum(axis=1), 1, atol=1e-10)):
        raise ValueError("Invalid prediction matrix")
    predicted = decide(prob, pi, config.tilt)
    p_true = prob[np.arange(len(predicted)), sample.labels]
    losses = None if mask_loss else -np.log(np.maximum(1e-12, p_true))
    return predicted, losses


def scalar(sample, predicted, losses):
    matrix = confusion(sample, predicted).sum(0)
    return {"macro_f1": float(macro(matrix)), "accuracy": float(accuracy(matrix)),
            "nll": float(losses.mean()) if losses is not None else None}


def audit_vectors(sample, predicted, losses):
    cubes = confusion(sample, predicted)
    nll = None if losses is None else np.bincount(
        sample.group, weights=losses, minlength=sample.dialogues)
    return cubes, nll


def strata(sample):
    stage = np.asarray([history(p).stage for p in sample.prefixes])
    gap = np.asarray([history(p).gap for p in sample.prefixes])
    result = {"consecutive": gap == 0, "after_seeker": gap > 0}
    for i, label in enumerate(("0", "1", "2", "3-4", "5-8", "9-16", "17+")):
        result[f"earlier_{label}"] = stage == i
    return result


def describe(sample, predicted, losses, bootstrap):
    cubes, nll = audit_vectors(sample, predicted, losses)
    matrix = cubes.sum(0)
    matrix_boot = (bootstrap @ cubes.reshape(sample.dialogues, -1)).reshape(-1, K, K)
    n = cubes.sum(axis=(1, 2))
    stats = scalar(sample, predicted, losses)
    stats.update(
        labels_by_predicted=matrix.tolist(),
        predicted_counts=matrix.sum(0).tolist(),
        target_counts=matrix.sum(1).tolist(),
        f1_per_class=class_f1(matrix).tolist(),
        dialogue_mean_accuracy=float(np.mean(accuracy(cubes))),
        macro_f1_ci=interval(macro(matrix_boot)),
        accuracy_ci=interval(accuracy(matrix_boot)),
        nll_ci=None if nll is None else interval((bootstrap @ nll) / (bootstrap @ n)),
        clipped_true_probabilities=None if losses is None else int((losses == -np.log(1e-12)).sum()),
    )
    stats["subgroups"] = {}
    for name, mask in strata(sample).items():
        if not mask.any():
            continue
        hit = predicted[mask] == sample.labels[mask]
        submatrix = np.zeros((K, K), dtype=np.int64)
        np.add.at(submatrix, (sample.labels[mask], predicted[mask]), 1)
        stats["subgroups"][name] = {"n": int(mask.sum()), "correct": int(hit.sum()),
                                     "accuracy": float(hit.mean()), "macro_f1": float(macro(submatrix)),
                                     "support": submatrix.sum(1).tolist()}
    return stats


def weights(n: int):
    boot = np.random.default_rng(419).multinomial(n, np.full(n, 1/n), size=5000)
    swaps = np.random.default_rng(420).integers(0, 2, size=(10000, n))
    return boot.astype(float), swaps.astype(float)


def paired(method, other, bootstrap, swaps, metric):
    """Positive means a gain for method. Swap entire dialogues rather than individual labels."""
    a, b = method[0], other[0]
    n = a.sum(axis=(1, 2))
    if not np.array_equal(a.sum(2), b.sum(2)):
        raise ValueError("Mismatched target labels")
    if metric == "macro_f1":
        total_a, total_b = a.sum(0), b.sum(0)
        observed = macro(total_a) - macro(total_b)
        boot_a, boot_b = ((bootstrap @ x.reshape(len(a), -1)).reshape(-1, K, K) for x in (a, b))
        samples = macro(boot_a) - macro(boot_b)
        change = (swaps @ (a - b).reshape(len(a), -1)).reshape(-1, K, K)
        null = macro(total_a - change) - macro(total_b + change)
        threshold = .01
    elif metric == "nll_drop":
        loss = other[1] - method[1]
        observed = loss.sum()/n.sum()
        samples = (bootstrap @ loss) / (bootstrap @ n)
        null = ((1-2*swaps) @ loss) / n.sum()
        threshold = .01
    else:
        raise ValueError("Unknown primary metric")
    raw = (1 + int((np.abs(null) >= abs(observed) - 1e-12).sum())) / (1 + len(null))
    return {"metric": metric, "effect": float(observed), "ci": interval(samples),
            "p_two_sided": raw, "threshold": threshold}


def correct_family(rows):
    high = 0.0
    for rank, row in enumerate(sorted(rows, key=lambda r: r["p_two_sided"])):
        high = max(high, (len(rows) - rank) * row["p_two_sided"])
        row["p_holm"] = min(1.0, high)
        row["passes"] = bool(row["effect"] >= row["threshold"] and row["ci"][0] > 0
                             and row["p_holm"] <= .05)


def comparisons(sample, predictions, bootstrap, swaps, strongest):
    stats = {name: audit_vectors(sample, y, loss) for name, (y, loss) in predictions.items()}
    rows = []
    for other in dict.fromkeys(("markov1", strongest)):
        rows.append({"method": "prefix", "other": other,
                     **paired(stats["prefix"], stats[other], bootstrap, swaps, "macro_f1")})
    rows.append({"method": "with_style", "other": "without_style",
                 **paired(stats["with_style"], stats["without_style"], bootstrap, swaps, "nll_drop")})
    correct_family(rows)
    return rows
