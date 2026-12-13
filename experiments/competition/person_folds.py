"""Nested leave-person-out prediction, without access to any test labels.

Only question n-grams, question embeddings and fixed numerical blocks enter
the classifier. The test kernel has shape n_test x n_train, never n_test^2.
"""
from __future__ import annotations

from math import floor, sqrt
import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import expit

from local_support import check

FAMILIES = {
    "Qshort": "Q", "Qtext": "L", "Q": "LQ", "T": "T", "G": "G", "P": "P",
    "TG": "TG", "QT": "LQT", "QG": "LQG", "QP": "LQP", "QTG": "LQTG",
    "QTGP": "LQTGP", "QTGC": "LQTGC", "QTGM": "LQTGM", "QTGS": "LQTGS",
}
RISK = .10


def solve(kernel, y):
    """Logistic regression in dual coordinates with an unpenalized intercept.

    With K the train Gram matrix, optimum weights lie in the span of
    the observations and a = y - sigmoid(K a + b). Damped Newton steps
    solve this equation and 1^T a = 0. The resulting primal L2 penalty
    is ||w||^2/2, including when K is singular.
    """
    n = len(y)
    check(kernel.shape == (n, n) and set(y) == {0, 1} and np.isfinite(kernel).all(),
          "One class missing or invalid Gram matrix")
    a = np.zeros(n)
    b = float(np.log(y.mean() / (1 - y.mean())))

    def loss(a_, b_):
        z = kernel @ a_
        return np.logaddexp(0, z + b_).sum() - y @ (z + b_) + .5 * a_ @ z

    for _ in range(60):
        prob = expit(kernel @ a + b)
        r = y - prob - a
        if np.max(np.abs(r)) < 1e-9 and abs(a.sum()) < 1e-9:
            return a, b
        w = np.maximum(1e-12, prob * (1 - prob))
        matrix = np.ones((n + 1, n + 1))
        matrix[:-1, :-1] = kernel + np.diag(1 / w)
        matrix[-1, -1] = 0
        direction = np.linalg.solve(matrix, np.r_[r / w, -a.sum()])
        old = loss(a, b)
        step = 1.
        while step > 1e-10:
            candidate = a + step * direction[:-1], b + step * direction[-1]
            if loss(*candidate) <= old + 1e-11:
                a, b = candidate
                break
            step *= .5
        else:
            raise ArithmeticError("Logistic regression failed to descend")
    raise ArithmeticError("Logistic regression did not converge")


def count_kernel(train, target, column):
    # The lexicon is built strictly on this training fold. OOV grams still
    # count toward each target query's own norm, as for an explicit feature map.
    vocab = {}

    def encode(items, add):
        indptr, ix, weights = [0], [], []
        for item in items:
            counter = item.counts[column]
            norm = sqrt(sum(c * c for c in counter.values())) or 1.
            for token, cnt in counter.items():
                if add:
                    vocab.setdefault(token, len(vocab))
                if token in vocab:
                    ix.append(vocab[token])
                    weights.append(cnt / norm)
            indptr.append(len(ix))
        return csr_matrix((weights, ix, indptr), shape=(len(items), len(vocab)), dtype=float)

    a = encode(train, True)
    b = encode(target, False)
    return (a @ a.T).toarray(), (b @ a.T).toarray()


def kernels(train, test):
    q, t = [np.stack([row.question for row in part]) for part in (train, test)]
    word, char = [count_kernel(train, test, i) for i in (0, 1)]
    blocks = {"L": ((q @ q.T + word[0] + char[0]) / 3,
                    (t @ q.T + word[1] + char[1]) / 3)}
    for short, key in (("Q", "Q"), ("T", "T"), ("G", "G"), ("C", "C"),
                       ("P", "P"), ("M", "M"), ("S", "csls")):
        tr, te = [np.asarray([row.numeric[key] for row in part], dtype=float) for part in (train, test)]
        check(np.isfinite(tr).all() and np.isfinite(te).all(), "Invalid features")
        mu, sd = tr.mean(axis=0), tr.std(axis=0)

        def scale(a):
            z = np.divide(a - mu, sd, out=np.zeros_like(a), where=sd > 1e-12)
            return z.clip(-5, 5) / sqrt(tr.shape[1])

        x, y = scale(tr), scale(te)
        blocks[short] = x @ x.T, y @ x.T
    return blocks


def fit(train, target, train_labels):
    """Disjoint row dictionaries. Group membership is enforced by outer()."""
    check(train and target and train_labels.keys() == train.keys() and train.keys().isdisjoint(target),
          "Train/test overlap or non-training labels")
    tr, te = sorted(train), sorted(target)
    gram = kernels([train[i] for i in tr], [target[i] for i in te])
    labels = np.array([train_labels[i] for i in tr], dtype=float)
    scores = {}
    for name, features in FAMILIES.items():
        a, b = solve(sum(gram[x][0] for x in features), labels)
        scores[name] = expit(sum(gram[x][1] for x in features) @ a + b)
    return {k: {m: float(arr[i]) for m, arr in scores.items()} |
            {"raw_" + m: v for m, v in target[k].confidence.items()} for i, k in enumerate(te)}


def combine(groups):
    merged = {}
    for group in groups:
        check(group and group.keys().isdisjoint(merged), "Empty, duplicate or split group")
        merged.update(group)
    return merged


def calibrate(oof, train_labels):
    check(oof and oof.keys() == train_labels.keys(), "Incomplete inner cross-fit")
    pos = [scores for key, scores in oof.items() if train_labels[key] == 1]
    check(0 < len(pos) < len(oof), "Calibration requires both classes")
    return {name: sorted(row[name] for row in pos)[floor(RISK * len(pos))]
            for name in next(iter(oof.values()))}


def outer(train_groups, train_labels, target_groups):
    """Nested folds. Every target identity is absent from both levels of fitting."""
    check(train_groups.keys().isdisjoint(target_groups), "Person appears in train and test")
    train = combine(train_groups.values())
    target = combine(target_groups.values())
    check(train.keys() == train_labels.keys() and train.keys().isdisjoint(target), "Non-training label")
    estimates = {}
    for hold, test in train_groups.items():
        rest = combine(g for j, g in train_groups.items() if j != hold)
        estimates.update(fit(rest, test, {k: train_labels[k] for k in rest}))
    thresholds = calibrate(estimates, train_labels)
    return thresholds, fit(train, target, train_labels)
