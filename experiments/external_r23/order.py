"""Exact order controls for the fixed-pair TutorDuel diagnostic, not the official score."""
from __future__ import annotations

from functools import lru_cache
from math import comb

import numpy as np
from sources import require

EVENTS = ("flip", "fisher_alarm")
POLICIES = ("constant", "early", "all", "recent", "on_flip", "on_alarm", "model_average")
KEYS = EVENTS + POLICIES


def mass(w):
    require(np.isfinite(w).all() and (w >= 0).all() and
            np.allclose(w.sum(axis=-1), 1., rtol=0, atol=5e-13), "Probability mass lost")


def poisson_binomial(p):
    """Independent Bernoulli sum, parallel over the first axis."""
    rows, total = p.shape
    out = np.zeros((rows, total + 1))
    out[:, 0] = 1.
    for k in range(total):
        q = p[:, k, None]
        out[:, 1:k+2] = out[:, 1:k+2] * (1. - q) + out[:, :k+1] * q
        out[:, 0] *= 1. - p[:, k]
    mass(out)
    return out


def fisher_numerator(a, b, n):
    """Return an exact two-sided hypergeometric p value as integers."""
    s = a + b
    observed = comb(n, a) * comb(n, b)
    values = [comb(n, x) * comb(n, s-x)
              for x in range(max(s-n, 0), min(s, n) + 1)]
    return sum(v for v in values if v <= observed), comb(2*n, s)


def cell(a, b, n):
    """All inputs are past counts. Marginal likelihood ratio includes the beta constants."""
    flip = (2*a - n) * (2*b - n) < 0
    num, den = fisher_numerator(a, b, n)
    alarm = 20 * num <= den
    early, recent, history = (a+1)/(n+2), (b+1)/(n+2), (a+b+1)/(2*n+2)
    # Beta(k+1,n-k+1) = 1 / [(n+1) choose(n,k)].
    split = (2*n+1)*comb(2*n, a+b)
    same = (n+1)**2*comb(n, a)*comb(n, b)
    w = split / (split + same)
    return np.array([flip, alarm, 0.5, early, history, recent,
                     recent if flip else history, recent if alarm else history,
                     w*recent + (1-w)*history], dtype=float)


def losses(rules, future_mean):
    q = rules[..., len(EVENTS):]
    p = future_mean[..., None]
    return np.concatenate([rules[..., :len(EVENTS)], q*q + (1-2*q)*p], axis=-1)


@lru_cache(maxsize=None)
def kernels(n):
    """Average over a uniform permutation conditional on S total successes."""
    cells = np.array([[cell(a, b, n) for b in range(n+1)] for a in range(n+1)])
    conditional = np.zeros((3*n+1, len(KEYS)))
    counts = np.zeros(3*n+1)
    for a, b, c in np.ndindex((n+1,)*3):
        s = a + b + c
        probability = comb(n, a) * comb(n, b) * comb(n, c) / comb(3*n, s)
        conditional[s] += probability * losses(cells[a, b], np.asarray(c/n))
        counts[s] += probability
    require(np.allclose(counts, 1., atol=5e-14, rtol=0), "Bad permutation kernel")
    cells.setflags(write=False)
    conditional.setflags(write=False)
    return cells, conditional


def independent(p, n, rules):
    """Integrate the past counts before evaluating any future outcome."""
    pa = poisson_binomial(p[:, :n])
    pb = poisson_binomial(p[:, n:2*n])
    w = (pa[:, :, None] * pb[:, None, :]).reshape(len(p), -1)
    mass(w)
    policy = rules.reshape(-1, len(KEYS))
    pairs = w @ policy
    q = policy[:, len(EVENTS):]
    r = p[:, 2*n:].mean(axis=-1, keepdims=True)
    pairs[:, len(EVENTS):] = (w @ (q*q)) + (1. - 2.*pairs[:, len(EVENTS):])*r
    return pairs


def shared(p, n, rules, null):
    """Integrate one shared uniform threshold per sequence, including future choices."""
    boundaries = np.sort(p, axis=1)
    upper = np.column_stack([boundaries, np.ones(len(p))])
    weight = np.diff(upper, axis=1, prepend=0.)
    mass(weight)
    # Intervals ending at u have success iff p >= u except on measure-zero endpoints.
    hits = (p[:, None, :] >= upper[:, :, None]).reshape(len(p), 3*n+1, 3, n)
    a, b, c = hits.sum(axis=-1).transpose(2, 0, 1)
    value = losses(rules[a, b], c / n)
    ordered = (weight[..., None] * value).sum(axis=1)
    # The sorted threshold interval k gives 3n-k successes wherever mass is positive.
    return ordered, weight[:, ::-1] @ null


def risks(p, n=8):
    p = np.asarray(p, dtype=float)
    require(p.ndim == 2 and n > 0 and p.shape[1] == 3*n and len(p) > 0
            and np.isfinite(p).all() and np.all((p >= 0) & (p <= 1)),
            "Expected finite probabilities in three equal blocks")
    rules, null = kernels(n)
    shared_ord, shared_rand = shared(p, n, rules, null)
    cases = {
        "order": independent(p, n, rules),
        "permuted": poisson_binomial(p) @ null,
        "stationary": independent(np.broadcast_to(p.mean(axis=1, keepdims=True), p.shape),
                                  n, rules),
        "shared": shared_ord,
        "shared_permuted": shared_rand,
    }
    require(all(np.isfinite(x).all() and x.min() >= -1e-12 and x.max() <= 1+1e-12
                for x in cases.values()), "Risk out of bounds")
    return cases


def record(values):
    row = dict(zip(KEYS, values.tolist(), strict=True))
    row["recent_minus_all"] = row["recent"] - row["all"]
    return row


def summarize(rows, types):
    averaged = rows.reshape(len(types), 15, len(KEYS)).mean(axis=1)
    templates = np.array([averaged[types == i].mean(axis=0) for i in range(8)])
    return {"template": record(templates.mean(axis=0)), "arrival": record(averaged.mean(axis=0)),
            "template_differences": (templates[:, KEYS.index("recent")] -
                                     templates[:, KEYS.index("all")]).tolist()}


def analyze(types, tables):
    require(types.shape == (300,) and set(types) == set(range(8)) and set(tables) == {"L", "J"},
            "Unexpected development roster")
    result = {"arrivals": len(types), "templates": 8, "pairs_per_arrival": 15,
              "block_length": 8}
    for judge, matrix in tables.items():
        require(matrix.shape == (300, 24, 6, 6), "Bad array shape")
        left, right = np.triu_indices(6, 1)
        p = matrix[:, :, left, right].transpose(0, 2, 1).reshape(-1, 24)
        result[judge] = {name: summarize(values, types)
                         for name, values in risks(p).items()}
    return result
