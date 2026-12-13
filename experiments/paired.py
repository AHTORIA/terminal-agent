"""Paired uncertainty. Resample independent groups, never count reruns as new users."""
from __future__ import annotations

from collections import Counter
import math
import numpy as np


def paired(a, b, groups, *, seed=20261213, draws=10_000):
    """Delta = a-b, ratio-of-sums (micro) and unweighted block (macro) targets.

    The sign test on individual rows is descriptive if there is within-group dependence.
    The percentile interval makes no claim about population representativeness.
    """
    if not len(a) or len(a) != len(b) or len(a) != len(groups):
        raise ValueError("Expected nonempty aligned observations")
    av, bv = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    diff = av - bv
    if diff.ndim != 1 or not np.isfinite(diff).all():
        raise ValueError("Expected 1-D finite outcomes")
    index = {g: i for i, g in enumerate(dict.fromkeys(groups))}
    ids = np.array([index[g] for g in groups])
    sizes = np.bincount(ids)
    gsum = np.bincount(ids, diff)
    means = gsum / sizes
    count = len(sizes)
    rng = np.random.default_rng(seed)
    sims, macros = [], []
    for start in range(0, draws, 512):
        sample = rng.integers(0, count, size=(min(512, draws - start), count))
        sims.append(gsum[sample].sum(axis=1) / sizes[sample].sum(axis=1))
        macros.append(means[sample].mean(axis=1))

    def interval(values):
        return np.quantile(np.concatenate(values), [.025, .975]).tolist() if count > 1 else None

    def sign(d):
        w = int((d > 0).sum())
        l = int((d < 0).sum())
        n = w + l
        # Exact conditional tail given the number of discordant cases.
        if n > 1200:
            from scipy.stats import binomtest
            p = float(binomtest(w, n).pvalue)
        else:
            p = min(1.0, (2 * sum(math.comb(n, i) for i in range(min(w, l) + 1))) / (1 << n))
        return dict(wins=w, losses=l, ties=len(d) - n, p_two_sided=p)

    return dict(n=len(diff), blocks=count, draws=draws, seed=seed, delta=float(diff.mean()),
                ci95=interval(sims), block_delta=float(means.mean()), block_ci95=interval(macros),
                row_sign=sign(diff), block_sign=sign(gsum))
