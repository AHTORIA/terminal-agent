"""Post-result proof check for the sampling-budget penalty under uniform order."""
from __future__ import annotations

from fractions import Fraction as F
from math import comb

import numpy as np

from sources import require


def symbolic(s):
    """Average excess loss, conditional on S. Uses finite-population moments."""
    mu = F(s, 24)
    return F(1432, 46575) * mu * (1-mu) + F(14, 2025) * (1-2*mu)**2


def enumeration(s):
    """Recover the conditional difference independently, in exact rational arithmetic."""
    total = F(0)
    for a in range(9):
        for b in range(9):
            c = s-a-b
            if 0 <= c <= 8:
                recent, history = F(b+1, 10), F(a+b+1, 18)
                difference = (recent-history) * (recent+history-F(c, 4))
                total += F(comb(8, a)*comb(8, b)*comb(8, c), comb(24, s))*difference
    return total


def check():
    numbers = [enumeration(s) for s in range(25)]
    require(all(value == symbolic(s) for s, value in enumerate(numbers)), "Identity failed")
    return {"checks_exact": len(numbers), "min": str(min(numbers)), "max": str(max(numbers)),
            "flat_half_flip": str(2*F(sum(comb(8, k) for k in range(4)), 256)**2)}


def verify_input(types, tables, result):
    """Check both permutation calculations against moments, independent of probability recursions."""
    verified = check()
    for name, matrix in tables.items():
        left, right = np.triu_indices(6, 1)
        p = matrix[:, :, left, right].transpose(0, 2, 1).astype(np.float64)
        mean = p.mean(axis=-1)
        second_independent = mean**2 + (p*(1-p)).sum(axis=-1) / 24**2
        # E[I(U<p_i)I(U<p_j)] = min(p_i,p_j). Count each possible minimum
        # in the ordered list of 24**2 terms, including the diagonal.
        second_shared = (np.sort(p, axis=-1) @ np.arange(47, 0, -2)) / 24**2
        for label, second in [("permuted", second_independent), ("shared_permuted", second_shared)]:
            average = (1432/46575)*(mean-second) + (14/2025)*(1-4*mean+4*second)
            values = [float(average[types == i].mean()) for i in range(8)]
            reference = result[name][label]["template_differences"]
            require(np.allclose(values, reference, atol=1e-12, rtol=0),
                    "Permutation control disagrees with finite-population moments")
    verified["moment_replications"] = len(tables) * 2 * 8
    return verified


if __name__ == "__main__":
    print(check())
