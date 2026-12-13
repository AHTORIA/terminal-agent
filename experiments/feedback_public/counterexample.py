"""Exact and numerical non-identification witnesses. No data or model calls."""
from fractions import Fraction as F

import numpy as np


def single_case():
    """Fixed displayed pair, base odds 2 and 1/2. Change only the common odds multiplier."""
    out = []
    for factor in (F(1, 4), F(4)):
        odds_left, odds_right = 2 * factor, factor / 2
        left = odds_left / (1 + odds_left)
        right = odds_right / (1 + odds_right)
        mixed = left * (1 - right) + (1 - left) * right
        out.append({
            "odds_multiplier": str(factor),
            "left_positive": str(left),
            "right_positive": str(right),
            "mean_positive": str((left + right) / 2),
            "both_positive": str(left * right),
            "both_negative": str((1 - left) * (1 - right)),
            "mixed": str(mixed),
            "left_given_mixed": str(left * (1 - right) / mixed),
        })
    return out


def paired_worlds(p):
    """Independent Bernoulli signs conditional on a specified pair, not observations.

    A and B have odds t*r and t/r, where r=sqrt(p/(1-p)). Conditional on
    exactly one positive the odds of A are r^2, independently of t.
    """
    if not np.all((0 < p) & (p < 1)):
        raise ValueError("An interior conditional probability is required")
    root_odds = np.sqrt(p / (1 - p))
    worlds = []
    for t in (0.25, 4.0):
        a = t * root_odds / (1 + t * root_odds)
        b = t / (root_odds + t)
        mixed = a * (1 - b) + (1 - a) * b
        reconstructed = a * (1 - b) / mixed
        worlds.append((a, b, mixed, reconstructed))
    return worlds


def witness(table):
    i, j = np.triu_indices(6, 1)
    p = table[..., i, j]
    cold, warm = paired_worlds(p)
    errors = [float(np.max(np.abs(row[3] - p))) for row in (cold, warm)]
    if max(errors) > 1e-12:
        raise ArithmeticError("Conditional probability reconstruction failed")
    return {
        "hypothetical_only": True,
        "pairs": int(p.size),
        "max_abs_error": max(errors),
        "mean_positive_two_constructions": [
            round(float(((a + b) / 2).mean()), 9) for a, b, _, _ in (cold, warm)
        ],
    }


if __name__ == "__main__":
    import json
    print(json.dumps(single_case(), indent=2))
