"""R04 score identities and counterexamples; no data, labels, generators, or learned models."""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from itertools import product
from pathlib import Path


def bounded(p, u, v, w):
    return max(0, min(p - u, p - v, p - u - v + w))


def decomposition(p, u, v, w):
    return max(0, p - u - v + w - max(0, w - min(u, v)))


def require(condition):
    if not condition:
        raise AssertionError("R04 identity failed")


def integer_grid():
    # Divide each tuple by ten to obtain the grid {0, 0.1, ..., 1}. Use integer arithmetic to avoid ties.
    counts = Counter()
    for p, u, v, w in product(range(11), repeat=4):
        counts["cases"] += 1
        c = bounded(p, u, v, w)
        d = p - u - v + w
        require(c == decomposition(p, u, v, w))
        require(c == max(0, p - max(u, v, u + v - w)))
        require((c != max(0, d)) == (d > 0 and w > min(u, v)))
        require(0 <= c <= p)
        counts["positive_second_difference"] += d > 0
        counts["positive_bonus"] += c > 0
        counts["different_from_positive_second_difference"] += c != max(0, d)
        counts["positive_bonus_despite_both_substitutes_at_least_as_good"] += c > 0 and w >= p
        counts["positive_bonus_despite_both_substitutes_strictly_better"] += c > 0 and w > p
        if w <= min(u, v):
            require(c == max(0, d))
    require(bounded(5, 2, 2, 9) == 3)
    return dict(counts)


def sigmoid(t):
    return 1 / (1 + math.exp(-t))


def additive_logit_grid():
    # Symmetric integer logit grid. Strictly positive single increments, no product feature.
    counts, worst = Counter(), 0.
    for temp in (0.5, 1., 2., 4.):
        for base, dx, dy in product(range(-6, 7), range(1, 5), range(1, 5)):
            logits = [base + dx + dy, base + dy, base + dx, base]
            require(bounded(*logits) == 0)
            p, u, v, w = [sigmoid(t / temp) for t in logits]
            direct = p - u - v + w
            x, a, b = [math.exp(t / temp) for t in (base, dx, dy)]
            formula = x * (a - 1) * (b - 1) * (1 - x*x*a*b) / (
                (1 + x) * (1 + x*a) * (1 + x*b) * (1 + x*a*b))
            worst = max(worst, abs(direct - formula))
            center = 2 * base + dx + dy
            require(abs(direct - formula) < 1e-12)
            require((bounded(p, u, v, w) > 1e-12) == (center < 0))
            require((abs(direct) <= 1e-12) == (center == 0))
            counts["cases"] += 1
            counts["positive_sigmoid_bonus"] += bounded(p, u, v, w) > 1e-12
            counts["zero_sigmoid_second_difference"] += center == 0
    return {**counts, "max_formula_error_under_1e-12": worst < 1e-12}


def report():
    additive = [-1, -2, -2, -3]
    return {"inputs": "finite grids only; no observed probabilities or subject data",
            "score_grid_tenths": integer_grid(), "additive_logits": additive_logit_grid(),
            "example_logits_p_u_v_w": additive,
            "example_sigmoid_bonuses": {str(t): round(bounded(*(sigmoid(x/t) for x in additive)), 10)
                                        for t in (0.5, 1., 2., 4.)}}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    payload = json.dumps(report(), indent=2, sort_keys=True) + "\n"
    if args.out:
        if args.out.exists():
            require(args.out.read_text(encoding="utf8") == payload)
        else:
            with args.out.open("x", encoding="utf8", newline="\n") as dst:
                dst.write(payload)
    print(payload, end="")
