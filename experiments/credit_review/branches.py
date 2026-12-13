"""Stress the carry of a compensated sum when competing budget paths change.

Only the local audit module and its reviewed target are loaded. At zero hazard,
full odds and wealth have independent closed-form multiplicative solutions.
"""
from __future__ import annotations

from fractions import Fraction as F
import json
from math import prod
from pathlib import Path
import runpy

audit = runpy.run_path(str(Path(__file__).with_name("review.py")))
Obs = audit["Obs"]
gain = F(.8)
BUDGET = 7


def ledger(sign, layout):
    disputed = [sign*x for x in (.125, 1., .25, .75, .875)]
    base = [Obs(x, x, x, .125) for x in (1, .5, -1, -.5) for _ in range(150)]
    indices = {"early": (0,)*5, "late": (600,)*5, "mixed": (0, 150, 300, 450, 600)}
    for i, v in reversed(list(zip(indices[layout], disputed))):
        base.insert(i, Obs(v, min(v, 0), max(v, 0), .25))
    return base


def odds(v):
    x = gain*F(v)
    return (1+x)/(1-x)


def reference(rows):
    # Comparator uses the product of odds ratios. The reference score at
    # k >= 5 is exactly zero at the nearer boundary, in both polarities.
    nominal = prod(odds(row.value) for row in rows)
    lo = sorted(odds(row.low)/odds(row.value) for row in rows)
    hi = sorted((odds(row.high)/odds(row.value) for row in rows), reverse=True)

    def wealth(d):
        nominal = prod((1+d*gain*F(o.value))/(1+gain*F(o.bias)) for o in rows)
        ratios = sorted((1+d*gain*F(o.low if d == 1 else o.high))/(1+d*gain*F(o.value))
                        for o in rows)
        return [audit["log_rational"](nominal*prod(ratios[:k])) for k in range(BUDGET+1)]

    negative, positive = wealth(-1), wealth(1)
    for k in range(BUDGET+1):
        a, z = nominal*prod(lo[:k]), nominal*prod(hi[:k])
        yield (a-1)/(a+1), (z-1)/(z+1), negative[k], positive[k]


def check():
    if not __debug__:
        raise RuntimeError("Run without -O")
    cases = unresolved = 0
    score_error = log_error = 0.
    for sign in (-1, 1):
        for layout in ("early", "late", "mixed"):
            rows = ledger(sign, layout)
            tested = audit["instance"](rows, h=0., g=float(gain), b=BUDGET)
            assert tested.steps == 605 and tested.first_unresolved() == 5
            for k, (lo, hi, neg, pos) in enumerate(reference(rows)):
                left, right = tested.bounds(k)
                minus, plus = tested.log_evidence(k)
                score_error = max(score_error, abs(left-float(lo)), abs(right-float(hi)))
                log_error = max(log_error, abs(minus-neg), abs(plus-pos))
                if k >= 5:
                    assert (lo if sign == 1 else hi) == 0
                    assert tested.direction(k) is None
                    unresolved += 1
                else:
                    assert tested.direction(k) == int(sign > 0)
                cases += 1
    assert cases == 48 and unresolved == 18
    assert score_error < 1e-12 and log_error < 1e-12
    digest = audit["sha256"](audit["SRC"].read_text(encoding="utf-8").encode()).hexdigest()
    return dict(target_sha256_lf=digest, ledgers=6, days_each=605, budget_checks=cases,
                exact_boundary_ties=unresolved, max_abs_score_error=score_error,
                max_abs_log_error=log_error)


if __name__ == "__main__":
    print(json.dumps(check(), indent=2, sort_keys=True))
