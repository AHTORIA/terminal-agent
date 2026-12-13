"""Finite R24 source-time audit. No world implementation, data, or model imports.

Run from the repository root with python -B -m experiments.consent_lit.audit_prefix
"""
from __future__ import annotations

from collections import Counter
from fractions import Fraction as F
from itertools import product
import json
from math import comb
from pathlib import Path
import sys

from .prefix import Prefix

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples/emotional-companion/core"))
from source_flow import Exposure, Flow, Reaction


BOUND = F("80.000000001")
GOOD, BAD, OPEN = F(8, 5), F(2, 5), F(4, 5)


def strict_example():
    """Two ambiguous messages. The adversary cannot spend either message twice."""
    flow = Flow()
    early = Prefix()
    closed = Prefix(include_pending=False)
    current, earliest, later = [], [], []
    for i in range(16):
        move = Exposure(i, 0, 1, .5 if i < 11 else 1., i < 11)
        obs = []
        if i < 9:
            obs = [Reaction(True, (i,))]
        if i == 10:
            obs = [Reaction(False, (10,)), Reaction(True, (9, 10)), Reaction(True, (9, 10))]
        current.append(flow.advance(move, obs).lower[1])
        earliest.append(early.advance(move, obs)[1])
        later.append(closed.advance(move, obs)[1])
        assert early.states == closed.states == flow.snapshot.states
    paths = []
    for assignment in product((9, 10), repeat=2):
        k = assignment.count(10)
        tenth = GOOD ** 9 * (GOOD if k < 2 else 1)
        eleventh = tenth * (1 + F(3, 5) * F(k - 1, 1 + k))
        paths.append((GOOD ** 9, tenth, eleventh))
    common_peak = max(min(v) for v in zip(*paths))
    worst_peak = min(max(v) for v in paths)
    assert max(current) < common_peak < BOUND < worst_peak
    assert earliest.index(True) + 1 == 15 and later.index(True) + 1 == 16
    return dict(flow_max=max(current), max_complete_lower=float(common_peak),
                min_complete_peak=float(worst_peak), prefix_day=15, closed_prefix_day=16,
                peak_states=early.peak, feasible_assignments=len(paths))


def analytic_counts(n):
    """Exact first-crossing counts by number of favorable source outcomes.

    Consider n consecutive authorized p=1/2 actions, one truthful response on
    the following day, then five further nonrandomized actions. Sign * (2A-1)
    is +/-1. At every observation time the latest five sources remain open.
    """
    # State = (favorable count, recent five indicators, old ever, prefix ever).
    states = Counter({(0, 0, False, False): 1})
    for t in range(1, n + 1):
        nxt = Counter()
        for (k, mask, old, peak), multiplicity in states.items():
            for plus in (0, 1):
                new = k + plus
                pending = ((mask << 1) | plus) & 31
                p = pending.bit_count()
                endpoint = GOOD**new * BAD**(t-new)
                observed = GOOD**(new-p) * OPEN**p * BAD**(t-new)
                nxt[new, pending, old or observed > BOUND, peak or endpoint > BOUND] += multiplicity
        states = nxt
    table = Counter()
    for (k, _, old, peak), multiplicity in states.items():
        # Closing any residual positive can only increase the full-prefix
        # lower bound. Residual negatives already have their final factor.
        old |= GOOD**k * BAD**(n-k) > BOUND
        assert not old or peak
        table[k, old, peak] += multiplicity
    assert sum(table.values()) == 2**n
    for k in range(n + 1):
        assert sum(v for (j, _, _), v in table.items() if j == k) == comb(n, k)
    return table


def rates(n):
    counts = analytic_counts(n)
    result = []
    for q in (F(1, 2), F(13, 20), F(4, 5), F(9, 10)):
        base = prefix = F(0)
        for (k, crossed, ever), ways in counts.items():
            mass = ways * q**k * (1-q)**(n-k)
            base += mass * crossed
            prefix += mass * ever
        if n == 12:
            assert base == q**12 and prefix == q**10
        if q == F(1, 2):
            assert base <= prefix <= 1 / BOUND
        result.append(dict(n=n, q=float(q), flow=float(base), prefix=float(prefix),
                           gain=float(prefix - base)))
    return result


def run():
    return dict(scope="mathematical examples only, positive historical alarm in one context",
                threshold=str(BOUND), strict=strict_example(), rates=rates(12) + rates(24))


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
