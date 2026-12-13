"""R04 prediction only. Never sees gold labels, raw beneficiary IDs, or answer text."""
from __future__ import annotations

from collections import defaultdict
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples/emotional-companion"))
from core.coalitions import Factorial, select

WIDTH = 20
K = 5


def agenda(shortlist, sessions, speakers, lengths):
    top = list(shortlist[:WIDTH])
    n = len(sessions)
    if any(i < 0 or i >= n for i in top) or len(set(top)) != len(top) or not top:
        raise ValueError("Invalid shortlist")
    if len(speakers) != n or len(lengths) != n:
        raise ValueError("Mismatched histories")
    edges = {i for x in top for i in (x - 1, x)
             if 0 <= i < n - 1 and sessions[i] == sessions[i + 1]}
    unary = set(top).union(edges, {i + 1 for i in edges})
    reserve = defaultdict(list)
    for j in range(n):
        if j not in unary:
            reserve[speakers[j]].append(j)
    swaps = []
    for i in sorted(edges):
        picks = []
        for endpoint in (i, i + 1):
            choices = (j for j in reserve[speakers[endpoint]]
                       if j not in picks and (j < i - 1 or j > i + 2))
            nearest = min(choices, key=lambda j: (abs(lengths[j] - lengths[endpoint]), j), default=None)
            if nearest is None:
                break
            picks.append(nearest)
        if len(picks) == 2:
            swaps.append([i, *picks])
    return {"top": top, "unary": sorted(unary), "edges": sorted(edges), "swaps": swaps}


def build_requests(plan, texts):
    # A fixed joiner is shared across the four conditions. Shuffled evidence is never an answer context.
    pair = lambda i, j: texts[i] + "\n" + texts[j]
    return ([""] + [texts[i] for i in plan["unary"]] + [pair(i, i + 1) for i in plan["edges"]]
            + [s for i, a, b in plan["swaps"] for s in (pair(a, i + 1), pair(i, b), pair(a, b))])


def sigmoid(z):
    return 1 / (1 + math.exp(-max(-40., min(40., z))))


def unpack(plan, temperature):
    scores = iter(sigmoid(x / temperature) for x in plan["logits"])
    empty = next(scores)
    singles = {i: next(scores) for i in plan["unary"]}
    joints = {i: next(scores) for i in plan["edges"]}
    controls = {i: Factorial(joints[i], next(scores), next(scores), next(scores)) for i, _, _ in plan["swaps"]}
    if next(scores, None) is not None:
        raise ValueError("Extra scores")
    return empty, singles, joints, controls


def predict(plan):
    empty, singles, joints, controls = unpack(plan, 1.)
    def rank(subset):
        return sorted(subset, key=lambda i: (-singles[i], i))

    def choose(bonus):
        return rank(select(singles, bonus, K))

    def spread(rows):
        hits = []
        for row in rows:
            for i in row:
                if i not in hits:
                    hits.append(i)
                if len(hits) == K:
                    return hits
        return hits

    initial = rank(plan["top"])
    direct = rank(singles)
    neighbor = [[i] + ([i - 1] if i - 1 in joints else []) + ([i + 1] if i in joints else [])
                for i in initial]
    pair_order = [[i, i + 1] for i in sorted(joints, key=lambda i: (-joints[i], i))]
    propagate = {i: max(w, joints.get(i - 1, 0.), joints.get(i, 0.)) for i, w in singles.items()}
    base = {i: v.bonus() for i, v in controls.items()}
    alt_empty, alt_singles, _, alt_controls = unpack(plan, 2.)
    result = {
        "rrf": plan["top"][:K],
        "ce": initial[:K],
        "expanded": direct[:K],
        "neighbor": spread(neighbor),
        "pair-first": spread(pair_order + [[i] for i in direct]),
        "max-window": sorted(singles, key=lambda i: (-propagate[i], -singles[i], i))[:K],
        "joint-tiles": choose({i: max(0., v - singles[i] - singles[i + 1]) for i, v in joints.items()}),
        "empty-difference": choose({i: max(0., v - singles[i] - singles[i + 1] + empty) for i, v in joints.items()}),
        "interaction": choose({i: max(0., v.interaction) for i, v in controls.items()}),
        "two-sided": choose({i: max(0., min(v.observed - v.left_replaced, v.observed - v.right_replaced))
                             for i, v in controls.items()}),
        "bounded": choose(base),
        "half": choose({i: v / 2 for i, v in base.items()}),
        "double": choose({i: v * 2 for i, v in base.items()}),
        "temperature2": rank(select(alt_singles, {i: v.bonus() for i, v in alt_controls.items()}, K)),
    }
    for name, hits in result.items():
        if len(set(hits)) != min(K, len(plan["top"])) or len(hits) != len(set(hits)) or not set(hits) <= singles.keys():
            raise ValueError(f"Bad selection budget: {name}")
    return result
