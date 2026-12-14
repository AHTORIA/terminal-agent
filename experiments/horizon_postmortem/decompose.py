"""Post-release diagnostic only. Never import into a prediction process.

Exact empirical Bayes risk conditional on each observation fingerprint.
A singleton cell can be memorized for zero cost. This gives a finite-table
lower bound, emphatically not an out-of-sample performance target.
"""
from collections import Counter, defaultdict
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations_with_replacement
import json
from math import fsum, isclose
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
BASE = REPO / "results/r33"
REPORT = REPO / "results/r33-diagnostics/equivalence.json"
PIN = "896cc30ded267a8701569bd6ae0bd2c25dc4b76a1f2b7e5e6bb1aa379e5fb269"


def score(lo, hi, y):
    return hi - lo + 20 * max(0, lo - y, y - hi)


def empirical_risk(rows):
    """L1 lower and upper tail derivatives vanish at 5% and 95% quantiles."""
    mass = sum(w for y, w in rows)
    points = sorted({y for y, w in rows})
    assert mass > 0 and all(w > 0 for y, w in rows)

    def q(n):
        return next(z for z in points if 20 * sum(w for y, w in rows if y <= z) >= n * mass)
    lo, hi = q(1), q(19)
    objective = lambda a, b: sum(w * score(a, b, y) for y, w in rows)
    value = objective(lo, hi)
    # Support enumeration also checks ties, cells with unequal weight and gaps.
    assert value == min(objective(a, b) for a, b in combinations_with_replacement(points, 2))
    return value, hi - lo


def diagnostics(raw, expected):
    rows = [x for x in raw if x["valid"]]
    n = Counter((x["cluster"], x["budget"]) for x in rows)
    clusters = set(k for k, b in n)
    budgets = set(b for k, b in n)
    assert (len(rows), len(clusters), len(budgets), len(n)) == (2496, 320, 3, 960)
    groups = defaultdict(list)
    for x in rows:
        w = F(1, len(n) * n[x["cluster"], x["budget"]])
        groups[x["obs_sha256"]].append((x, w))
    blocks = {"multi": [], "single": []}
    optimum = span = F(0)
    keys = set()
    for key, cell in groups.items():
        weighted = [(F(x["delta"]), w) for x, w in cell]
        ys = sorted(set(y for y, w in weighted))
        if len(ys) > 1:
            blocks["multi"].extend(cell)
            keys.add(key)
        else:
            blocks["single"].extend(cell)
        val, width = empirical_risk(weighted)
        optimum += val
        span += (ys[-1] - ys[0]) * sum(w for _, w in weighted)
        assert width == ys[-1] - ys[0]
        for name in expected:
            assert len({tuple(x["predictions"][name][k] for k in ("lo", "hi")) for x, w in cell}) == 1
    mass = {k: sum(w for x, w in pairs) for k, pairs in blocks.items()}
    assert len(keys) == 280 and sum(mass.values()) == 1 and span == optimum
    result = {"scope": "post-release, finite primary table, not a prospective risk",
              "distinct_fingerprints": len(groups), "incompatible_truth_cells": len(keys),
              "oracle": {"interval_score": float(optimum), "exact": str(optimum)},
              "mass": {k: float(v) for k, v in mass.items()}, "methods": {}}
    for name, ref in expected.items():
        parts = {}
        for label, pairs in blocks.items():
            widths, penalties, missing = [], [], []
            for x, w in pairs:
                pred = x["predictions"][name]
                lo, hi, y = pred["lo"], pred["hi"], x["delta"]
                widths.append(w * (hi - lo))
                penalties.append(w * 20 * max(0., lo - y, y - hi))
                missing.append(float(w) * (not lo <= y <= hi))
            cost = fsum(widths + penalties)
            oracle = float(optimum) if label == "multi" else 0.
            assert cost >= oracle - 1e-12
            parts[label] = {"width_contribution": fsum(widths), "penalty_contribution": fsum(penalties),
                            "excess_contribution": cost - oracle, "score_contribution": cost,
                            "conditional_coverage": 1 - fsum(missing) / float(mass[label])}
        assert isclose(fsum(m["score_contribution"] for m in parts.values()),
                       ref["average"]["interval_score"], abs_tol=1e-12)
        result["methods"][name] = parts
    return result


if __name__ == "__main__":
    pred = json.loads((BASE / "predictions.json").read_bytes())
    digest = sha256(json.dumps(pred, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if digest != PIN:
        raise ValueError("Unexpected raw records")
    ref = json.loads((BASE / "analysis.json").read_bytes())["primary"]["methods"]
    out = diagnostics(pred, ref)
    artifact = json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if REPORT.exists():
        if REPORT.read_text(encoding="utf-8") != artifact:
            raise ValueError("Archived diagnostic mismatch")
    else:
        REPORT.parent.mkdir(exist_ok=True)
        REPORT.write_text(artifact, encoding="utf-8", newline="\n")
    print(out["oracle"], out["mass"], out["distinct_fingerprints"])
    print("Unregistered postmortem agrees with every primary score.")
