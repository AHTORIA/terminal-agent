"""Independent R31 checks. Only hand fixtures and optional public development diagnostics."""
from __future__ import annotations

import argparse
from collections import defaultdict
from fractions import Fraction
from itertools import product
import json
from math import comb
import os
from pathlib import Path
import sys

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np

from experiments.partial_feedback import frontier, envelope
from experiments.partial_feedback.methods import METHODS


def check(ok, message):
    if not ok:
        raise AssertionError(message)


def fixture(n, *, known=(), drift=0., low=.25, high=.75):
    return dict(query=n, max_delay=5, drift=drift, r_min=low, r_max=high,
                days=[dict(day=i, authorized=True, p=.5, action=i % 2, can_verify=True,
                           q=.125 if known else 0., verified=int(i % 2) if i in known else None)
                      for i in range(n)], reports=[])


def indistinguishable():
    """Static, zero-audit, true singleton linkage with exactly dyadic probabilities.

    The five-point certificate applies only to this submodel, not to an
    average over any benchmark distribution. The mixture witnesses sharpness
    if external randomization independent of the data is allowed.
    """
    low, high = Fraction(1, 8), Fraction(7, 8)
    arms = [(low, high, low), (Fraction(1, 2), Fraction(7, 32), Fraction(7, 32)),
            (high, low, high)]
    for u, yes_rate, no_rate in arms:
        check(low <= yes_rate <= high and low <= no_rate <= high, "Invalid reporting law")
        check(u * yes_rate == (1-u)*no_rate == Fraction(7, 64), "World is distinguishable")
    grid = sorted({b[0]-a[0] for a,b in product(arms, repeat=2)})
    step = Fraction(3, 8)
    check(grid == [j*step for j in range(-2, 3)], "Wrong target grid")
    required = Fraction(9, 10)
    bound = (required*len(grid)-1)*step
    mixture = [(0,4,16),(0,0,1),(4,4,1),(0,3,1),(1,4,1)]
    check(sum(w for _,_,w in mixture) == 20, "Mixture mass")
    for i in range(len(grid)):
        check(sum(Fraction(w,20) for a,b,w in mixture if a<=i<=b) == required,
              "Five-point coverage")
    check(sum(Fraction(w,20)*(grid[b]-grid[a]) for a,b,w in mixture)==bound,
          "Mixture width")
    return dict(targets=list(map(float,grid)), width_lower=float(bound),
                worst_interval_score_lower=float(grid[-1]-grid[0]))


def edge_failure():
    """A valid conditional design with nonzero probability of an empty confidence set."""
    o = fixture(256, low=.5, high=.5)
    k = next(k for k in range(253)
             if 20 * sum(comb(252, x) for x in range(k, 253)) < 2**252)
    outputs = []
    for count in (k-1, k):
        o["reports"] = [dict(day=i+5, sources=[i], y=i % 2, hint=i) for i in range(count)]
        outputs.append(METHODS["capacity"](o))
    check(outputs[0].get("hi") == 1 and outputs[1].get("failed"), "Empty-set boundary")
    return dict(first_failure=k, probability=sum(comb(252,x) for x in range(k,253))/2**252,
                last_lo=outputs[0]["lo"])


def tiny_rates():
    """Small binary fractions are allowed by the public interface.

    Preserve the arithmetic of the first implementation so that a fix is
    independently checkable without retaining or importing any old source.
    """
    out = []
    for exponent in (62, 70, 80, 800, 1074):
        r = 2. ** (-exponent)
        o = fixture(256, known=[255], low=r, high=r)
        for day in o["days"]:
            day["can_verify"] = day["day"] == 255
            day["q"] = .375 if day["can_verify"] else 0.
        n0 = 126*r
        legacy = (Fraction(1.) / Fraction(n0)).limit_denominator(10000)
        case = dict(exponent=exponent, old_grid_overflow=126*legacy.numerator > 2**63-1,
                    old_variance_underflow=n0*n0==0)
        for label in ("original","mirrored"):
            if label=="mirrored":
                for d in o["days"]:
                    d["action"] ^= 1
                    if d["verified"] is not None:
                        d["verified"] ^= 1
            design = frontier.choose(o, "positive")
            case[label] = design.weights
            check(all(len(a)*w <= 2**63-1 for a,w in zip(design.arms,design.weights)),
                  "Support exceeds signed 64-bit capacity")
            check(not METHODS["capacity"](o).get("failed"), "Tiny-rate case failed")
        out.append(case)
    return out


def matching():
    """Enumerate all compatible injective assignments independently of the solver."""
    o = fixture(8, known=[2, 5])
    gaps = dict(relaxed=0, blind=0)
    checked = 0
    for style in ("positive", "signed"):
        d = frontier.choose(o, style)
        for y0, y1, sign in product((0,1), (0,1), (1,-1)):
            def contribution(t, y):
                a = t % 2
                good = (a == y) == (sign == 1)
                return d.weights[a] * (1 if good else -int(style == "signed"))

            def offers(required):
                other = [j for j in range(5) if j != required]
                for flags in product((0,1), repeat=4):
                    yield sorted([required] + [i for i,b in zip(other,flags) if b])

            for first, second in product(offers(0), offers(1)):
                o["reports"] = [dict(day=5, y=y, sources=c, hint=c[-1])
                                for y,c in ((y0,first),(y1,second))]
                fixed = contribution(2,0) + contribution(5,1)
                legal = []
                for i,j in product(first,second):
                    if i==j or (i==2 and y0!=0) or (j==2 and y1!=0):
                        continue
                    # Day 4 may explain a report, but the window is still open.
                    legal.append(fixed + sum(contribution(k,y) for k,y in ((i,y0),(j,y1)) if k in (0,1,3)))
                score = frontier.lower_score(o, d, sign)
                check(score == min(legal), "Solver and exhaustive assignments disagree")
                for variant in gaps:
                    relaxed = frontier.lower_score(o, d, sign, variant)
                    check(relaxed <= score, "A relaxation increased the score")
                    gaps[variant] += int(relaxed < score)
                checked += 1
    return dict(cases=checked, strict_gaps=gaps)


def _corner(obs):
    """Audit grid with the full error allowance, to distinguish grid loss from alpha loss."""
    ends = []
    for direction in (1, -1):
        table, s = envelope._audit(obs, direction, 128)
        result, failed = frontier.invert(table, s, .05)
        if failed:
            return dict(failed=True)
        ends.append(result)
    return dict(lo=ends[0], hi=-ends[1], estimate=(ends[0]-ends[1])/2)


def _record(obs, u0, u1, slopes, reporting):
    """Exact conditional law of visible source outcomes for singleton linkage.

    Verified-source reports integrate out of the score, as do right-censored
    unverified sources. A closed, unverified source contributes None, 0 or 1.
    """
    T = obs["query"]
    v = Fraction(obs["drift"])
    for d in obs["days"]:
        a, i = d["action"], d["day"]
        p = max(0, min(1, (u0,u1)[a] + slopes[a]*v*(T-i)))
        if d["verified"] is not None:
            yield i, True, ((0,1-p),(1,p))
        elif i <= T-obs["max_delay"]:
            def rate(y):
                high = (a == y) == reporting
                return Fraction(obs["r_max"] if high else obs["r_min"])
            z, one = (1-p)*rate(0), p*rate(1)
            yield i, False, ((None,1-z-one),(0,z),(1,one))


def finite():
    """Enumerate exact small-window probabilities and call the production estimator per outcome."""
    outcomes, max_error, max_failure = 0, Fraction(), Fraction()
    # Query=8 is for arithmetic checking, not for reporting development performance.
    for mask in ([], [0,2,4,7]):
        for drift in (0., 1/16):
            o = fixture(8, known=mask, drift=drift)
            schedules = list(product((Fraction(0),Fraction(1,2),Fraction(1)), repeat=2))
            predictions = {}
            for u0,u1 in schedules:
                for s,t,r in product((-1,1), (-1,1), (False,True)):
                    events = list(_record(o, u0, u1, (s,t), r))
                    expected = u1-u0
                    total = bad = failed = Fraction()
                    for history in product(*(v for _,_,v in events)):
                        prob = Fraction(1)
                        for _, p in history:
                            prob *= p
                        total += prob
                        if not prob:
                            continue
                        values = tuple(y for y,_ in history)
                        if values not in predictions:
                            o["reports"] = []
                            for (i,audit,_), value in zip(events, values):
                                if audit:
                                    o["days"][i]["verified"] = value
                                elif value is not None:
                                    o["reports"].append(dict(day=i+5,sources=[i],hint=i,y=value))
                            predictions[values] = METHODS["capacity"](o)
                            outcomes += 1
                        bound = predictions[values]
                        if bound.get("failed"):
                            bad += prob
                            failed += prob
                        elif not bound["lo"] <= expected <= bound["hi"]:
                            bad += prob
                    check(total==1 and bad<=Fraction(1,10), "Coverage including all failures")
                    max_error, max_failure = max(bad,max_error), max(failed,max_failure)
    return dict(schedules=2*2*9*8, distinct_outcome_runs=outcomes,
                max_miss_or_fail=float(max_error), max_failure=float(max_failure))


def development():
    from benchmarks.observability.api import evaluate, score
    methods = {k: METHODS[k] for k in ("vexact","capacity","relaxed","no_sign","switch")}
    rows = evaluate("dev", {**methods, "corner": _corner})
    out = {}
    for budget in (0., .125, .375):
        clusters = defaultdict(list)
        for row in rows:
            if not row["valid"] or row["budget"]!=budget:
                continue
            p = row["predictions"]
            check(not any(x["failed"] for x in p.values()), "Decomposition requires all dev arms to be valid")
            lo, hi = p["capacity"]["meta"]["verified"]
            c = p["capacity"]
            clean = dict(lo=lo, hi=hi, estimate=.5*(lo+hi))
            scores = {k:score(pred,row["delta"]) for k,pred in {**p,"clean":clean}.items()}
            data = {k+"_"+metric:float(s[metric]) for k,s in scores.items()
                    for metric in ("width","interval_score","declared","covered","absolute_error")}
            for k in ("relaxed", "no_sign"):
                check(p[k]["lo"] <= c["lo"] <= c["hi"] <= p[k]["hi"], "Wrong nesting")
            data["active"] = float(lo<c["lo"] or hi>c["hi"])
            data["better_than_switch"] = float(scores["capacity"]["interval_score"] <
                                               scores["switch"]["interval_score"])
            clusters[row["cluster"]].append(data)
        keys = next(iter(clusters.values()))[0].keys()
        stats = {k:np.mean([np.mean([r[k] for r in members]) for members in clusters.values()])
                 for k in keys}
        out[str(budget)] = dict(n_clusters=len(clusters), **{k:round(float(v),8) for k,v in stats.items()})
    return out


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--dev", action="store_true", help="also run the public development decomposition")
    args = cli.parse_args()
    results = dict(indistinguishable=indistinguishable(), matching=matching(),
                   edge_failure=edge_failure(), finite=finite(), tiny=tiny_rates())
    if args.dev:
        results["dev"] = development()
    print(json.dumps(results, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
