"""Fixed-time confidence bounds for signed actions with uncertain delayed feedback.

Condition on randomized actions and the audit mask, never on the reported
labels, ambiguous links or hints. For each direction use a least-favorable
product law and invert a grid of *joint*, unconditional discrete tails.
See research/R31_METHOD.md for the confidence argument and its limits.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import sqrt, isfinite
import numpy as np
from scipy.optimize import linear_sum_assignment

EPS = 1e-9  # Outward tail slack for binary64 convolution, audited separately.


@dataclass(frozen=True)
class Design:
    mode: str
    horizon: int
    arms: tuple
    weights: tuple
    proxy: float


def choose(o, mode="select", *, aging=True):
    """Only design information. In particular, no count of reports is used."""
    def proxy(totals, bias, var):
        # Probabilities may be subnormal. Only this design proxy uses a
        # denominator floor. The probability law below uses the actual bounds.
        safe = [max(x,1e-12) for x in totals]
        return (sum(b/n for b,n in zip(bias,safe))
                + 1.645 * sqrt(sum(x/n**2 for x,n in zip(var,safe))))

    T, D, v = o["query"], o["max_delay"], o["drift"]
    lo, hi = o["r_min"], o["r_max"]
    if not aging:
        v = 0
    if mode not in {"audit", "signed", "positive", "select"}:
        raise ValueError("unknown design")
    modes = ("audit", "signed", "positive") if mode == "select" else (mode,)
    best = None
    for variant in modes:
        # The multiplier on favorable probabilities is 2 for a signed audit,
        # h+l for a signed passive report, and h for the one-sided indicator.
        full = 1 if variant == "positive" else 2
        passive = hi if variant == "positive" else lo + hi
        if variant == "audit":
            passive = 0.
        if not passive and variant != "audit":
            continue
        totals = [0., 0.]
        bias = [0., 0.]
        var = [0., 0.]
        for d in reversed(o["days"]):
            i, a = d["day"], d["action"]
            age = T - i
            audited = d["verified"] is not None
            if not audited and (age < D or not passive):
                continue
            factor = full if audited else passive
            totals[a] += factor
            # Proxy for information and worst one-sided bias at x = 1/2.
            # Its quality affects power, never the coverage proof.
            bias[a] += factor * min(1., v * age)
            if not audited:
                bias[a] += (hi-lo) * (.25 if variant == "positive" else .5)
            var[a] += (1. if audited else (hi + lo)/2) / (4. if variant == "positive" else 1.)
            if v == 0 and i != 0:
                continue
            if i and age < 8:
                continue
            if min(totals) and aging and v:
                cost = proxy(totals,bias,var)
                if best is None or cost < best[0]:
                    best = (cost, variant, age, tuple(totals))
        if min(totals):
            cost = proxy(totals,bias,var)
            if best is None or cost < best[0]:
                best = (cost, variant, T, tuple(totals))
    if best is None:
        # If one action was never seen it remains unrestricted. The other
        # action can still exclude some very large effects.
        variant = "positive" if mode != "audit" and hi else "audit"
        best = (2., variant, T, (1.,1.))
    cost, variant, h, totals = best
    # Keep integer supports in int64 even when justified retention is tiny.
    target = Fraction(totals[1]) / Fraction(totals[0])
    ratio = min(Fraction(10000),max(Fraction(1,10000),target)).limit_denominator(10000)
    weight = ratio.numerator, ratio.denominator
    ids = tuple(tuple(d["day"] for d in o["days"] if d["action"] == a and d["day"] >= T-h and
                   (d["verified"] is not None or (variant != "audit" and d["day"] <= T-D))) for a in (0,1))
    return Design(variant, h, ids, weight, cost)


def feasible_costs(o, design, direction, *, condition=True):
    """Direct rewards from audited turns plus all feasible passive increments.

    Return the fixed score, a rectangular edge-cost matrix, and a relaxed
    lower bound that does not use the one-report-per-source constraint.
    """
    days = o["days"]
    used = set(design.arms[0]) | set(design.arms[1])
    audit = design.mode == "audit"
    fixed = 0
    signed = design.mode != "positive"

    def value(i, y):
        a = days[i]["action"]
        favorable = (y == a) == (direction == 1)
        return design.weights[a] * (1 if favorable else (-1 if signed else 0))

    for i in sorted(used):
        if (y := days[i]["verified"]) is not None:
            fixed += value(i,y)
    if audit:
        return fixed, np.empty((0,len(days))), 0
    costs = np.full((len(o["reports"]),len(days)), np.inf, dtype=np.float64)
    relaxed = 0
    for row, msg in enumerate(o["reports"]):
        for i in msg["sources"]:
            known = days[i]["verified"]
            if condition and known is not None and known != msg["y"]:
                continue
            # An audit consumes no second sample. An open window may explain
            # the report but may never be used as a fully observed day.
            costs[row,i] = value(i,msg["y"]) if i in used and known is None else 0
        least = float(costs[row].min())
        if not isfinite(least):
            raise ValueError("report without a compatible source")
        relaxed += least
    return fixed,costs,int(relaxed)


def lower_score(o, design, direction, matching="exact"):
    if matching not in {"exact", "relaxed", "blind", "hint"}:
        raise ValueError("unknown linkage")
    fixed, matrix, relaxed = feasible_costs(o,design,direction,condition=matching != "blind")
    if not len(matrix):
        return fixed
    if matching == "relaxed":
        return fixed + relaxed
    if matching == "hint":
        # A deliberately unprotected comparator. Hints, then proximity, then
        # a deterministic tiny order penalty break links; no coverage claim.
        weight = np.full_like(matrix, np.inf)
        for row,msg in enumerate(o["reports"]):
            for i in msg["sources"]:
                if isfinite(matrix[row,i]):
                    weight[row,i] = ((msg["hint"] != i) * 10000 + msg["day"] - i
                                     + ((1 + i) * (1 + row) % 101) / 1e6)
    else:
        weight = matrix
    ri,ci = linear_sum_assignment(weight)
    if len(ri) != len(matrix):
        raise ValueError("no feasible assignment")
    return fixed + int(matrix[ri,ci].sum())


def dominating_mass(o, design, a, grid, *, drift=True):
    """Every possible rounded endpoint for one action, in increasing order."""
    ids = design.arms[a]
    signed = design.mode != "positive"
    v = o["drift"] if drift else 0.
    points = (np.arange(grid + 1)/grid)[:, None]
    law = np.ones((grid + 1,1))
    for day in ids:
        known = o["days"][day]["verified"] is not None
        x = np.minimum(1., points + (o["query"] - day) * v)
        plus = x * (1. if known else o["r_max"])
        if signed:
            minus = (1.-x) * (1. if known else o["r_min"])
            rest = np.maximum(0., 1. - minus - plus)
            updated = np.zeros((grid+1, law.shape[1]+2))
            updated[:,:-2] = law * minus
            updated[:,1:-1] += law * rest
            updated[:,2:] += law * plus
        else:
            updated = np.zeros((grid+1, law.shape[1]+1))
            updated[:,:-1] = law * (1.-plus)
            updated[:,1:] += law * plus
        law = updated
    values = np.arange(-len(ids) if signed else 0, len(ids)+1, dtype=np.int64) * design.weights[a]
    if not np.isfinite(law).all() or np.max(abs(law.sum(axis=1)-1.)) > 5e-12:
        raise FloatingPointError("mass not normalized")
    return values, law


def tail_table(laws, threshold):
    """Rows correspond to u_0's favorable coordinate, columns to u_1's."""
    (s0, p0), (s1, p1) = laws
    offsets = np.searchsorted(s1, threshold-s0)
    survival = np.cumsum(p1[:,::-1],axis=1)[:,::-1]
    tails = np.column_stack([survival, np.zeros(len(p1))])[:,offsets]
    return p0 @ tails.T


def invert(laws, threshold, alpha):
    """Minimum sum of *lower* cell edges among accepted *upper* corners."""
    p = tail_table(laws, threshold)
    grid = len(p)-1
    ok = p >= alpha - EPS
    if not ok[-1,-1]:
        return -1., True
    # Each endpoint x is enclosed by [max(0,k-1)/grid,k/grid].
    # Including unused cells can only weaken the lower bound.
    use = np.flatnonzero(ok.any(axis=1))
    other = np.argmax(ok[use],axis=1)
    return float((np.maximum(0,use-1)+np.maximum(0,other-1)).min()/grid - 1.), False


def estimate(o, *, mode="select", matching="exact", grid=128, drift=True, alpha=.1):
    """One independent observation. Grid is a power of two to avoid rounding in the endpoint map."""
    if grid <= 0 or grid & (grid-1):
        raise ValueError("use a positive power of two")
    d = choose(o, mode, aging=drift)
    laws = [dominating_mass(o,d,a,grid,drift=drift) for a in (0,1)]
    scores = [lower_score(o,d,s,matching) for s in (1,-1)]
    (lo,empty_l),(reverse,empty_u) = [invert(laws,k,alpha/2) for k in scores]
    hi = -reverse
    if lo > hi or empty_l or empty_u:
        return dict(failed=True,lo=-1.,hi=1.,estimate=0.)
    return dict(lo=lo, hi=hi, estimate=(lo+hi)*.5,
                meta=dict(mode=d.mode,horizon=d.horizon,n=[len(i) for i in d.arms], score=scores))


def audit(o):
    return estimate(o, mode="audit")


def signed(o):
    return estimate(o, mode="signed")


def positive(o):
    return estimate(o, mode="positive")


def relaxed(o):
    return estimate(o, matching="relaxed")


def use_hints(o):
    return estimate(o, matching="hint")


def ignore_drift(o):
    return estimate(o, drift=False)
