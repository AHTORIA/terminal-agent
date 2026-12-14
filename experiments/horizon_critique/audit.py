"""Independent hand-built R33 checks. No generator, manifests or study data.

Run python -B -m experiments.horizon_critique.audit from the repository root.
"""
from __future__ import annotations

from collections import Counter
from fractions import Fraction as F
from itertools import combinations_with_replacement, product
from math import comb, inf
import json
import os

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"

from experiments.horizon_design import robust, spectral
from experiments.partial_feedback.frontier import invert


def exact_rule(xs, counts, bound, e):
    """Independent weighted-quantile rule, using integer percentage points."""
    total = sum(counts)

    def quantile(values, p, strict=False):
        cum = 0
        for x, c in sorted(zip(values, counts, strict=True)):
            cum += c
            if (100-e)*cum >= p*total + int(strict):
                return x
        return inf

    a = quantile(xs, 5)
    b = quantile(xs, 95-e)
    t = min(bound, quantile(xs, 95, True), quantile([-x for x in xs], 95, True),
            quantile([abs(x) for x in xs], 90, True))
    return min(a, -t), max(b, t)


def all_vertices(xs, counts, bound, e):
    """Piecewise-linear arrangement. No cap optimization and no CDFs."""
    m = sum(counts)
    grid = sorted({-8, 0, 8, -bound, bound, *xs, *(-x for x in xs)})

    def interval_risk(low, high):
        post = sum(c * max(low-x, x-high, 0) for x, c in zip(xs, counts, strict=True))
        worst = max(max(low-z, z-high, 0) for z in (-bound, bound))
        return 100*m*(high-low) + 20*((100-e)*post + e*m*worst)

    def point_risk(y):
        post = sum(c*abs(y-x) for x, c in zip(xs, counts, strict=True))
        return (100-e)*post + e*m*max(abs(y-bound), abs(y+bound))

    pairs = list(combinations_with_replacement(grid, 2))
    optimum = min(interval_risk(*pair) for pair in pairs)
    point = min(grid, key=lambda y: (point_risk(y), abs(y)))
    return interval_risk, optimum, point


def require(test, *details):
    if not test:
        raise AssertionError(details)


def minimax_audit():
    # xs and bound in eighths, e in percent. Include exact ties at 5%, 95%
    # and at adjusted quantile cutoffs for e=2. Zeros in support are allowed.
    cases = [
        ((-6, 0, 4), (i, j, 20-i-j))
        for i in range(21) for j in range(21-i)
    ]
    for xs in ((-7, -1, 2, 6), (-6, 0, 1, 5), (-5, -2, 0, 7)):
        for i, j in product((0, 1, 2, 3, 4, 5, 7, 8, 9), (0, 1, 3, 5)):
            cases.append((xs, (i, j, 87-i-j, 11)))
            cases.append((xs, (11, 87-i-j, j, i)))
    result = Counter()
    for xs, counts in cases:
        m = sum(counts)
        for e in (0, 2, 4, 5, 6, 9, 10, 49):
            def tail(sign):
                mass = sum(c for c, x in zip(counts, xs, strict=True) if sign*x <= 0)
                return int((100-e)*mass + e*m < 5*m)
            expected = tail(1)-tail(-1)
            intervals = set()
            for bound in (0, 1, 4, 8):
                risk, best, point = all_vertices(xs, counts, bound, e)
                analytic = exact_rule(xs, counts, bound, e)
                require(risk(*analytic) == best, "wrong analytic optimum", xs, counts, e, bound)
                raw = robust.minimax([x/8 for x in xs], [c/m for c in counts], bound/8, e/100)
                low, high, med = (round(x*8) for x in raw)
                require(all(abs(a*8-b) < 1e-11 for a, b in zip(raw, (low, high, med))),
                        "off grid", raw)
                require(risk(low, high) == best and med == point, "wrong optimum", raw,
                        xs, counts, e, bound)
                direction = int(raw[0] > 0) - int(raw[1] < 0)
                require(direction == expected, "direction", raw, xs, counts, e, bound)
                result["cases"] += 1
                result["declared"] += abs(direction)
                result["alternate_optimum"] += int((low, high) != analytic)
                intervals.add((low, high))
            result["fixed_posterior_and_epsilon"] += 1
            result["changes_with_B"] += int(len(intervals) > 1)
            if expected:
                require(len(intervals) == 1, "declared edges changed", xs, counts, e, intervals)
    return dict(result)


def hand_design(n=256, known=()):
    return dict(query=n, max_delay=5, drift=0., r_min=.5, r_max=.5,
                days=[dict(day=i, action=i % 2, authorized=True, p=.5,
                           can_verify=i in known, q=.375 if i in known else 0.,
                           verified=i % 2 if i in known else None)
                      for i in range(n)], reports=[])


def design_audit():
    """Change all observed labels and the complete report graph, hold mask fixed."""
    modes = ("joint", "switch", "audit", "gate", "attenuate", "positive")
    count = 0
    for known, v, low, high in product(((), (0, 11, 171), (0, 255)), (0., 1/64),
                                      (0., .25), (.5, 1.)):
        o = hand_design(known=known)
        o.update(drift=v, r_min=low, r_max=high)

        def extract():
            plans = [spectral.design(o, mode=mode) for mode in modes]
            for plan in plans:
                for i in range(252, 256):
                    require(i in known or plan.weight[i] == 0, "right censored passive weight")
            return plans, robust.packet(o)

        before = extract()
        for i in known:
            o["days"][i]["verified"] ^= 1
        o["reports"] = [dict(day=i+1, sources=list(range(max(0, i-4), i+1)),
                             y=1-i % 2, hint=max(0, i-3)) for i in range(256)]
        require(before == extract(), "label-sensitive design")
        count += 1
    return dict(designs=count, mode_checks=count*len(modes))


def matching_audit():
    """Small adversarial graph. Include verified duplicates and open sources."""
    o = hand_design(n=9, known=(1, 7))
    o.update(r_min=.25, r_max=.75, drift=1/64)
    plan = spectral.Plan((2, 3, 1, 4, 2, 0, 0, 1, 0), (.25, .25), False, 2)
    graphs = scores = strict = 0
    for labels in product((0, 1), repeat=4):
        # Each arrival can have an overlapping set of candidate source days.
        o["reports"] = [dict(day=i+5, sources=list(range(i, i+5)), y=y, hint=i)
                        for i, y in enumerate(labels)]
        feasible = [indices for indices in product(*(r["sources"] for r in o["reports"]))
                    if len(set(indices)) == len(indices)
                    and all(o["days"][i]["verified"] in (None, y)
                            for i, y in zip(indices, labels, strict=True))]
        require(feasible, "infeasible graph")
        graphs += 1
        for signed in (False, True):
            exact = spectral.thresholds(o, plan, capacity=True, signed=signed)
            loose = spectral.thresholds(o, plan, capacity=False, signed=signed)
            for direction in (0, 1):
                def score(indices):
                    outcomes = dict(zip(indices, labels, strict=True))
                    outcomes.update({i: o["days"][i]["verified"] for i in (1, 7)})
                    return sum(plan.weight[i] * (1 if y == (i % 2 ^ direction) else -int(signed))
                               for i, y in outcomes.items())
                oracle = min(score(ix) for ix in feasible)
                require(loose[direction] <= oracle == exact[direction], labels, direction)
                scores += 1
                strict += int(loose[direction] < oracle)
    return dict(graphs=graphs, scores=scores, strict_relaxation=strict)


def law_audit():
    """Enumerate the complete product law with fractions, without convolution."""
    o = hand_design(n=9, known=(1, 7))
    o.update(r_min=.25, r_max=.75, drift=1/64)
    plan = spectral.Plan((2, 3, 1, 4, 2, 0, 0, 1, 0), (.25, .25), False, 2)
    cells = 0
    for a, signed in product((0, 1), (False, True)):
        vals, law = spectral.product_law(o, plan, a, grid=16, signed=signed)
        for j, row in enumerate(law):
            factors = []
            for i, w in enumerate(plan.weight):
                if i % 2 != a or not w:
                    continue
                x = min(F(1), F(j, 16) + F(9-i, 64))
                plus = x * (1 if i in (1, 7) else F(3, 4))
                minus = (1-x) * (1 if i in (1, 7) else F(1, 4))
                factors.append(((w, plus), (-w*int(signed), minus), (0, 1-plus-minus)))
            exact = Counter()
            for branch in product(*factors):
                mass = F(1)
                for _, p in branch:
                    mass *= p
                exact[sum(value for value, _ in branch)] += mass
            require(sum(exact.values()) == 1, exact)
            for k, p in zip(vals, row, strict=True):
                require(abs(float(p) - float(exact[int(k)])) < 1e-14, a, signed, k, p)
            cells += 1
    # Conservative forward-error bound for the *default* binary64 design.
    # A product of (1+x_i), x_i >=0, is bounded by 1/(1-sum x_i).
    u = F(1, 2**53)
    path = (25*256 + 3*(2*4*256+1))*u
    rounding = path/(1-path) + 10**8 * F(1, 2**1022)
    require(rounding < F(15, 10**13))
    return dict(arm_cells=cells, binary64_tail_error_upper=float(rounding))


def tail_count(n, k):
    return F(sum(comb(n, j) for j in range(k, n+1)), 2**n)


def sensitivity_audit():
    """Separate suppression of declarations, numerical ties and model mismatch."""
    support = [-.8, .3, .5]
    probs = [.04, .92, .04]
    changing = [robust.minimax(support, probs, b, .02)[:2] for b in (0., .5)]
    require(changing == [(0., .3), (-.3, .3)], "expected B dependence")
    action = []
    for b in (0., .5):
        params = dict(values=[.25, .5], mass=[.5, .5], paired=b)
        output = robust.predict(params, eps=.02, inertia=8., factor=1.4)
        action.append([output["lo"], output["hi"]])
    require(action[0][0] > 0 > action[1][0], "post-processing can suppress a sign")

    # Raw mathematical optimum at the decimal value below is strictly positive.
    near = F(3, 98) - F(1, 10**15)
    gap = F(1, 2) - 10*(F(98, 100)*near + F(2, 100))
    numerical = robust.minimax([0., .5], [float(near), float(1-near)], .5, .02)
    require(0 < gap < F(1, 10**13), gap)
    return dict(changing_interval=changing, post_processed=action,
                near_tie_risk_gap=float(gap), near_tie_numeric=numerical)


def rare_report_audit():
    """With no records and equal rates, the static grid posterior is its prior."""
    prior = [((2*i+1)*(81-2*i))**7 for i in range(41)]
    x = list(range(-40, 41))
    mass = [sum(a*b for i, a in enumerate(prior) for j, b in enumerate(prior)
                if j-i == k) for k in x]
    # The exact rule is nested in B. The extreme cases imply all intermediate B.
    require(exact_rule(x, mass, 0, 2) == exact_rule(x, mass, 41, 2) == (-12, 12))
    o = hand_design()
    o.update(r_min=1/8192, r_max=1/8192)
    info = robust.input_summary(o, shape=8.)["meta"]
    require(max(abs(c/sum(mass)-p) for c, p in zip(mass, info["mass"], strict=True)) < 1e-12)
    pred = robust.predict(info, eps=.02, inertia=8., factor=1.4)
    width = 1.4*12/41
    require(abs(pred["lo"] + width) < 1e-12 and abs(pred["hi"] - width) < 1e-12)
    safe = spectral.interval(o)
    require((safe["lo"], safe["hi"]) == (-1., 1.))
    return dict(p_empty=float(F(8191, 8192)**252), coverage_upper=float(1-F(8191, 8192)**252),
                candidate=[pred["lo"], pred["hi"]], weighted=[safe["lo"], safe["hi"]])


def frequency_audit():
    """Exact probabilities, conditional on two legal designs in the public protocol."""
    o = hand_design()
    plan = spectral.design(o)
    require(plan.weight == (1,)*252+(0,)*4, "unexpected default weights")
    laws = [spectral.product_law(o, plan, a, grid=128) for a in (0, 1)]
    record = {}
    for k in (139, 140):
        o["reports"] = [dict(day=i+1, y=i % 2, sources=[i], hint=None) for i in range(k)]
        scores = spectral.thresholds(o, plan)
        require(scores == [k, -k], scores)
        lo, empty = invert(laws, k, .05)
        require(empty == (tail_count(252, k) < F(1, 20)), k, lo, empty)
        actual = spectral.interval(o)
        capped = spectral.interval(o, cap=True)
        require(not capped.get("failed", False) and capped["meta"]["saturated"] == (k == 140),
                "saturation", k, capped)
        require(capped["meta"]["used"] == [139, -k] and capped["lo"] == .984375
                and capped["hi"] == 1., "saturated boundary", k, capped)
        record[k] = dict(probability=float(tail_count(252, k)), empty=bool(empty),
                         returned=[actual["lo"], actual["hi"]], failed=actual.get("failed", False),
                         saturated_rule=[capped["lo"], capped["hi"]])

    o = hand_design(known=range(256))
    require(spectral.design(o).weight == (1,)*256, "unexpected audit weights")
    for k in (112, 113, 143, 144):
        for i, d in enumerate(o["days"]):
            d["verified"] = d["action"] ^ int(i >= k)
        act = spectral.interval(o)
        require((act["lo"] > 0) == (k == 144) and (act["hi"] < 0) == (k == 112)
                and not act.get("failed", False), "threshold", k, act)
    wrong = 2*tail_count(256, 144)
    return dict(perfect_effect=record, null_effect=dict(wrong=float(wrong),
                coverage=float(1-wrong), conditional_error=1.))


def skew_audit():
    """Zero mean gain need not imply a symmetric sign law."""
    def score(lo, hi, truth):
        return F(hi-lo + 20*max(lo-truth, truth-hi, 0), 100)

    good = score(39, 43, 41) - score(40, 42, 41)
    bad = score(40, 44, 42) - score(0, 2, 42)
    require(399*good + bad == 0)
    return dict(common=float(good), rare=float(bad), all_common=float(F(399, 400)**384),
                exact_sign_flip_p=float(F(2, 2**384)))


def main():
    print(json.dumps(dict(minimax=minimax_audit(), design=design_audit(),
                          linkage=matching_audit(), envelope=law_audit(),
                          sensitivity=sensitivity_audit(), rare_reports=rare_report_audit(),
                          finite_sample=frequency_audit(), skew=skew_audit()),
                     indent=2, ensure_ascii=True, sort_keys=True))


if __name__ == "__main__":
    main()
