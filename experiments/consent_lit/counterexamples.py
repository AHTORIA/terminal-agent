"""Exact finite examples for R24. No world import, datasets, models or randomness."""
from fractions import Fraction as F
from itertools import product
import json
from math import comb, prod

HALF = F(1, 2)
UP, DOWN = F(3, 2), F(1, 2)


def factor(a, w, m=HALF, stake=2, direction=1, p=HALF, delta=0):
    return 1 + stake * (direction * (a - p) * (w - m) - p * (1 - p) * delta)


def path_wealth(params, reactions, start=F(1)):
    """Exhaust all assignments of a tiny, fully matured example, with no hint oracle.

    params[s] is (action, predictable center, stake); use a zero stake for
    deterministic days. W is the mean sign of all same-source responses and
    1/2 for silence. This defines a proxy only. It does not impute true Y.
    """
    paths = []
    for assignment in product(*(r[2] for r in reactions)):
        buckets = [[] for _ in params]
        for source, (day, sign, _) in zip(assignment, reactions):
            assert 1 <= day - source <= 6
            buckets[source].append(sign)
        if any(len(v) > 3 for v in buckets):
            continue
        trace = [start]
        for (a, m, stake), bucket in zip(params, buckets):
            proxy = F(sum(bucket), len(bucket)) if bucket else HALF
            trace.append(trace[-1] * factor(a, proxy, m, stake))
        paths.append(tuple(trace))
    if not paths:
        raise ValueError("Inconsistent assumptions or data. Do not claim.")
    return paths


def attribution():
    both = [(1, HALF, 2)] * 2
    # All four messages must have a source. Three per source forces both days
    # to have at least one. No source-wise 'independent silence' path is legal.
    four = [(2, 1, (0, 1))] * 4
    cap = path_wealth(both, four)
    assert len(cap) == 14 and {x[-1] for x in cap} == {F(9, 4)}
    try:
        path_wealth(both, [(2, 1, (0,))] * 4)
    except ValueError:
        pass
    else:
        raise AssertionError("Empty feasible set must not certify a direction")
    # Dropping a nonrandomized candidate falsely assigns its response to the trial.
    nuisance = path_wealth([(1, HALF, 2), (0, HALF, 0)], [(2, 1, (0, 1))])
    assert {x[-1] for x in nuisance} == {F(1), UP}
    # Seven favorable factors, then a favorable factor of 1.1, all below 20.
    base = UP**7 * F(11, 10)
    paths = path_wealth([(1, F(3, 4), F(4, 5)), (1, F(3, 4), 2)],
                        [(2, 1, (0, 1))], base)
    simultaneous = max(min(values) for values in zip(*paths))
    pathwise = min(max(values) for values in paths)
    assert simultaneous < 20 < pathwise
    return dict(capacity_feasible=len(cap), capacity_min=cap[0][-1],
                min_with_forced_candidate=min(t[-1] for t in nuisance),
                max_min=simultaneous, min_max=pathwise, paths=paths)


def equal_observations():
    # Visible joint P(report, true Y=y | action=a), rows a=0,1. Each row
    # sums to 0.3. Unreported Y is never observed. This is truthful reporting.
    joint = ((F(1, 4), F(1, 20)), (F(1, 20), F(1, 4)))
    effects = []
    for u1 in (F(1, 4), HALF, F(3, 4)):
        u0 = 1 - u1
        effects.append(u1 - u0)
        for a, u in enumerate((u0, u1)):
            for y, prob in enumerate((1 - u, u)):
                r = joint[a][y] / prob
                assert 0 <= r <= 1 and prob * r == joint[a][y]
    assert effects == [-HALF, 0, HALF]
    complete_case = joint[1][1] / sum(joint[1]) - joint[0][1] / sum(joint[0])
    lo = joint[1][1] - (1 - joint[0][0])
    hi = (1 - joint[1][0]) - joint[0][1]
    assert (lo, hi, complete_case) == (-HALF, F(9, 10), F(2, 3))
    return dict(effects=effects, observed_only=complete_case, binary_bounds=(lo, hi))


def channel_grid():
    """Finite sanity check of the directional drift correction, not a proof."""
    grid = (F(0), HALF, F(1))
    checked = 0
    for h00, h01, h10, h11 in product(grid, repeat=4):
        if h00 > h01:
            continue
        delta = max(abs(h10 - h00), abs(h11 - h01))
        for u0, u1, direction in product(grid, grid, (-1, 1)):
            if direction * (u1 - u0) > 0:
                continue
            w0, w1 = h00 + u0 * (h01 - h00), h10 + u1 * (h11 - h10)
            for p, m in product((F(1, 4), HALF, F(3, 4)), grid):
                e0 = factor(0, w0, m, 1, direction, p, delta)
                e1 = factor(1, w1, m, 1, direction, p, delta)
                assert min(e0, e1) >= 0 and (1 - p) * e0 + p * e1 <= 1
                checked += 1
    return checked


def run():
    # A sharp null Y(0)=Y(1)=1. A is known before the single response arrives.
    stale = (F(1) + UP) / 2  # stop early if A=0; otherwise wait for Y.
    full = (DOWN + UP) / 2   # include the worst completion for pending A=0.
    assert (stale, full) == (F(5, 4), 1)
    # A different sharp null Y(0)=Y(1) is iid Bernoulli(1/2). Report iff A=Y.
    # Keeping reports only, each observed factor is 1.5. Eight suffice to pass 20.
    assert UP**7 < 20 <= UP**8
    selected = F(sum(comb(24, k) for k in range(8, 25)), 2**24)
    # Three identical echoes per source, all positive under a constant Y=1 null.
    # First three assignments all 1 already suffice to exceed 20 if tripled.
    assert UP**9 > 20
    echoed = (UP**3 + DOWN**3) / 2
    assert echoed == F(7, 4)
    # Fixed observable path, unrestricted latent Y. Even a two-sided mixture
    # can have no worst-case gain: its average over artificial completions is 1.
    actions = (1, 0, 1, 1)
    values, peaks = [], []
    for completion in product((0, 1), repeat=len(actions)):
        trace = [sum(prod(factor(a, y, direction=d) for a, y in zip(actions[:i], completion[:i]))
                     for d in (-1, 1)) / F(2) for i in range(len(actions) + 1)]
        values.append(trace[-1])
        peaks.append(max(trace))
    assert sum(values) / len(values) == 1 and min(values) <= 1 and min(peaks) == 1
    # For threshold 80, 11 perfect source-level factors suffice. The next
    # day's true direction can flip arbitrarily even after an honest crossing.
    assert UP**10 < 80 <= UP**11 and UP**11 * DOWN < 80
    return dict(delayed_stopped_mean=stale, pending_included_mean=full,
                selective_reporting_false_crossing=selected, echoed_one_day_mean=echoed,
                echoed_false_crossing_lower_bound=F(1, 8),
                unlinked_min_mixture=min(values), unlinked_min_peak=min(peaks), matched=attribution(),
                indistinguishable=equal_observations(), corrected_null_grid=channel_grid(),
                eleven_perfect=UP**11, eleven_perfect_one_adverse=UP**11 * DOWN)


if __name__ == "__main__":
    print(json.dumps(run(), default=str, sort_keys=True, indent=2))
