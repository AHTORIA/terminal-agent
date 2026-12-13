"""Independent arithmetic checks of core/credit_bounds.py on constructed ledgers.

Run from the repository root with python -I -B experiments/credit_review/review.py.
Only the named source is imported. No package init, model, dataset or result file
is needed. Redirect stdout to save a fresh run. The initial audit snapshot is fixed.
"""
from __future__ import annotations

from decimal import Decimal, localcontext
from fractions import Fraction as F
from hashlib import sha256
import importlib.util
from itertools import product
import json
from math import atanh, comb, copysign, exp, expm1, isclose, log, log1p, prod, tanh
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "examples/emotional-companion/core/credit_bounds.py"
SPEC = importlib.util.spec_from_file_location("_reviewed_bounds", SRC)
target = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = target
SPEC.loader.exec_module(target)
Obs, Bounds = target.Observation, target.CreditBounds

# Fraction(float) regards the input binary64 numbers themselves as exact.
# Score update is derived in probability coordinates, with no log or tanh.
def outcomes(rows, h, g, choices):
    a = 1 - 2 * h
    score, minus, plus = F(0), F(1), F(1)
    for row, u in zip(rows, choices):
        x, v = a * score, g * u
        score = (x + v) / (1 + x * v)
        denominator = 1 + g * F(row.bias)
        minus *= (1 - v) / denominator
        plus *= (1 + v) / denominator
    return score, minus, plus


def exhaustive(rows, hazard, gain, b):
    """Enumerate nominal, both endpoints, and an interior value, with edit costs."""
    h, g = F(hazard), F(gain)
    origin = tuple(F(o.value) for o in rows)
    options = [sorted({v, F(o.low), F(o.high), (F(o.low) + F(o.high)) / 2})
               for o, v in zip(rows, origin)]
    sample = [(sum(x != y for x, y in zip(origin, path)), *outcomes(rows, h, g, path))
              for path in product(*options)]
    _, mn0, pl0 = outcomes(rows, h, g, origin)
    # Independent minimization in multiplicative coordinates by sorting ratios.
    mn_ratio = sorted((1 - g*F(o.high)) / (1 - g*F(o.value)) for o in rows)
    pl_ratio = sorted((1 + g*F(o.low)) / (1 + g*F(o.value)) for o in rows)
    records = []
    for k in range(b+1):
        scores, minus, plus = zip(*((s, m, p) for cost, s, m, p in sample if cost <= k))
        assert min(minus) == mn0 * prod(mn_ratio[:k])
        assert min(plus) == pl0 * prod(pl_ratio[:k])
        records.append((min(scores), max(scores), min(minus), min(plus)))
    return records, len(sample)


def instance(rows, h=1/24, g=.8, b=0):
    tested = Bounds(b, hazard=h, gain=g)
    for row in rows:
        tested.update(row)
    return tested


def small_grid():
    """Every prefix of length 0..3 appears independently, including None."""
    alphabet = (None, Obs(0, 0, 0), Obs(1, -.25, 1, .5), Obs(-1, -1, .125),
                Obs(.25, -.5, .75, .125), Obs(-.25, -.75, .5, 1))
    cases = paths = comparisons = 0
    max_score = max_log = 0.
    for h, g in product((0., 1/24, .125, .5), (.5, .8)):
        for length in range(4):
            for seq in product(alphabet, repeat=length):
                rows = tuple(o for o in seq if o is not None)
                expected, count = exhaustive(rows, h, g, b=3)
                tested = instance(seq, h, g, b=3)
                assert tested.steps == len(rows)
                assert tested.bounds() == tested.bounds(3)
                assert tested.log_evidence() == tested.log_evidence(3)
                unresolved = None
                for k, (lo, hi, wm, wp) in enumerate(expected):
                    a, z = tested.bounds(k)
                    neg, pos = tested.log_evidence(k)
                    max_score = max(max_score, abs(a-float(lo)), abs(z-float(hi)))
                    max_log = max(max_log, abs(neg-log(float(wm))), abs(pos-log(float(wp))))
                    expected_margin = max(0, lo) + min(0, hi)
                    sign = None if abs(expected_margin) <= F(1e-12) else int(expected_margin > 0)
                    assert abs(tested.margin(k)-float(expected_margin)) <= 1e-12
                    assert tested.direction(k) == sign
                    if sign is None and unresolved is None:
                        unresolved = k
                    comparisons += 1
                assert tested.first_unresolved() == unresolved
                cases += 1
                paths += count
    assert max_score < 1e-12 and max_log < 1e-12
    return dict(prefix_parameter_cases=cases, exact_paths=paths, prefix_budget_cases=comparisons,
                max_abs_score_error=max_score, max_abs_log_wealth_error=max_log)


def log_rational(x):
    # A 41-step product in these tests is subnormal in binary64.
    with localcontext() as ctx:
        ctx.prec = 60
        return float((Decimal(x.numerator) / Decimal(x.denominator)).ln())


def boundary_cases():
    """Fixed failures in the previous scalar expressions, reconstructed in isolation."""
    probes = [
        (1e-17, .8, [1.]*19),
        *[(h, .8, [1.]*15 + [-1.]*n + [u]) for h, n, u in (
            (1e-8, 8, -.3753986374844761), (1e-10, 10, -.49111078693880017),
            (1e-12, 12, -.5958239985964462), (1e-14, 14, -.5394580761544497),
            (1e-16, 14, -.9942241667945698), (1e-17, 14, -.9994210901840542))],
        (0., .999999995, [.999999995, -.99999999, -.20000000555271374]),
        (5e-324, .9999999999999999, [1.]*20 + [-1.]*20 + [.9694638694638672]),
    ]
    checks = []
    for h, g, path in probes:
        rows = tuple(Obs(u, u, u) for u in path)
        ref, mn, pl = outcomes(rows, F(h), F(g), tuple(map(F, path)))
        reference_mn, reference_pl = log_rational(mn), log_rational(pl)
        old_x, old_neg, old_pos = 0., 0., 0.
        stage = "3b3e34de" if h == 5e-324 else ("750bd59f" if h == 0 else "c7d46b9e")
        try:
            for u in path:
                if stage == "3b3e34de" and abs(old_x) >= 1:
                    exponent = -2*abs(old_x)
                    numerator = log1p(h*expm1(exponent))
                    denominator = log(h+(1-h)*exp(exponent))
                    old_x = copysign((numerator-denominator)/2, old_x)
                elif h:
                    old_x = atanh((1-2*h)*tanh(old_x))
                if stage == "3b3e34de":
                    large = log1p(g*abs(u))
                    small = log((1-g)+g*(1-abs(u)))
                    p, n = (large, small) if u > 0 else (small, large)
                    old_x += (p-n)/2
                else:
                    p, n = log1p(g*u), log1p(-g*u)
                    old_x += atanh(g*u)
                old_neg += n
                old_pos += p
            old = tanh(old_x)
            old_log_error = max(abs(old_neg-reference_mn), abs(old_pos-reference_pl))
        except ValueError:
            old, old_log_error = "math domain error", None
        tested = instance(rows, h, g)
        new = tested.bounds()[0]
        neg, pos = tested.log_evidence()
        log_err = max(abs(neg-reference_mn), abs(pos-reference_pl))
        assert abs(new-float(ref)) < 1e-12 and tested.direction() == int(ref > 0)
        # Preserve the absolute 1e-12 diagnostic even for log wealth around
        # -724. The additional scale check bounds relative arithmetic error.
        assert log_err < 1e-12 * max(1., abs(reference_mn), abs(reference_pl))
        checks.append(dict(hazard=h, gain=g, n=len(rows), exact_rounded=float(ref), legacy_stage=stage,
                           legacy_score=old, score=new, legacy_log_error=old_log_error,
                           abs_log_error=log_err, log_abs_below_1e_12=log_err < 1e-12))
    return checks


def long_tie():
    # Algebraic reference: h=0. Each nonzero log increment is cancelled by
    # an exactly opposite increment. The true signed score is exactly zero.
    path = [u for u in (1., .5, -1., -.5) for _ in range(150)]
    naive = 0.
    for u in path:
        naive += atanh(.8*u)
    actual = instance([Obs(u, u, u) for u in path], h=0.)
    return dict(days=len(path), exact_score=0, naive_score=tanh(naive),
                measured_score=actual.bounds()[0], direction=actual.direction(),
                tie_recognized=actual.direction() is None)


def witness_checks():
    # A minimization over paths at each horizon need not be a supermartingale.
    rows = (Obs(0, -1, 0), Obs(1, 0, 1))
    lower = [exp(instance(rows[:i], b=1).log_evidence()[1]) for i in range(3)]
    assert all(isclose(x, y) for x, y in zip(lower, [1., .2, .36]))

    # More general dominance on deterministic laws. The examples use the exact
    # decimal rational gain 4/5; compare with binary64 using tolerance.
    gain = F(4, 5)
    examples = {}
    for name, lo in (("arithmetic", -F(1)), ("geometric", -F(3, 5))):
        v = F(4, 5)
        w = (1 + gain*v) * (1 + gain*lo)
        assert w <= 1 and v > 0
        assert ((v+lo) <= 0) == (name == "arithmetic")
        rows = (Obs(float(v), float(lo), float(v)),)*2
        measured = exp(instance(rows, b=1).log_evidence()[1])
        assert isclose(measured, float(w))
        examples[name] = dict(q_per_day=.5, min_total_q_for_linear_condition=str(2*v/(v-lo)),
                              squared_factor=str(w))
    # A reserve earned at t=1 is allowed to offset later nominal growth.
    rows = (Obs(0, -1, 0), Obs(.25, .25, .25), Obs(.25, .25, .25))
    for i in range(1, 4):
        neg0, pos0 = instance(rows[:i], b=0).log_evidence()
        _, lower_i = instance(rows[:i], b=1).log_evidence()
        assert isclose(pos0-lower_i, log(5))
        assert lower_i <= 0 and abs(pos0-(i-1)*log(1.2)) < 1e-12

    # Nonlinear forecast and directional wealth can have different minimizers.
    rows = (Obs(1, 0, 1), Obs(.5, 0, .5))
    tested = instance(rows, h=.4, b=1)
    assert isclose(tested.bounds()[0], .16)
    assert isclose(exp(tested.log_evidence()[1]), 1.4)
    return dict(not_supermartingale=lower, fractional=examples,
                reserve_final_wealth=str(F(1, 5)*F(6, 5)**2),
                minimum_score=.16, min_positive_wealth=1.4)


def false_alarm_checks():
    # At most one look per prefix, no disputed day, fair independent signs.
    counts = [0, 0, 0]
    for path in product((-1, 1), repeat=9):
        hit = []
        for d in (-1, 1):
            w, passed = F(1), False
            for u in path:
                w *= 1+F(4, 5)*d*u
                passed |= w >= 20
            hit.append(passed)
        for j, y in enumerate((*hit, any(hit))):
            counts[j] += y
    assert counts == [14, 14, 28]

    # Forty-one two-day blocks with a look-ahead witness. Every nonzero
    # replacement ratio equals 2/3, hence one per block gives a global minimum.
    def tail(n):
        required = next(k for k in range(n+1) if 36**k * 16**(n-k) >= 80 * 25**n)
        chance = F(sum(comb(n, k) for k in range(required, n+1)), 2**n)
        obs = Obs(.25, -.25, .25)
        hi, lo = Obs(1, .25, 1), Obs(-.25, -.25, -.25)
        for k in (required-1, required):
            rows = (obs, hi)*k + (obs, lo)*(n-k)
            test = instance(rows, b=n)
            exact = F(36, 25)**k * F(16, 25)**(n-k)
            assert abs(test.log_evidence()[1] - log(float(exact))) < 1e-12
            assert (test.log_evidence()[1] >= log(80)) == (k >= required)
        return required, chance

    k, chance = tail(41)
    assert k == 28 and chance > F(1, 80)
    return dict(symmetric_9_step_crossings=counts, denominator=512,
                lookahead=dict(blocks=41, min_heads=k, terminal_tail_fraction=str(chance),
                               terminal_tail=float(chance), threshold=80))


def contract():
    # A missing opportunity does not apply a transition, an observed tie does.
    plus, tie = Obs(1, 1, 1), Obs(0, 0, 0)
    assert instance([plus, None], h=.5).bounds() == (.8, .8)
    assert instance([plus, tie], h=.5).bounds() == (0., 0.)
    tiny = instance([Obs(1e-14, 1e-14, 1e-14)])
    assert tiny.first_unresolved() == 0 and tiny.direction(tolerance=0) == 1
    invalids = (
        lambda: Bounds(True), lambda: Bounds(-1), lambda: Bounds(hazard=.5001),
        lambda: Bounds(hazard=float("nan")), lambda: Bounds(gain=1),
        lambda: Bounds(gain=0), lambda: Obs(1, 0, .5),
        lambda: Obs(.5, 0, 1, float("nan")), lambda: Obs(0, -2, 1),
        lambda: Bounds().update(0), lambda: Bounds().bounds(2),
        lambda: Bounds().direction(tolerance=-1), lambda: Bounds().log_evidence(True))
    for fn in invalids:
        try:
            fn()
        except (ValueError, TypeError):
            continue
        raise AssertionError("malformed input accepted")
    return len(invalids)


def run():
    if not __debug__:
        raise RuntimeError("Run without -O, checks require assert")
    return {
        "target": SRC.relative_to(ROOT).as_posix(),
        "source_sha256_lf": sha256(SRC.read_text(encoding="utf-8").encode()).hexdigest(),
        "cases": "constructed numeric inputs only",
        "rejected_inputs": contract(),
        "exhaustive": small_grid(),
        "stress": boundary_cases(),
        "long_tie": long_tie(),
        "witness": witness_checks(),
        "crossings": false_alarm_checks(),
    }


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, indent=2, allow_nan=False))
