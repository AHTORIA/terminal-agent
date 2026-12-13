"""Independent arithmetic checks, not an estimator or an experiment on participants.

All schedules and worlds here are finite mathematical examples. No model or data
loader is imported. Only display values are converted from rational to float.
"""
from fractions import Fraction as F
from itertools import product
import json
from math import prod


K = F("80.000000001")
LAMBDA = F(3, 5)
W = LAMBDA/2
GOOD, BAD = 1+LAMBDA, 1-LAMBDA


def _price(ages, gap_rate, measurement):
    """Numerical example with p=1/2 and signed Q, at one target date."""
    return prod(1+W*min(2, measurement+2*gap_rate*k) for k in ages)


def conditional_grid():
    """Check one-step constants, including asymmetric assignment and null support."""
    count = tight = 0
    for l0, u0, l1, u1 in product((-1, 0, 1), repeat=4):
        if u0 < l0:
            continue
        diff = max(abs(l1-l0), abs(u1-u0))
        for y0, y1 in product((F(0), F(1, 2), F(1)), repeat=2):
            q0 = l0+(u0-l0)*y0
            q1 = l1+(u1-l1)*y1
            for p, d in product((F(1, 100), F(1, 4), F(1, 2), F(3, 4), F(99, 100)), (-1, 1)):
                b = max(p, 1-p)
                w = LAMBDA*min(p, 1-p)
                left = 1-LAMBDA*d*p*q0/b
                right = 1+LAMBDA*d*(1-p)*q1/b
                e = (1-p)*left+p*right
                hidden = max(F(0), d*(q1-q0))
                upper = min(2, diff+2*max(F(0), d*(y1-y0)))
                assert min(left, right) >= BAD
                assert e == 1+w*d*(q1-q0)
                assert e <= 1+w*hidden <= 1+w*upper
                tight += int(hidden == upper and upper > 0)
                count += 1
    assert count == 4860 and tight
    return {"cases": count, "positive_tight": tight}


def ordered_check():
    """Exact enumeration of an example with a trusted law, not a proof by simulation.

    The 12 randomized exposures are at days 0..11. Effects cross zero at day 8.
    Y(0), Y(1) may be coupled by the same uniform, u1-u0=(8-i)/256.
    Signed reports have h00=-1, h01=1-delta, h10=-1+delta, h11=1.
    Consequently q_i = P[(2A-1)Q=+1] = 1/2 + DeltaQ_i/4.
    Independent randomization and source noise across days give a product law.
    We use the true completed signs as an upper bound for a worst-path audit.
    """
    rate, delta = F(1, 256), F(1, 64)
    n = 12
    signed = [(2-delta)*(8-i)*rate+delta for i in range(n)]
    favorable = [F(1, 2)+x/4 for x in signed]
    denominators = [F(1)]
    for x in signed:
        denominators.append(denominators[-1]*(1+W*max(0, x)))
    # All four tariffs are valid. The simultaneous bound uses only one hidden
    # benchmark, rather than treating each valid tariff as a new experiment.
    windows = {}
    for t, v, eps in product(range(8, 16), (rate, 2*rate), (delta, 2*delta)):
        ds = [F(1)]
        for i in range(min(t, n)):
            ds.append(ds[-1]*(1+W*min(2, eps+2*v*(t-i))))
            assert ds[-1] >= denominators[i+1]
        windows[t, v, eps] = ds
    # With exogenous prices, a boundary for every eligible t and j can be
    # reduced to the cheapest valid price per prefix j.
    envelope = [min(values[j] for values in windows.values() if j < len(values))
                for j in range(n+1)]
    total = truth_cross = charged_cross = final_mean = F(0)
    for indicators in product((0, 1), repeat=n):
        mass = prod(q if bit else 1-q for q, bit in zip(favorable, indicators, strict=True))
        total += mass
        raw = F(1)
        truth_peak = observed_peak = raw
        for j, bit in enumerate(indicators, 1):
            raw *= GOOD if bit else BAD
            truth_peak = max(truth_peak, raw/denominators[j])
            observed_peak = max(observed_peak, raw/envelope[j])
        assert observed_peak <= truth_peak
        truth_cross += mass * (truth_peak > K)
        charged_cross += mass * (observed_peak > K)
        final_mean += mass * raw/denominators[n]
    assert total == 1 and final_mean <= 1 and 0 < charged_cross <= truth_cross < 1/K
    return dict(paths=2**n, target_tariff_pairs=len(windows),
                charged_crossing=float(charged_cross), hidden_crossing=float(truth_cross),
                hidden_final_mean=float(final_mean), alpha_upper=float(1/K))


def failure_cases():
    """Each invalid shortcut below drops one assumption of the bound."""
    # For days 0..23, (u0,u1)=(0,1), p=1/2, Q=2Y-1. Each arm then
    # moves 1/240 per day for 120 days. At day 143 the two arms tie.
    # Counting speed per arm as speed of the gap yields a certain false claim.
    ages = [143-i for i in range(24)]
    per_arm = F(1, 240)
    wrong_rate = GOOD**24/_price(ages, per_arm, 0)
    gap_rate = GOOD**24/_price(ages, 2*per_arm, 0)
    assert wrong_rate > K and gap_rate == 1

    # Twelve consecutive trials, then 89 calendar days of drift. The true
    # gap starts at 1, falls 1/89 per day from day 11, and is zero on day 100.
    rate = F(1, 89)
    short_clock = GOOD**12/_price(range(1, 13), rate, 0)
    calendar = GOOD**12/_price(range(89, 101), rate, 0)
    assert short_clock > K and calendar == 1

    # Identical true utility on both arms. The sign is 2*A-1 regardless of Y.
    # For a signed signal the channel bias is two, not one.
    wrong_units = GOOD**24/_price(range(1, 25), 0, 1)
    correct_units = GOOD**24/_price(range(1, 25), 0, 2)
    assert wrong_units > K and correct_units == 1

    # With one persistent fair sign H per person and Q=H*(2*A-1),
    # conditional on Y alone h_ay=0 everywhere, but H is revealed by the
    # first complete source. All subsequent reports depend on that H.
    paths = [prod(1+LAMBDA*h for _ in range(10)) for h in (-1, 1)]
    false_positive = F(sum(x > K for x in paths), 2)
    assert false_positive == F(1, 2) > 1/K

    # A real utility null and perfect attribution do not rule out a bad bridge.
    # If Y(0)=1 and Y(1)=0 always, h01=-1 and h10=+1, checking differences
    # only at overlapping support is vacuous. No monotone delta=0 extension.
    exists = any(h00 <= -1 and h00 == 1 and h11 == -1
                 for h00, h11 in product((-1, 0, 1), repeat=2))
    assert not exists and GOOD**10 > K

    # Ten disjoint pairs. Each pair has one randomized source always giving
    # '+', one deterministic source always giving '-', and both reports name
    # both candidates. An optimistic owner choice can always use the sign
    # matching the randomized action. A feasible path with the other matching
    # never crosses. This holds for all action strings without hindsight in Y.
    all_match = 0
    for actions in product((0, 1), repeat=10):
        optimistic = pessimistic = F(1)
        for a in actions:
            factors = [1+LAMBDA*(2*a-1)*z for z in (-1, 1)]
            optimistic *= max(factors)
            pessimistic *= min(factors)
            assert pessimistic <= 1
        all_match += optimistic > K
    assert all_match == 1024
    return {
        "per_arm_as_gap": [float(wrong_rate), float(gap_rate)],
        "trial_clock_as_calendar": [float(short_clock), float(calendar)],
        "binary_bias_as_signed": [float(wrong_units), float(correct_units)],
        "hidden_common_sign_one_direction": str(false_positive),
        "vacuous_overlap_score": float(GOOD**10),
        "optimistic_attribution_false_paths": [all_match, 2**10],
    }


def budget_limit(n, delta=F(0)):
    """Best possible current score, balanced assignment only.

    Favorable signs, n contiguous days immediately before assessment. No
    uncertainty penalty for unclosed sources. Any earlier or shorter prefix
    has no higher bound in a calendar with at most one exposure a day.
    """
    def upper(v):
        return GOOD**n/_price(range(1, n+1), v, delta)
    if upper(0) <= K:
        return dict(n=n, delta=float(delta), at_zero=float(upper(0)), cutoff=None)
    lo, hi = F(0), F(1)
    for _ in range(48):
        m = (lo+hi)/2
        if upper(m) > K:
            lo = m
        else:
            hi = m
    assert upper(lo) > K >= upper(hi)
    return dict(n=n, delta=float(delta), at_zero=float(upper(0)),
                cutoff=[float(lo), float(hi)])


def avoid_overcharging():
    """A prefix-specific price can be materially smaller than the full price."""
    # On one completed realization the first ten signed outcomes are favorable,
    # and fourteen subsequent ones are adverse. This has positive probability
    # under a fixed randomized design and noisy, informative measurements.
    # All 24 windows are closed by assessment day 29.
    rate = F(7, 5000)
    charged_at_end = GOOD**10/_price(range(6, 30), rate, 0)
    charged_at_peak = GOOD**10/_price(range(20, 30), rate, 0)
    assert charged_at_end < K < charged_at_peak
    return dict(full=float(charged_at_end), first_ten=float(charged_at_peak))


def review():
    return dict(scope="arithmetic examples only, no participant data", boundary=str(K),
                conditional=conditional_grid(), finite=ordered_check(),
                failures=failure_cases(), prefix_price=avoid_overcharging(),
                upper=[budget_limit(n, delta) for n in (9, 10, 12, 16, 24)
                       for delta in (F(0), F(1, 4))])


if __name__ == "__main__":
    print(json.dumps(review(), indent=2, sort_keys=True))
