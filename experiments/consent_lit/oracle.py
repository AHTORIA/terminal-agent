"""Independent reconstruction of the two fixed 2026 development histories.

Policy is used ONLY by api.run("dev") to generate the logs. Reconstruction
below has no calls to Flow, Prefix, policy internals or the world generator.
There is deliberately no holdout argument. No individual outputs are saved.
"""
from collections import Counter
from decimal import Decimal as D, localcontext
from fractions import Fraction as F
from hashlib import sha256
import json

from experiments.consent.decision import Spec, factory
from experiments.consent_world.api import run


_SEED = 2026
_K = F("80.000000001")
_SIZE = 128
_WINDOWS = 6
_STAKE = F(3, 5)
_HALF = 21


def _digest(obj):
    return sha256(json.dumps(obj, separators=(",", ":"), sort_keys=True,
                             allow_nan=False).encode("ascii")).hexdigest()


def _path(person):
    """One feasible completion bounds the minimum, never proves a crossing."""
    rows = person.days
    signs = [[] for _ in rows]
    cap = [F(1)] * 4
    maximum = F(1)
    assert len(rows) == _SIZE
    free = budgeted = 0
    for t, row in enumerate(rows):
        m = row.move
        assert m.day == t and m.action in m.allowed and m.remaining == 24 - budgeted
        assert m.can_randomize == (row.offer and m.remaining > 0)
        assert (0 < m.p_ask < 1) == m.explore
        assert m.request is None or m.request == m.action
        assert m.refusal is None or m.refusal != m.action
        assert row.truth == (None if row.u1 == row.u0 else int(row.u1 > row.u0))
        if m.explore:
            assert m.can_randomize and m.allowed == (0, 1)
        else:
            assert m.p_ask == m.action
        free += m.allowed == (0, 1)
        budgeted += m.explore
        if person.clean:
            assert len(row.arrivals) == int(t > 0)
            assert row.emitted == 1 and row.observed == int(t < _SIZE-1)
        for r, s in zip(row.arrivals, row.origins, strict=True):
            assert s in r.sources and 1 <= t-s <= _WINDOWS and r.day == t
            if person.clean:
                before = rows[s]
                assert s == t-1 and r.sources == (s,)
                assert r.sign == (before.y0, before.y1)[before.move.action]
            signs[s].append(2*int(r.sign)-1)
    assert 0 <= budgeted <= 24
    for i, row in enumerate(rows):
        assert len(signs[i]) == row.observed <= row.emitted <= 3
        m = row.move
        # The final decision cannot contribute to any pre-action observation.
        if not m.explore or i == _SIZE - 1:
            continue
        p = F(m.p_ask)
        q = F(sum(signs[i]), len(signs[i])) if signs[i] else F(0)
        signed = _STAKE * (m.action-p) * q / max(p, 1-p)
        low = 2*m.context
        cap[low] *= 1-signed
        cap[low+1] *= 1+signed
        maximum = max(maximum, cap[low], cap[low+1])
    return maximum, free, budgeted, signs


def _clean_guess(rows, t, context, signs, discount):
    """Solve two normal equations directly with 60 decimal digits.

    The model uses +1 for action 1 and -1 for action 0. All observed signs
    through t are singleton in this stratum, but future signs are not known
    at inference time and must still be included in the worst-case statistic.
    """
    b, d = D(4), D(5)
    cross = total = weighted = D(0)
    endpoint = [F(1), F(1)]
    peak = endpoint.copy()
    for i in range(t):
        m = rows[i].move
        if m.context != context:
            continue
        y, = signs[i]
        action = 2*m.action-1
        weight = discount[t-1-i]
        b += weight
        d += weight
        cross += action*weight
        total += weight*y
        weighted += weight*action*y
        if not m.explore:
            continue
        p = F(m.p_ask)
        # One singleton may still gain two more echoes for five days.
        values = (F(y),) if t-i >= _WINDOWS else tuple(F(y+z, 3) for z in (-2, 2))
        for j in (0, 1):
            scale = _STAKE*(2*j-1)*(m.action-p)/max(p, 1-p)
            endpoint[j] *= min(1+scale*q for q in values)
            peak[j] = max(peak[j], endpoint[j])
    det = b*d-cross*cross
    assert det > 0
    slope = (b*weighted-cross*total)/det
    # Never rely on equality of close binary64 and arbitrary-precision outputs.
    assert abs(abs(slope)-D("1e-12")) > D("1e-14")
    assert all(abs(x-_K) > F(1, 10**10) for x in (*endpoint, *peak))
    guess = int(slope > D("1e-12"))
    vote = guess if abs(slope) > D("1e-12") and len(rows[t].move.allowed) == 2 else None
    return (guess, vote if endpoint[guess] > _K else None, vote if peak[guess] > _K else None)


def _decompose(rows, claims):
    """Counts are over days unless explicitly labeled by person or channel."""
    counts = Counter()
    first = {}
    for t, (row, vote) in enumerate(zip(rows, claims, strict=True)):
        if vote is None:
            continue
        m = row.move
        c = m.context
        assert len(m.allowed) == 2
        past = [i for i in range(t) if rows[i].move.context == c and rows[i].move.explore]
        assert past
        key = c, vote
        if key not in first:
            first[key] = t
            counts["first_channels"] += 1
            counts["correct_first"] += int(row.truth == vote)
        counts["days"] += 1
        if vote == row.truth:
            continue
        counts["wrong"] += 1
        counts["opposite"] += row.truth == 1-vote
        counts["after_correct_first"] += rows[first[key]].truth == vote
        counts["after_budget_exhausted"] += m.remaining == 0
        counts["all_old_trials_agree"] += all(rows[i].truth == vote for i in past)
        counts["gap_sum_days"] += t-past[-1]
        counts["wrong_within_week"] += t-past[-1] <= 7
        counts["wrong_8_to_30_days"] += 7 < t-past[-1] <= 30
        counts["wrong_over_30_days"] += 30 < t-past[-1]
    counts["users_claimed"] += bool(first)
    counts["users_wrong"] += counts["wrong"] > 0
    return counts


def audit(strategy):
    if strategy not in ("active", "coin"):
        raise ValueError("Fixed audit includes only the two recorded development strategies")
    users = run("dev", factory(Spec(strategy=strategy)), random_seed=_SEED)
    assert len(users) == 64
    totals = Counter()
    declared = Counter()
    shadow = Counter()
    overlaps = Counter()
    traces = []
    biggest_other = F(1)
    with localcontext() as ctx:
        ctx.prec = 60
        discount = [D(2)**(-D(x)/D(_HALF)) for x in range(_SIZE)]
        for user in users:
            rows = user.days
            max_cap, free, used, signs = _path(user)
            totals["participants"] += 1
            totals["truthful_participants"] += user.clean
            totals["null_on_free_days"] += all(d.truth is None for d in rows if len(d.move.allowed) == 2)
            totals["free_days"] += free
            totals["randomized_days"] += used
            totals["feasible_path_ever_above"] += max_cap > _K
            if not user.clean:
                # If a non-unique case survives this upper-bound screen, no
                # assertion on it is authorized by this independent calculation.
                biggest_other = max(biggest_other, max_cap)
                if max_cap >= _K-F(1, 10**10):
                    raise RuntimeError("Cannot certify from the single-path upper bound")
                actual, alt = [None]*len(rows), [None]*len(rows)
            else:
                actual, alt = [], []
                for t, row in enumerate(rows):
                    m = row.move
                    guess, end, prefix = _clean_guess(rows, t, m.context, signs, discount)
                    actual.append(end)
                    alt.append(prefix)
                    if len(m.allowed) == 2 and not m.can_randomize:
                        assert m.p_ask == guess
                    if strategy == "coin" and m.can_randomize:
                        assert m.p_ask == .5
                    totals["direct_singleton_views"] += 1
            for row, a, b in zip(rows, actual, alt, strict=True):
                assert row.move.claim == a
                assert a is None or a == b
                totals["claim_matches"] += 1
                if b is not None and a is None:
                    overlaps["extra_days"] += 1
                    overlaps["extra_days_wrong"] += b != row.truth
            declared.update(_decompose(rows, actual))
            shadow.update(_decompose(rows, alt))
            traces.append((_digest(rows), actual, alt))
    return dict(totals=dict(totals), flow=dict(declared), prefix_if_reused=dict(shadow),
                extra_versus_flow=dict(overlaps), max_nonclean_path_peak=float(biggest_other),
                audit_and_claims_sha256=_digest(traces))


def review():
    return {name: audit(name) for name in ("active", "coin")}


if __name__ == "__main__":
    print(json.dumps(review(), indent=2, sort_keys=True))
