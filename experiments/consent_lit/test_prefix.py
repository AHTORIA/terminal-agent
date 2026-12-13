"""Exact checks independent of the path compression and of the R24 world."""
from collections import Counter
from copy import copy
from fractions import Fraction as F
from itertools import product
import random
import unittest

from .audit_prefix import BOUND, Exposure, Flow, Reaction, Prefix, analytic_counts, strict_example


def enumerate_paths(moves, arrivals, delay, stake, delta, gamma, hint):
    """Enumerate owners and per-source legal extra signs, retaining each past peak."""
    t = len(moves)
    candidates = [tuple(s for s in r.sources if day - s <= delay) for day, r in arrivals]
    holders = []
    for owners in product(*candidates):
        signs = [[] for _ in moves]
        weight = F(1)
        for (_, r), refs, s in zip(arrivals, candidates, owners):
            signs[s].append(1 if r.positive else -1)
            if len(refs) == 1 or r.hint not in refs:
                weight /= len(refs)
            else:
                weight *= hint if s == r.hint else (1 - hint) / (len(refs)-1)
        if max(map(len, signs)) > 3:
            continue
        moments = [F(0)] * 8
        wealth = [F(1)] * 4
        mature_peak = wealth.copy()
        peak = wealth.copy()
        for s, (e, row) in enumerate(zip(moves, signs)):
            if row:
                w = gamma ** (t-s-1)
                k = 4*e.context + 2*e.action
                moments[k] += w
                moments[k+1] += w * F(sum(row), len(row))
            p = F(e.probability)
            if p in (0, 1):
                continue
            sealed = s + delay <= t
            room = 0 if sealed else 3 - len(row)
            all_means = set()
            for n in range(room+1):
                for extra in product((-1, 1), repeat=n):
                    sample = row + list(extra)
                    all_means.add(F(sum(sample), len(sample)) if sample else F(0))
            # For any fixed owners all still-open sources may independently
            # receive the adversarial extra signs with singleton labels tomorrow.
            # A smaller factor at any time cannot increase any later running peak.
            for a, d in enumerate((-1, 1)):
                j = 2*e.context + a
                def gain(q):
                    scale = stake / max(p, 1-p)
                    return (1+scale*d*(e.action-p)*q) / (1+scale*p*(1-p)*delta)
                wealth[j] *= min(map(gain, all_means))
                peak[j] = max(peak[j], wealth[j])
                if sealed:
                    mature_peak[j] = max(mature_peak[j], wealth[j])
        holders.append((weight, moments, wealth, mature_peak, peak))
    total = sum(x[0] for x in holders)
    if not holders:
        raise ValueError("Impossible assignment")
    mean = [sum(x[0]*x[1][i] for x in holders)/total for i in range(8)]
    minima = [tuple(map(min, zip(*(x[k] for x in holders)))) for k in (2, 3, 4)]
    return total, mean, *minima


class PrefixAudit(unittest.TestCase):
    def test_only_pathwise_history_can_certify_the_ambiguous_example(self):
        result = strict_example()
        self.assertEqual(result["feasible_assignments"], 4)
        self.assertLess(result["max_complete_lower"], BOUND)
        self.assertGreater(result["min_complete_peak"], BOUND)

    def test_assignment_past_peaks_and_penalties_at_every_view(self):
        observed = set()
        for seed in range(12):
            rng = random.Random(seed)
            lag = (2, 4, 6)[seed % 3]
            ctx, wanted = seed % 2, (seed // 2) % 2
            delta = F(1, 4) if seed >= 8 else F(0)
            flow = Flow(delay=lag, decay=.875, hint=.75, stake=.625)
            prefix = Prefix(delay=lag, stake=.625, delta=float(delta))
            old = Prefix(delay=lag, stake=.625, delta=float(delta), include_pending=False)
            hist, arrivals = [], []
            cumulative = 1.
            for s in range(21):
                day, batch = s + 1, []
                # Include a known crossing in each direction. Later ambiguous
                # reactions may only refer to subsequent sources in this test.
                initial = 10 + (seed >= 8) * 2
                if s < initial:
                    e = Exposure(s, ctx, 1, .5, True)
                    batch.append(Reaction(bool(wanted), (s,)))
                elif s < 15:
                    p = rng.choice((0., .25, .5, .75, 1.))
                    e = Exposure(s, rng.randrange(2), int(rng.random() < p), p, 0 < p < 1)
                    refs = tuple(range(max(initial, s-2+(s%2)), s+1))
                    batch.append(Reaction(bool(rng.randrange(2)), refs, rng.choice((*refs, None))))
                else:
                    e = Exposure(s, ctx, 0, 0.)
                hist.append(e)
                arrivals.extend((day, r) for r in batch)
                x = flow.advance(e, batch)
                y = prefix.advance(e, batch)
                z = old.advance(e, batch)
                cumulative *= x.feasible_prior
                target = enumerate_paths(hist, arrivals, lag, F(5, 8), delta, F(7, 8), F(3, 4))
                total, mean, lower, mature_peak, peak = target
                self.assertAlmostEqual(cumulative, float(total), places=11)
                self.assertEqual(prefix.states, x.states)
                for a, b in zip(x.moments, mean, strict=True):
                    self.assertAlmostEqual(a, float(b), places=10)
                for j, minimum in enumerate(lower):
                    self.assertAlmostEqual(x.evidence(j//2, j%2, float(delta)), float(minimum), places=9)
                    self.assertEqual(y[j], peak[j] > BOUND)
                    self.assertEqual(z[j], mature_peak[j] > BOUND)
                    if y[j]:
                        observed.add(j)
                    if x.evidence(j//2, j%2, float(delta)) > float(BOUND):
                        self.assertTrue(y[j])
        self.assertEqual(observed, set(range(4)))

    def test_every_twelve_trial_sequence_against_analytic_counts(self):
        # Two symmetric signs suffice with p=.5, so enumerate every favorable
        # indicator series with a fixed action rather than simulate assignments.
        counts = Counter()
        def walk(i, k, base, alt, crossed):
            if i == 12:
                for s in range(12, 17):
                    wait = Exposure(s, 0, 0, 0.)
                    crossed |= base.advance(wait).lower[1] > float(BOUND)
                    alt.advance(wait)
                counts[k, crossed, alt.crossings[1]] += 1
                return
            for plus in (False, True):
                f, g = copy(base), copy(alt)
                move = Exposure(i, 0, 1, .5, True)
                events = [Reaction(plus, (i,))]
                fired = f.advance(move, events).lower[1] > float(BOUND)
                g.advance(move, events)
                walk(i+1, k+plus, f, g, crossed or fired)
        walk(0, 0, Flow(), Prefix(), False)
        self.assertEqual(counts, analytic_counts(12))
        self.assertEqual(sum(counts.values()), 4096)

    def test_right_censoring_and_sensitivity_are_not_posthoc_fills(self):
        base, uncorr, corrected = Flow(), Prefix(), Prefix(delta=2)
        for i in range(15):
            action = i % 2
            e = Exposure(i, 0, action, .5 if i < 10 else float(action), i < 10)
            # Under a true utility null an action-dependent proxy can still
            # perfectly favor arm 1. Use both actions and keep all repetitions.
            batch = [Reaction(bool(action), (i,))] if i < 10 else []
            snap = base.advance(e, batch)
            fired = uncorr.advance(e, batch)
            self.assertFalse(any(corrected.advance(e, batch)))
            if i == 9:
                self.assertFalse(any(fired))
                self.assertLess(snap.lower[1], 4.)
        self.assertTrue(fired[1])
        self.assertAlmostEqual(snap.evidence(0, 1, 2), 1.)
        self.assertAlmostEqual(snap.radius(0, 1), (1.6/80**.1 - 1)/.3)

    def test_realized_adaptive_randomization_and_stopping_under_a_sharp_null(self):
        # The common signed outcome and its delay vary by day. Actual decisions
        # may depend on previous assignments, but never on the next outcome.
        stopped = true_stopped = 0.
        for actions in product((0, 1), repeat=6):
            f = Flow()
            mass = F(1)
            oracle = F(1)
            observation = None
            for i, a in enumerate(actions):
                p = F(1, 4) if i and actions[i-1] else F(3, 4)
                mass *= p if a else 1-p
                sign = 1 if i % 3 else -1
                oracle *= 1 + F(3, 5) * (a-p)*sign / max(p,1-p)
                batch = [Reaction(bool(s % 3), (s, i) if s < i else (s,))
                         for s in range(i+1) if s + 1 + s%3 == i+1]
                view = f.advance(Exposure(i, 0, a, float(p), True), batch)
                self.assertLessEqual(view.lower[1], float(oracle) + 1e-12)
                if observation is None and ((i >= 2 and a == 0) or i == 5):
                    observation = view.lower[1], float(oracle)
            stopped += float(mass) * observation[0]
            true_stopped += float(mass) * observation[1]
        self.assertAlmostEqual(true_stopped, 1.)
        self.assertLessEqual(stopped, 1.)

    def test_infeasibility_and_resource_limits_never_create_an_alarm(self):
        audit = Prefix(delay=2, limit=1)
        audit.advance(Exposure(0, 0, 0, 0))
        saved = audit.day, audit.peak, audit.states, audit.crossings
        second = Exposure(1, 0, 1, 1)
        for err, batch in ((OverflowError, [Reaction(True, (0, 1))]),
                           (ValueError, [Reaction(True, (1,))]*4),
                           (ValueError, [Reaction(False, (1,), 0)])):
            with self.assertRaises(err):
                audit.advance(second, batch)
            self.assertEqual((audit.day, audit.peak, audit.states, audit.crossings), saved)
        with self.assertRaises(ValueError):
            audit.advance(Exposure(1, 0, 1, .5, False))
        audit.advance(second, [Reaction(True, (0,))]*3)
        with self.assertRaises(ValueError):
            audit.advance(Exposure(2, 0, 0, 0), [Reaction(False, (0,))])


if __name__ == "__main__":
    unittest.main()
