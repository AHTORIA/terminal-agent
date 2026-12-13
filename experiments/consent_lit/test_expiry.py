"""Compare calendar expiry to direct rational assignment and completion tables."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
from random import Random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.consent.decision import Exposure, Reaction
from experiments.consent_lit.expiry import Expiry, frontier


def full(history, events, delay, velocity, bias=0, threshold=F(5, 4), stake=F(3, 5)):
    """No posterior, DP, deadline or cached boundary. Evaluate all completions."""
    today = len(history)
    out = [True] * 4
    count = 0
    for origins in product(*[tuple(i for i in r.sources if 1 <= t-i <= delay) for t, r in events]):
        reports = [[] for _ in history]
        for (_, r), i in zip(events, origins, strict=True):
            reports[i].append(1 if r.positive else -1)
        if any(len(group) > 3 for group in reports):
            continue
        outcomes = []
        for i, values in enumerate(reports):
            free = 3 - len(values) if today - i < delay else 0
            outcomes.append({F(sum(values) + 2*k - n, n + len(values)) if n + len(values) else F(0)
                             for n in range(free + 1) for k in range(n+1)})
        for q in product(*outcomes):
            count += 1
            wealth = [F(1)] * 4
            accepted = [False] * 4
            for move, value in zip(history, q, strict=True):
                p = F(move.probability)
                if 0 < p < 1:
                    rate = min(2, bias + 2 * velocity * (today - move.day))
                    for a in (0, 1):
                        index = 2 * move.context + a
                        delta = stake * (2*a-1) * (move.action-p) * value / max(p, 1-p)
                        wealth[index] *= (1 + delta) / (1 + stake * min(p, 1-p) * rate)
                        if wealth[index] > threshold:
                            accepted[index] = True
            out = [x and y for x, y in zip(out, accepted)]
    if not count:
        raise ValueError("No feasible path")
    return tuple(out)


def trial(day, p=.5, a=1, c=0):
    return Exposure(day, c, a, p, 0 < p < 1)


def event(sign, *sources):
    return Reaction(sign, sources, sources[-1])


class TestExpiry(unittest.TestCase):
    def test_every_completion(self):
        rng = Random(1207)
        cases = 0
        for i in range(24):
            params = dict(delay=2, velocity=F(i % 5, 50), bias=F(i % 3, 20),
                          threshold=F(5+i%11, 4))
            dp = Expiry(horizon=8, **params)
            history = []
            events = []
            for t in range(1, 8):
                a = rng.randrange(2)
                p = rng.choice((.25, .5, F(2, 3), a))
                m = trial(t-1, p, a, rng.randrange(2))
                new = []
                if t > 1 and rng.random() < .7:
                    new.append(event(bool(rng.getrandbits(1)), t-2, t-1))
                if rng.random() < .4:
                    new.append(event(bool(rng.getrandbits(1)), t-1))
                history.append(m)
                events.extend((t, r) for r in new)
                got = dp.advance(m, new)
                self.assertEqual(got, full(history, events, **params))
                cases += 1
        self.assertEqual(cases, 168)

    def test_two_incomparable_witnesses_are_both_necessary(self):
        params = dict(velocity=F(2, 25), threshold=F(5, 4), delay=2)
        dp = Expiry(horizon=8, **params)
        events = {2: [event(True, 0, 1), event(False, 1)],
                  4: [event(True, 3)], 5: [event(True, 4)]}
        history = []
        observed = []
        for t in range(1, 7):
            m = trial(t-1, p=1 if t in (3, 6) else .5)
            history.append(m)
            new = events.get(t, [])
            observed.extend((t, r) for r in new)
            got = dp.advance(m, new)
            self.assertEqual(got, full(history, observed, **params))
            if t == 3:
                self.assertEqual(dp._nodes[0][1], ((F(16, 25), 5), (F(1), -1)))
                self.assertFalse(got[1])
            if t == 6:
                self.assertFalse(got[1])
                # The first path no longer crosses today. The other path does.
                # At t=6 the high-capital path is now dominated and pruned.
                self.assertEqual(dp._nodes[0][1], ((F(1024, 625), 5),))
                forced = [(2, event(True, 1)), *observed[1:]]
                self.assertTrue(full(history, forced, **params)[1])
        self.assertEqual(dp.width, 2)

    def test_strict_boundary_and_next_day(self):
        for k, answer in ((F(8, 5), False), (F(8, 5)-F(1, 10**30), True)):
            dp = Expiry(horizon=4, delay=1, velocity=0, threshold=k)
            self.assertEqual(dp.advance(trial(0), [event(True, 0)])[1], answer)
            self.assertEqual(dp.advance(trial(1, 1))[1], answer)

    def test_no_backfill_of_pending_predictions(self):
        dp = Expiry(horizon=5, velocity=0, delay=2, threshold=F(5, 4))
        self.assertFalse(dp.advance(trial(0), [event(True, 0)])[1])
        self.assertTrue(dp.advance(trial(1, p=1))[1])
        self.assertTrue(dp.advance(trial(2, p=1))[1])
        self.assertEqual(dp._nodes[0][1], ((F(8, 5), 4),))

    def test_unauthorized_infeasible_and_limits_fail_closed(self):
        for move in (trial(1), Exposure(0, 1, 1, .5, False), Exposure(0, 0, 1, 0, False)):
            with self.assertRaises(ValueError):
                Expiry(horizon=6, velocity=0).advance(move)
        for batch in ([event(True, 0)]*4, [event(True, 1)], [event(1, 0)],
                      [event(True, 0, 0)]):
            dp = Expiry(horizon=6, velocity=0)
            with self.assertRaises(ValueError):
                dp.advance(trial(0), batch)
            self.assertEqual(dp.day, 0)
        dp = Expiry(horizon=3, velocity=0, limit=1)
        dp.advance(trial(0))
        with self.assertRaises(OverflowError):
            dp.advance(trial(1), [event(True, 0, 1)])
        dp.advance(trial(1))
        with self.assertRaises(ValueError):
            dp.advance(trial(2))
        self.assertEqual(dp.states, 1)

    def test_reduction(self):
        self.assertEqual(frontier([(1, 5), (0, 8), (1, 3), (2, 6), (3, 2), (4, 2)]),
                         ((0, 8), (1, 3), (3, 2)))
        with self.assertRaises(ValueError):
            frontier([])


if __name__ == "__main__":
    unittest.main()
