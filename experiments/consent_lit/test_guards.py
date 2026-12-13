"""Additional state and numerical tests. Mathematical inputs only."""
from fractions import Fraction as F
from math import nextafter
import unittest

from .audit_prefix import BOUND, Exposure, Reaction
from .prefix import Prefix
from .test_prefix import enumerate_paths


class AdditionalGuards(unittest.TestCase):
    def test_removing_stale_origins_cannot_use_the_hint_to_discard_open_origins(self):
        # Twenty-four six-echo ambiguous graphs around a nine-positive prefix.
        # Some paths cross before a later negative sign or capacity conflict.
        cases, crossed, never = 0, 0, 0
        for seed in range(24):
            context, d = seed % 2, (seed//2) % 2
            audit, reversed_hint = Prefix(), Prefix()
            moves, arrivals = [], []
            for i in range(18):
                day = i+1
                e = Exposure(i, context, 1, .5 if i < 12 else 1., i < 12)
                batch = []
                if i < 9:
                    batch.append(Reaction(bool(d), (i,)))
                if day in (12, 13):
                    for b in range(3):
                        number = 3*(day-12)+b
                        alternative = 9+(b+1+day%2)%3
                        # Candidate day 0 is impossible despite being the hint.
                        refs = (0, *sorted((9+b, alternative)))
                        positive = bool(d) ^ bool((seed*13 >> number) & 1)
                        batch.append(Reaction(positive, refs, 0))
                moves.append(e)
                arrivals.extend((day, r) for r in batch)
                result = audit.advance(e, batch)
                opposite = (Reaction(r.positive, r.sources, r.sources[-1]) for r in batch)
                self.assertEqual(reversed_hint.advance(e, opposite), result)
                self.assertEqual(reversed_hint.states, audit.states)
                if day in (13, 15, 18):
                    _, _, _, _, peak = enumerate_paths(
                        moves, arrivals, 6, F(3, 5), F(0), F(1), F(7, 10))
                    self.assertEqual(result, tuple(x > BOUND for x in peak))
                    cases += 1
                    crossed += result[2*context+d]
                    never += not result[2*context+d]
        self.assertEqual(cases, 72)
        self.assertGreater(crossed, 0)
        self.assertGreater(never, 0)

    def test_invalid_input_after_alarm_is_still_an_error(self):
        audit = Prefix(delay=1)
        for i in range(10):
            audit.advance(Exposure(i, 0, 1, .5, True), (Reaction(True, (i,)),))
        self.assertTrue(audit.crossings[1])
        old = audit.day, audit.peak, audit.states, audit.crossings
        with self.assertRaises(ValueError):
            audit.advance(Exposure(10, 0, 1, 1), [Reaction(True, (10,))]*4)
        self.assertEqual(old, (audit.day, audit.peak, audit.states, audit.crossings))
        self.assertTrue(audit.advance(Exposure(10, 0, 1, 1))[1])

    def test_strict_boundary_and_conservative_rounding(self):
        # Small test thresholds serve purely to exercise arithmetic, never to
        # count empirical achievements at a more lenient significance level.
        for boundary in (1.5, nextafter(1.5, 2.)):
            a = Prefix(stake=.5, threshold=boundary, delay=1)
            self.assertFalse(a.advance(Exposure(0, 0, 1, .5, True), [Reaction(True, (0,))])[1])
        a = Prefix(stake=.5, threshold=1.5-1e-12, delay=1)
        self.assertTrue(a.advance(Exposure(0, 0, 1, .5, True), [Reaction(True, (0,))])[1])

    def test_missing_and_duplicated_signs_share_one_source_bet(self):
        for reps in (1, 2, 3):
            a = Prefix(delay=1)
            for i in range(10):
                flags = a.advance(Exposure(i, 1, 0, .5, True), [Reaction(True, (i,))]*reps)
                self.assertEqual(flags, (False, False, i == 9, False))
        silent = Prefix(delay=1)
        for i in range(24):
            self.assertFalse(any(silent.advance(Exposure(i, 1, 1, .5, True))))


if __name__ == "__main__":
    unittest.main()
