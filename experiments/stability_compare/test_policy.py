"""R21 self-contained numerical and protocol checks. No datasets or generators."""
from fractions import Fraction as F
from itertools import product
from math import fsum, isfinite, log
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

if __package__:
    from . import policy as p
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import policy as p


EMPTY = ((), ())
UP = (((0, 1),), ((True, (0,), 0),))
DOWN = (((0, 1),), ((False, (0,), 0),))
MIXED = (((0, 1), (1, 0), (0, 0)),
         ((True, (0, 1), 0), (False, (1, 2), None), (True, (0,), None), (True, (), None)))
MAXIMUM = (((0, 0), (1, 1), (1, 0), (1, 0), (1, 1)), (
    (True, (0,), 0), (False, (0, 1), 0), (True, (0, 1, 2), 1), (True, (1, 2, 3), None),
    (False, (2, 3, 4), None), (True, (3, 4), 4), (False, (3, 4), 4), (False, (4,), 4)))
TRACE = (MIXED, EMPTY, UP, MAXIMUM, DOWN, MIXED, EMPTY)


def _batch(history, kind):
    """Independent reference with explicit day parameters and exact rationals.

    Half-life one. Solve a full augmented system by pivoted Gauss-Jordan.
    These histories use only dyadic weights and have no gaps in slot positions.
    """
    days = [i for i, rows in enumerate(history) if rows and kind != "raw"]
    positions = [] if kind == "raw" else list(range(int(kind == "within"), max(map(len, history))))
    n = 2+len(positions)+len(days)
    a = [[F() for _ in range(n+1)] for _ in range(n)]
    a[0][0] = a[1][1] = F(2)
    a[0][1] = a[1][0] = F(-1)
    if kind == "soft":
        for j in range(len(positions)):
            a[2+j][2+j] = F(2)
        for k, day in enumerate(days):
            a[2+len(positions)+k][2+len(positions)+k] = F(1, 2**(len(history)-1-day))
    for t, rows in enumerate(history):
        for j, (w, x, y, z) in enumerate(rows):
            v = [F(x), F(y)] + [F(int(k == j)) for k in positions] + [F(int(t == k)) for k in days]
            for i in range(n):
                for k in range(n+1):
                    a[i][k] += F(w, 2**(len(history)-1-t))*v[i]*(v[k] if k < n else F(z))
    for i in range(n):
        piv = max(range(i, n), key=lambda j: abs(a[j][i]))
        a[i], a[piv] = a[piv], a[i]
        a[i] = [v/a[i][i] for v in a[i]]
        for j in range(n):
            if j != i:
                a[j] = [x-a[j][i]*y for x, y in zip(a[j], a[i])]
    out = [0.] * p.SIZE
    for i, j in enumerate([0, 1]+[2+k for k in positions]):
        out[j] = float(a[i][-1])
    return tuple(out)


class Protocol(unittest.TestCase):
    def test_prefix_and_current_session_secrecy(self):
        decisions, scores = p.measure(TRACE)
        self.assertEqual(decisions, p.predict(iter(TRACE)))
        self.assertEqual(set(decisions), set(scores))
        self.assertEqual(len(scores), 10)
        self.assertTrue(all(name.startswith("r21x_") for name in scores))
        for end in range(len(TRACE)+1):
            a, b = p.measure(TRACE[:end])
            for key in decisions:
                self.assertEqual(a[key], decisions[key][:end])
                self.assertEqual(b[key], scores[key][:end])
            if end < len(TRACE):
                suffix = (DOWN,)*3 if TRACE[end] != DOWN else (UP,)*3
                a, b = p.measure(TRACE[:end]+suffix)
                for key in decisions:
                    self.assertEqual(a[key][:end+1], decisions[key][:end+1])
                    self.assertEqual(b[key][:end+1], scores[key][:end+1])
        for key in scores:
            self.assertEqual(decisions[key][0], (0, 0))
            self.assertEqual(scores[key][0], (0., 0.))
            for t, pair in enumerate(scores[key]):
                self.assertIsInstance(pair, tuple)
                self.assertEqual(len(pair), 2)
                for c, x in enumerate(pair):
                    self.assertTrue(-1 <= x <= 1)
                    old = decisions[key][t-1][c] if t else 0
                    self.assertEqual(decisions[key][t][c], old if x == 0 else int(x > 0))

    def test_forecast_before_next(self):
        seen = []
        original = p._Panel.scores

        def record(panel):
            seen.append("forecast")
            return original(panel)

        def one_pass():
            for day in TRACE:
                self.assertEqual(seen[-1], "forecast")
                seen.append("reveal")
                yield day

        with patch.object(p._Panel, "scores", record):
            p.measure(one_pass())
        self.assertEqual(seen, ["forecast", "reveal"]*len(TRACE)+["forecast"])

    def test_orientation_context_and_silence(self):
        _, original = p.measure(TRACE)
        for swap, flip in product((0, 1), repeat=2):
            other = [(tuple((c ^ swap, a ^ flip) for c, a in moves), cues) for moves, cues in TRACE]
            _, altered = p.measure(other)
            for k, pairs in original.items():
                for pair, changed in zip(pairs, altered[k]):
                    for c in range(2):
                        self.assertAlmostEqual(changed[c], pair[c ^ swap]*(1-2*flip), places=11)
        ignored = (UP[0], ((False, (), None), (True, (), 0)))
        self.assertEqual(p.measure((UP, EMPTY, DOWN)), p.measure((UP, ignored, DOWN)))
        acts, _ = p.measure([UP, UP, DOWN, DOWN, DOWN, EMPTY])
        self.assertEqual([x[0] for x in acts["r21x_ogd"]], [0, 1, 1, 1, 1, 0])

    def test_reject_bad_inputs(self):
        invalid = (UP[0]*6, UP[1])
        bad = [(True, (1,), None), (False, (0, 0), None), (True, (0,), 2),
               (1, (0,), None), (True, (-1,), None), (True, (False,), None)]
        cases = [invalid, (UP[0], UP[1]*9), (((0, 2),), UP[1]), (((1,),), UP[1])]
        for day in cases+[(UP[0], (cue,)) for cue in bad]:
            with self.subTest(day=day), self.assertRaises(ValueError):
                p.measure([day])

    def test_no_reversal_on_silence(self):
        trace = (UP,)*12 + (DOWN,)*3 + (EMPTY,)*65
        internal = p._Panel()
        before = []
        for day in trace:
            before.append(internal.scores()["r21x_ridge"][0])
            internal.observe(*day)
        self.assertLess(before[15], 0.)
        self.assertGreater(before[-1], 0.)  # regression witness without the output guard
        decisions, scores = p.measure(trace)
        for name, seq in decisions.items():
            self.assertEqual(set(seq[15:]), {seq[15]})
            for prev, next_ in zip(scores[name][15:], scores[name][16:]):
                for a, b in zip(prev, next_):
                    self.assertGreaterEqual(a*b, 0.)
                    self.assertLessEqual(abs(b), abs(a))
        self.assertAlmostEqual(scores["r21x_ridge"][-1][0], scores["r21x_ridge"][15][0]/16)

    def test_numerical_stress_and_gaps(self):
        trace = (MAXIMUM, MIXED)*90 + (EMPTY,)*500 + (MAXIMUM, UP, DOWN)
        _, scores = p.measure(trace)
        for pairs in scores.values():
            self.assertEqual(len(pairs), len(trace))
            self.assertTrue(all(isfinite(x) and abs(x) <= 1 for pair in pairs for x in pair))
        self.assertEqual(scores["r21x_project"][180], scores["r21x_project"][680])


class Algebra(unittest.TestCase):
    def test_weight_capacity_and_sign_invariance(self):
        for moves, cues in TRACE:
            rows = p._rows(moves, cues)
            other = p._rows(moves, [(not y, eligible, hint) for y, eligible, hint in cues])
            self.assertEqual([r[:-1] for r in rows], [r[:-1] for r in other])
            self.assertTrue(all(0 < w <= 1 and abs(a)+abs(b) <= 1+1e-12 for w, a, b, _ in rows))
            self.assertLessEqual(sum(r[0] for r in rows), len(moves)+1e-12)
        # Two distinct signatures compete for one source. An independent
        # source keeps its entire weight.
        day = (((0, 1), (1, 1)), ((True, (0,), 0), (False, (0,), None), (True, (1,), 1)))
        self.assertEqual([r[0] for r in p._rows(*day)], [.5, .5, 1.])
        for n in range(1, 9):
            repeated = (UP[0], UP[1]*n)
            self.assertAlmostEqual(fsum(r[0] for r in p._rows(*repeated)), 1.)
            self.assertAlmostEqual(fsum(r[0] for r in p._rows(*repeated, cap=False)), n)
        example = p._rows(((0, 1), (1, 1)), ((True, (0, 1), 0),))[0]
        self.assertAlmostEqual(example[1]/example[2], 6*.78)

    def test_against_full_batch_rational_system(self):
        history = (
            ((F(1), 1, 0, 1), (F(1, 2), .5, -.5, -1), (F(1), 0, 1, -1)), (),
            ((F(1, 2), -1, 0, 1), (F(1), 0, -1, 1)),
            ((F(1), 1, 0, -1),), ((F(1, 2), 0, -1, -1), (F(1), -.25, .75, 1)))
        for kind in ("soft", "within", "raw"):
            est = p._Ridge(kind, (1,))
            for t, rows in enumerate(history, 1):
                est.observe(rows)
                for got, expected in zip(est.coeffs[0], _batch(history[:t], kind)):
                    self.assertAlmostEqual(got, expected, places=12)

    def test_proportional_replication_and_lost_position_information(self):
        # First and third cues disagree but have exactly the same signature.
        moves = ((0, 1), (1, 0), (1, 1))
        a = (True, (0, 1), 0)
        b = (True, (1, 2), None)
        c = (False, (0, 1), 0)
        plain = (moves, (a, b, c))
        repeated = (moves, (a, a, a, b, b, c, c, c))
        common = (MIXED, UP, MAXIMUM)
        _, original = p.measure(common+(plain,)*6+(MIXED, DOWN, EMPTY))
        _, altered = p.measure(common+(repeated,)*6+(MIXED, DOWN, EMPTY))
        for k in ("r21x_ridge", "r21x_fixed", "r21x_fast", "r21x_slow", "r21x_project"):
            for u, v in zip(original[k], altered[k]):
                for x, y in zip(u, v):
                    self.assertAlmostEqual(x, y, places=11)
        self.assertNotEqual(original["r21x_ordered"], altered["r21x_ordered"])
        # A change of time order inside one signature is invisible after compaction.
        _, reversed_scores = p.measure(common+((moves, (c, b, a)),)*6+(MIXED, DOWN, EMPTY))
        self.assertEqual(original["r21x_ridge"], reversed_scores["r21x_ridge"])
        self.assertNotEqual(original["r21x_ordered"], reversed_scores["r21x_ordered"])

    def test_compaction_removes_only_constant_variance_if_position_is_tied(self):
        rows = p._rows(*MAXIMUM)
        compact = p._compact(rows, MAXIMUM[1])
        self.assertEqual(len(compact), 7)
        estimates = [(0.,)*p.SIZE, (.3, -.7)+(.2,)*8, (.6, .8)+(-.5,)*8]
        # A constant slot intercept makes its value identical in each bucket.
        gaps = [p._loss(b, rows) - p._loss(b, compact) for b in estimates]
        self.assertGreater(gaps[0], 0.)
        self.assertAlmostEqual(max(gaps), min(gaps), places=12)

    def test_repeated_slot_sign_threshold(self):
        for independent, copies in ((2, 3), (2, 6), (3, 4), (3, 5)):
            day = (((0, 1),)*(independent+1),
                   tuple((True, (i,), i) for i in range(independent))
                   + ((False, (independent,), independent),)*copies)
            rows = p._rows(*day)
            compact = p._compact(rows, day[1])
            self.assertEqual(len(compact), independent+1)
            for mass in (.25, 1., 3., 4., 9., 20., 60.):
                # H identical days, allowing fractional mass. For one context,
                # the other slope equals half the first and its profiling adds 1/2.
                def closed_form(weights):
                    k = [2*mass*w/(2+mass*w) for w, *_ in weights]
                    signed = fsum(v*row[-1] for v, row in zip(k, weights))
                    return signed/(1.+1.5/mass+1.5/fsum(k))/fsum(k)
                for data in (rows, compact):
                    stats = [[mass*x for x in row] for row in p._terms(data, "soft")]
                    b = p._solve(stats, "soft")
                    self.assertAlmostEqual(b[0], closed_form(data), places=11)
                    self.assertAlmostEqual(b[1], b[0]/2, places=11)
                threshold = 2*copies*(independent-1)/(copies-independent)
                if mass != threshold:
                    self.assertEqual(closed_form(rows) < 0, mass > threshold)
                self.assertGreater(closed_form(compact), 0)

    def test_strict_position_and_day_elimination(self):
        base = (((0, 1), (0, 0)), ((True, (0,), 0), (False, (1,), 1)))
        flip = (((0, 0), (0, 1)), ((False, (0,), 0), (True, (1,), 1)))
        _, same = p.measure((base,)*20+(EMPTY,))
        _, crossed = p.measure((base, flip)*10+(EMPTY,))
        self.assertEqual(set(same["r21x_within"]), {(0., 0.)})
        self.assertGreater(crossed["r21x_within"][-1][0], .8)
        original, shifted = p._Ridge("within"), p._Ridge("within")
        for t, day in enumerate(TRACE):
            rows = p._rows(*day)
            original.observe(rows)
            shifted.observe([(w, a, b, y+(t-1)*.4+(.3*j-.5))
                             for j, (w, a, b, y) in enumerate(rows)])
            for u, v in zip(original.coeffs, shifted.coeffs):
                for a, b in zip(u[:2], v[:2]):
                    self.assertAlmostEqual(a, b, places=11)

    def test_discounted_proxy_regret(self):
        alpha, eta = 2**(-1/16), 4.
        for bits in product((0, 1), repeat=6):
            est = p._Ridge()
            totals = [0.] * len(p.HALVES)
            spent = penalty = 0.
            for bit in bits:
                rows = p._rows(*(MIXED if bit else MAXIMUM))
                losses = [p._loss(b, rows) for b in est.coeffs]
                weights = est.meta.weights()
                totals = [alpha*z+ell for z, ell in zip(totals, losses)]
                spent = alpha*spent+sum(w*ell for w, ell in zip(weights, losses))
                penalty = alpha*penalty+eta*(max(losses)-min(losses))**2/8
                self.assertLessEqual(spent-min(totals), log(len(totals))/eta+penalty+1e-12)
                est.observe(rows)

    def test_projected_path_regret_exhaustive(self):
        rho = .5
        for signals in product((-1., 0., 1.), repeat=5):
            policy = p._Project()
            reward, penalty = 0., 0.
            for g in signals:
                scores = policy.states[0]
                reward += g*policy.forecast()[0]
                penalty += rho*((max(scores)-min(scores))*g)**2/8
                policy.observe([(1., g, 0., 1.)])
            for target in product((-1., 1.), repeat=len(signals)):
                path = sum(abs(x-y) for x, y in zip(target, target[1:]))
                energy = sum(g*g for g in signals)
                ceiling = min((1+4*path)/(2*r)+r*energy/2 for r in p.STEPS)
                regret = sum(g*u for g, u in zip(signals, target))-reward
                self.assertLessEqual(regret, ceiling+log(len(p.STEPS))/rho+penalty+1e-12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
