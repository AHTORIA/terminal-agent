"""Reference conditional probabilities by enumerating every sign allocation."""
import itertools
import math
import unittest

from core.credit import Block, Cue, Filter, Link, Model
from core.relative import Evidence, RelativeFilter, condition


def demo(signs):
    sources = [(0,0), (1,1), (0,1)]
    rows = []
    for j, yes in enumerate(signs):
        links = []
        for i,(context, action) in enumerate(sources):
            probs = tuple(1.6 if ((a == action) == yes) else .4 for a in range(2))
            links.append(Link(i, .51 if i == j % 3 else .16, probs, probs[::-1]))
        rows.append(Cue(.17, tuple(links)))
    return Block(tuple(c for c,_ in sources), tuple(rows))


def all_signs(n):
    return itertools.product([True, False], repeat=n)


class RelativeTest(unittest.TestCase):
    def test_exact_coefficients_and_tilt_invariance(self):
        for exclusive in (False, True):
            model = Model(exclusive=exclusive)
            n = 5
            values = {s:model.compile(demo(s)).value for s in all_signs(n)}
            for s in values:
                e = condition(model, demo(s), s)
                for i in range(len(model.profiles)):
                    z = sum(w[i] for w in values.values())
                    self.assertAlmostEqual(e.emission(0.)[i], values[s][i]/z, places=12)
                    for bias in (-5., 0., 3.5):
                        ref = values[s][i] * math.exp(bias*sum(s)) / sum(
                            w[i] * math.exp(bias*sum(t)) for t,w in values.items() if sum(t)==sum(s))
                        self.assertAlmostEqual(e.given_count[i], ref, places=12)

    def test_probability_conservation_and_null_exchangeability(self):
        m = Model()
        f = RelativeFilter(m)
        for s in [(True,), (False, True), (False, True, True, True)]:
            f.add(demo(s), s)
        for n in range(6):
            rows = [condition(m, demo(s), s) for s in all_signs(n)]
            for rate in (0.,.12,.5,.9,1.):
                for j in range(len(m.profiles)):
                    self.assertAlmostEqual(sum(r.emission(rate)[j] for r in rows), 1., places=12)
            for k in range(n+1):
                evidence = [math.comb(n,k)*sum(p*q for p,q in zip(row.given_count, f.mixture()))
                            for row in rows if row.r == k]
                self.assertAlmostEqual(sum(evidence)/len(evidence), 1., places=12)

    def test_extremes_and_original_recovery(self):
        m = Model()
        f = RelativeFilter(m)
        direct = Filter(m)
        for s in ((), (True,), (False,)*7, (True,)*5):
            f.add(demo(s), s)
            direct.add(demo(s))
            for c in (0,1):
                self.assertAlmostEqual(f.forecast(c,rate=1.)[0], .5, places=13)
            self.assertEqual(f.log_e, 0.)
        for s in all_signs(4):
            f.add(demo(s), s)
            direct.add(demo(s))
            for c in (0,1):
                self.assertAlmostEqual(f.forecast(c,rate=0.)[0], direct.forecast(c)[0], places=12)
                self.assertAlmostEqual(sum(f.forecast(c)), 1., places=12)
        self.assertAlmostEqual(sum(f.weights), 1., places=12)

    def test_nonidentification_when_one_kind_of_move(self):
        m = Model(shared=1.)
        f = RelativeFilter(m)
        # Same action, identical linked and null mass. Conditional signs are
        # uniform at fixed count even when most ratings are positive.
        for s in all_signs(3):
            cues = []
            for i, yes in enumerate(s):
                a = (1.7,.3) if yes else (.3,1.7)
                cues.append(Cue(.1, (Link(i,.9,a,a[::-1]),)))
            f.add(Block((0,0,0),tuple(cues)), s)
            self.assertAlmostEqual(f.forecast(0,rate=1.)[0], .5)
            self.assertAlmostEqual(f.log_e, 0.)

    def test_rare_hypothesis_recovers_after_balanced_winter(self):
        # 2 x 120 very strong days. Float normalization previously rounded
        # the minority state to zero on day 112, permanently losing it.
        m = Model(hazards=(0.,))
        f, g = Filter(m), RelativeFilter(m)
        for yes in [True]*120 + [False]*121:
            positive = (1.52,.48) if yes else (.48,1.52)
            cues = tuple(Cue(.24,(Link(i,.76,positive,positive[::-1]),)) for i in range(8))
            day = Block((0,)*8,cues)
            f.add(day)
            g.add(day,(yes,)*8)
            if g.days == 240:
                self.assertAlmostEqual(f.forecast(0)[0],.5,places=9)
                self.assertAlmostEqual(g.forecast(0,rate=0.)[0],.5,places=9)
                self.assertLessEqual(f.choose(0,0).margin,0)
        ref = 1/(1+((.24+.76*1.52)/(.24+.76*.48))**8)
        self.assertAlmostEqual(f.forecast(0)[0],ref,places=10)
        self.assertAlmostEqual(g.forecast(0,rate=0.)[0],ref,places=10)

    def test_invalid_evidence_does_not_corrupt_state(self):
        model = Model()
        f = RelativeFilter(model)
        for s in [(), (1, True)]:
            with self.assertRaises(ValueError):
                f.add(demo((True,False)),s)
        with self.assertRaises(ValueError):
            f.add(Block((0,), (Cue(.1,(Link(0,.9,(1.,1.),(.1,2.)),)),)), (True,))
        with self.assertRaises(ValueError):
            f.update(Evidence(0, 0, (1.,), (.1,)))
        self.assertEqual(f.days,0)
        self.assertEqual(f.log_e,0.)
        with self.assertRaises(ValueError):
            f.forecast(-1)


if __name__ == "__main__":
    unittest.main()
