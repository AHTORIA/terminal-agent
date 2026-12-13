"""Hand examples and exhaustive numerical audits. No evaluator or benchmark split."""
from __future__ import annotations

from copy import deepcopy
from itertools import product
import math
import os
from pathlib import Path
import sys
import unittest

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
import numpy as np
import methods as m
from benchmarks.observability.example import example


def tiny(values, drift):
    return dict(query=len(values), drift=drift, max_delay=5, r_min=.625, r_max=.625, reports=[],
                days=[dict(day=t, action=t%2, p=.5, q=.375, can_verify=True, authorized=True, verified=y)
                      for t, y in enumerate(values)])


class ExactTests(unittest.TestCase):
    def test_weighted_distribution(self):
        # Uses unequal probabilities and a skipped day, including clipping at 1.
        centers = np.array([.01,.2,.64,.9])
        drift = np.array([.125,.03125,.25,.5])
        w = np.array([2,1,0,4])
        laws = m._law(centers, drift, w)
        for k, base in enumerate(centers):
            prob = np.minimum(1., base + drift)
            brute = np.zeros(1 + w.sum())
            for bits in product((0, 1), repeat=len(w)):
                brute[w @ bits] += math.prod(p if b else 1-p for b, p in zip(bits, prob))
            np.testing.assert_allclose(laws[k], brute, atol=1e-14)

    def test_exhaustive_two_tail_inversion(self):
        # Enumerate all labels on six days under 450 fixed schedules.
        # Slopes cover both maximal drift directions. Endpoints include 0 and 1.
        outcomes = np.array(list(product((0, 1), repeat=6)))
        for v in (0., .0625):
            predictions = [m.vexact(tiny(y,v)) for y in outcomes.tolist()]
            lo = np.array([p["lo"] for p in predictions])
            hi = np.array([p["hi"] for p in predictions])
            self.assertTrue(np.all(lo <= hi))
            for u, t, s0, s1 in product([0., .125, .5, .875, 1.], [0., .125, .5, .875, 1.],
                                        [-1., 0., 1.], [-1., 0., 1.]):
                probs = np.clip(np.asarray([u if i%2==0 else t for i in range(6)])
                                + v * np.arange(6,0,-1) * np.array([s0,s1]*3), 0., 1.)
                law = np.prod(np.where(outcomes, probs, 1-probs), axis=1)
                self.assertLessEqual(law[lo > t-u].sum(), .05 + 1e-12)
                self.assertLessEqual(law[hi < t-u].sum(), .05 + 1e-12)

    def test_one_or_zero_arm_and_label_free_design(self):
        obs = tiny([None]*12, 1/512)
        pred = m.vexact(obs)
        self.assertEqual([pred[k] for k in ("lo","hi","estimate")], [-1.,1.,0.])
        for j in range(1,12,2):
            obs["days"][j]["verified"] = 0
        pred = m.vexact(obs)
        self.assertLess(pred["hi"], .5)
        self.assertEqual(pred["lo"], -1.)
        # The verified comparator never uses any passive data or its bounds.
        obs.pop("reports")
        obs.pop("r_min")
        self.assertEqual(pred, m.vexact(obs))


class LinkTests(unittest.TestCase):
    def test_capacity_and_probability(self):
        # Event 1 admits days 0,1 and event 2 days 1,2. Forbid using day 1 twice.
        o = tiny([None]*3, 0.)
        o["reports"] = [dict(day=2, y=1, sources=[0,1], hint=1),
                        dict(day=3, y=0, sources=[1,2], hint=1)]
        plan = m._plan(o, {(0,1):0,(1,1):1,(1,0):2,(2,0):3})
        chains = 32768
        assignments = m._assign(plan, np.tile([1.,2.,3.,4.], (chains,1)),
                                np.random.default_rng(937).random((2,chains)))
        self.assertTrue(np.all(assignments[:,1] + assignments[:,2] <= 1))
        # Compatible weights 1*3, 1*4, 2*4. Marginals are 7,8,3,12 divided by 15.
        np.testing.assert_allclose(assignments.mean(0), np.array([7,8,3,12])/15., atol=.01)

    def test_verified_duplicate_does_not_count_twice(self):
        o = tiny([1,0,None,1], 0.)
        p = m._posterior(o)
        o["reports"] = [dict(day=3,y=1,sources=[0,1],hint=1)]
        # Day 1 is verified zero. The forced link to day 0 changes no outcome likelihood.
        np.testing.assert_allclose(p, m._posterior(o), atol=1e-12)

    def test_impossible_conflict_disallowed(self):
        conflict = dict(reports=[dict(day=1,sources=[0],y=0),dict(day=2,sources=[0],y=1)])
        with self.assertRaises(ValueError):
            m._plan(conflict, {(0,0):0,(0,1):1})

    def test_censoring(self):
        o = tiny([None]*6, 0.)
        o["r_min"] = o["r_max"] = .625
        grid = m._grid(o, 5, 1, 1, 1.)
        arms, _ = m._evidence(o, grid, 1)
        # Equal rates cause the unmatched contribution to ignore the outcome.
        for a, (base, _) in enumerate(arms):
            expected = sum(math.log(1-.625 * min(1.,(6-i)/5)) for i in range(a,6,2))
            np.testing.assert_allclose(base, expected, atol=1e-12)

    def test_reproducibility_hints_and_input_immutability(self):
        o = example()
        original = deepcopy(o)
        first = m.linkbayes(o)
        self.assertEqual(o, original)
        for report in o["reports"]:
            report["hint"] = report["sources"][-1]
        m.linkbayes(tiny([0,1,None], .125))
        self.assertEqual(first, m.linkbayes(o))
        self.assertTrue(-1. <= first["lo"] <= first["hi"] <= 1.)


if __name__ == "__main__":
    unittest.main()
