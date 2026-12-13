"""Independent synthetic boundary checks. No R33 dataset operations."""
from __future__ import annotations

import math
import sys
from pathlib import Path
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from experiments.horizon_controls.design import _design, _taper
from experiments.horizon_controls.methods import raw, interval
from experiments.horizon_controls.calibrate import calibration
from benchmarks.horizon_shift import api


def fixture(v=0., r=.5, high=.5, n=0):
    return dict(query=256,max_delay=5,drift=v,r_min=r,r_max=high,
                days=[dict(day=i,action=i%2,p=.5,authorized=True,can_verify=i<n,
                           q=.375 if i<n else 0.,verified=i%2 if i<n else None) for i in range(256)],
                reports=[])


class Check(unittest.TestCase):
    def test_proxy_extreme_reports(self):
        for l,h in ((0.,.25),(.125,.875),(.5,.5),(.875,1.)):
            for u in np.linspace(0,1,23):
                for r0 in (l,h):
                    for r1 in (l,h):
                        x = .5+(u*r1-(1-u)*r0)/(h+l)
                        self.assertLessEqual(abs(x-u),(h-l)/(2*(h+l))+1e-12)

    def test_simplex(self):
        b,p = np.array([0.,.1,.3,.55]),np.array([4.,4.,2.,4.])
        level,w = _taper(b,p)
        self.assertAlmostEqual(float(w.sum()),1.)
        val = float(b@w + 1.645/np.sqrt(2.) * np.sqrt((w*w/p).sum()))
        self.assertAlmostEqual(val,level,places=8)
        for a in range(41):
            for j in range(41-a):
                g = np.array([a,j,40-a-j,0])/40
                self.assertLessEqual(val,float(g@b+1.645/np.sqrt(2.)*np.sqrt((g*g/p).sum()))+1e-12)

    def test_zero_and_small_rates(self):
        for r in (0.,2.**-1074,2.**-62):
            x = _design(fixture(0.,r,r))
            self.assertEqual(x["proxy"],1.)
            self.assertTrue(all(math.isfinite(v) for v in x.values()))
            self.assertFalse(api.normalize(raw(fixture(0.,r,r)))["failed"])

    def test_recent_certainty(self):
        weak = _design(fixture(.002,.125,.875,110))
        recent = _design(fixture(.002,.125,.875,256))
        self.assertLess(recent["proxy"],weak["proxy"])
        self.assertLess(recent["gap"],weak["gap"])

    def test_invariance(self):
        obs = fixture(.002,.125,.875,128)
        obs["reports"] = [dict(day=i+2,sources=[i,i+1],y=i%2,hint=i) for i in range(30,210,7)]
        a = raw(obs)
        for e in obs["reports"]:
            e["hint"] += 1
        self.assertEqual(raw(obs),a)

    def test_calibration(self):
        # Multiple worlds, multiple budgets and a false-assumption cluster.
        rows = [dict(valid=True,cluster=i,delta=float(x)/20,
                     predictions=dict(raw=dict(estimate=0.,failed=False,meta=dict(radius=.5))))
                for i in range(19) for x in (0,i,i//2)]
        rows.append(dict(valid=False))
        c = calibration(rows)
        self.assertEqual((c["clusters"],c["rank"],c["multiplier"]),(19,18,1.7))
        self.assertEqual(interval(.9,.3,2.)["hi"],1.)
        for r in rows[:-1]:
            r["delta"] = 0.
        self.assertEqual(calibration(rows)["multiplier"],1.)

    def test_no_information_counterexample(self):
        p = raw(fixture(0.,0.,0.))
        self.assertFalse(p["lo"]<=1<=p["hi"])


if __name__=="__main__":
    unittest.main()
