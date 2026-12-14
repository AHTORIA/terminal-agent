"""Hand checks only. No study, development or calibration calls."""
from __future__ import annotations
from pathlib import Path
from fractions import Fraction as F
from itertools import product
import copy
import math
import sys
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.horizon_design import spectral,ambiguity,robust,analysis


def obs(T=256,D=5,v=0.,lo=1.,hi=1.):
    return dict(query=T,max_delay=D,r_min=lo,r_max=hi,drift=v,reports=[],
                days=[dict(day=i,action=i%2,verified=None,p=.5,q=0.) for i in range(T)])


class Design(unittest.TestCase):
    def test_singleton_and_anonymous_separation(self):
        z=obs()
        self.assertEqual(ambiguity.certify(z).conditional,0)
        self.assertEqual(ambiguity.recent(z).conditional,1)
        self.assertEqual(ambiguity.recent(z).random_design,0)
        never=obs(lo=0,hi=0)
        self.assertEqual(ambiguity.certify(never).conditional,1)
        never["days"][0].update(verified=0,q=.125)
        self.assertEqual(ambiguity.certify(never).conditional,F(1,2))
        self.assertEqual(ambiguity.certify(never).random_design,0)

    def test_open_day_can_be_a_partner(self):
        z=obs(v=1/32)
        for i,d in enumerate(z["days"]):
            d["action"]=int(i in (249,252,253))
        pairs=[(248,249),(250,252),(251,253)]
        w=ambiguity.certify(z,pairs)
        self.assertEqual(w.conditional,F(1,2))
        self.assertEqual(ambiguity.certify(z).conditional,F(3,8))
        self.assertEqual(ambiguity.improve(z,open_partners=False)[0].conditional,F(7,16))
        self.assertEqual(ambiguity.improve(z)[0].conditional,F(1,2))
        self.assertEqual(w.random_design,F(5,16))

    def test_pairing_rejects_wrong_intersections(self):
        o=obs(T=9,D=3)
        o["days"][2]["verified"]=1
        for pairs in [[(1,4)],[(6,7),(5,6)],[(2,3)],[(7,8)],[(3,5)]]:
            with self.assertRaises(ValueError):
                ambiguity.certify(o,pairs)

    def test_visibility_only(self):
        o=obs(32,v=1/32,lo=.125,hi=.75)
        o["days"][11]["verified"]=0
        other=copy.deepcopy(o)
        other["days"][11]["verified"]=1
        other["reports"]=[dict(day=3,sources=[1,2],y=1,hint=2)]
        self.assertEqual(ambiguity.recent(o),ambiguity.recent(other))
        self.assertEqual(spectral.design(o),spectral.design(other))
        self.assertEqual(robust.packet(o),robust.packet(other))

    def test_product_law_by_enumeration(self):
        o=obs(6,D=1,v=1/32,lo=.25,hi=.75)
        o["days"][2]["verified"]=1
        plan=spectral.Plan((4,0,1,0,2,0),(.1,.1),False,1)
        for signed in (True,False):
            support,law=spectral.product_law(o,plan,0,grid=8,signed=signed)
            for j in range(9):
                exact=np.zeros(len(support))
                branches=[]
                for day,w in [(0,4),(2,1),(4,2)]:
                    p=min(1,j/8+(6-day)/32)
                    upper=p if day==2 else p*.75
                    lower=((1-p) if day==2 else (1-p)*.25) if signed else 0.
                    branches.append([(w,upper),(0,1.-lower-upper),(-w,lower)])
                for parts in product(*branches):
                    prob=math.prod(p for w,p in parts)
                    if prob:
                        value=sum(w for w,p in parts)
                        exact[list(support).index(value)]+=prob
                np.testing.assert_array_equal(law[j],exact)

    def test_capacity_and_sign(self):
        o=obs(T=4,D=3)
        o["reports"]=[dict(day=2,sources=[0,1],y=1,hint=None),
                       dict(day=3,sources=[0,1],y=1,hint=1)]
        plan=spectral.Plan((3,1,0,0),(.1,.1),False,0)
        self.assertEqual(spectral.thresholds(o,plan),[-2,2])
        self.assertEqual(spectral.thresholds(o,plan,capacity=False),[-6,-2])
        o["days"][0]["verified"]=0
        with self.assertRaises(ValueError):
            spectral.thresholds(o,plan)

    def test_empty_tail_retained_and_saturation_is_observable(self):
        z=obs(lo=.5,hi=.5)
        z["reports"]=[dict(day=i+1,sources=[i],y=i%2,hint=None) for i in range(140)]
        self.assertTrue(spectral.interval(z)["failed"])
        p=spectral.interval(z,cap=True)
        self.assertTrue(p["meta"]["saturated"])
        self.assertEqual(p["hi"],1.)
        z["reports"].pop()
        self.assertEqual(p["lo"],spectral.interval(z)["lo"])
        self.assertFalse(spectral.interval(z,cap=True)["meta"]["saturated"])

    def test_finite_contamination_and_direction(self):
        x=[-.8,.3,.5]
        p=[.04,.92,.04]
        lo,hi,point=robust.minimax(x,p,.5,.02)
        self.assertAlmostEqual(lo,-.3)
        self.assertEqual(hi,.3)
        self.assertEqual(point,.3)
        self.assertAlmostEqual(robust.minimax(x,p,0.,.02)[0],0.)
        for e in [0,.01,.04,.10]:
            for b in [0.,.3,.8]:
                y=robust.minimax(x,p,b,e)
                z=robust.minimax([-v for v in x[::-1]],p[::-1],b,e)
                np.testing.assert_allclose(y,[-z[1],-z[0],-z[2]])

    def test_study_holm(self):
        ps=analysis.holm({"x":.02,"y":.01,"z":.009})
        self.assertEqual(set(ps),set("xyz"))
        for v in ps.values():
            self.assertAlmostEqual(v,.027)


if __name__=="__main__":
    unittest.main()
