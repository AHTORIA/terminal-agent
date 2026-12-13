"""Independent finite checks of the comparison, matching, rounding and proof invariants."""
from __future__ import annotations

import copy
from fractions import Fraction as F
from itertools import product, permutations
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from benchmarks.observability.example import example
from benchmarks.observability.api import normalize
from experiments.partial_feedback import frontier as f, envelope as e


def world(actions, checked, messages, r=(.25,.75), drift=0., D=1):
    days = [dict(day=i,action=a,p=.5,q=.5,can_verify=True,authorized=True,verified=checked.get(i))
            for i,a in enumerate(actions)]
    return dict(days=days,reports=messages,r_min=r[0],r_max=r[1],drift=drift,
                query=len(actions),max_delay=D)


def independent_tail(distributions, weights, threshold):
    prob = F(0)
    for outcomes in product(*(d.keys() for d in distributions)):
        if sum(a*b for a,b in zip(outcomes,weights)) < threshold:
            continue
        term = F(1)
        for d,y in zip(distributions,outcomes):
            term *= d[y]
        prob += term
    return prob


class Checks(unittest.TestCase):
    def test_assignment_minimum_and_relaxation_for_every_sign(self):
        for mode,sign in product(("positive","signed"),(1,-1)):
            o = example()
            o["max_delay"] = 1  # All windows closed in the algebraic matching test.
            design = f.choose(o,mode)
            fixed,cost,relaxed = f.feasible_costs(o,design,sign)
            brute = min(fixed+sum(cost[i,j] for i,j in enumerate(assign))
                        for assign in permutations(range(6),3))
            self.assertEqual(f.lower_score(o,design,sign),brute)
            self.assertLessEqual(fixed+relaxed,brute)
            self.assertLessEqual(f.lower_score(o,design,sign,"blind"),brute)
            self.assertLessEqual(brute,f.lower_score(o,design,sign,"hint"))

    def test_capacity_can_strictly_increase_the_evidence(self):
        # Three reported successes cannot all be charged to the same day with action 0.
        o = world([0,1,1,0,1],{},[dict(day=3,y=1,sources=[0,1,2],hint=0) for _ in range(3)],D=3)
        design = f.choose(o,"positive")
        self.assertGreater(f.lower_score(o,design,1), f.lower_score(o,design,1,"relaxed"))

    def test_earliest_and_latest_source_edges(self):
        o = example()
        d = f.choose(o,"positive")
        fixed,cost,_ = f.feasible_costs(o,d,1)
        self.assertEqual(fixed,0)
        self.assertEqual(set(d.arms[0]+d.arms[1]), {0,1,3})
        self.assertEqual(cost[0,0],0.)
        self.assertTrue(np.isinf(cost[1,0]))
        self.assertEqual(cost[2,5],0.)
        self.assertTrue(np.isinf(cost[2,3]))

    def test_dominated_tail_against_independent_rational_enumeration(self):
        o = world([0,1,0,1],{0:0,1:1},[],drift=1/32)
        for variant in ("positive","signed"):
            d = f.choose(o,variant)
            laws = [f.dominating_mass(o,d,a,4) for a in (0,1)]
            for t in (-3,-1,0,1,2,3,5,8):
                table = f.tail_table(laws,t)
                for i,j in product(range(5),repeat=2):
                    dist, scales = [], []
                    for day in o["days"]:
                        a = day["action"]
                        x = min(F(1),F((i,j)[a],4)+F(4-day["day"],32))
                        known = day["verified"] is not None
                        plus = x if known else x*F(3,4)
                        minus = (1-x)*(F(1) if known else F(1,4)) if variant == "signed" else F(0)
                        dist.append({-1:minus,0:1-minus-plus,1:plus})
                        scales.append(d.weights[a])
                    prob = independent_tail(dist,scales,t)
                    self.assertAlmostEqual(float(prob), float(table[i,j]), places=13)
                self.assertTrue((np.diff(table,axis=0)>=-1e-14).all())
                self.assertTrue((np.diff(table,axis=1)>=-1e-14).all())

    def test_confidence_bound_no_report_and_reversed_direction(self):
        o = world([0,1,0,1],{},[],r=(.125,.75))
        got = e.combine(o,share=.05)
        self.assertEqual((got["lo"],got["hi"]),(-1.,1.))
        o = world([0,1]*20,{i:int(i%2==1) for i in range(40)},[])
        one = e.combine(o,share=.05)
        self.assertGreater(one["lo"],0.)
        for d in o["days"]:
            d["verified"] = 1-d["verified"]
        two = e.combine(o,share=.05)
        self.assertEqual((one["lo"],one["hi"]),(-two["hi"],-two["lo"]))

    def test_data_do_not_select_the_design(self):
        o = example()
        b = copy.deepcopy(o)
        b["reports"] = []
        for row in b["days"]:
            if row["verified"] is not None:
                row["verified"] ^= 1
        for v in ("audit","positive","signed","select"):
            self.assertEqual(f.choose(o,v), f.choose(b,v))
        self.assertEqual(e.select_share(o),e.select_share(b))

    def test_mirror_indistinguishability_and_no_input_mutation(self):
        o=example()
        p=copy.deepcopy(o)
        v = normalize(e.combine(o,share=.05))
        self.assertFalse(v["failed"])
        self.assertEqual(o,p)
        for msg in p["reports"]:
            msg["hint"] = msg["sources"][-1]
        self.assertEqual(v,normalize(e.combine(p,share=.05)))

    def test_exact_enumeration_with_action_dependent_reporting_and_known_sources(self):
        # Enumerate actual observed packets for 4 days, conditional on actions & audit mask.
        # Unknown days can be absent, reported as 0 or reported as 1. The
        # audited days' passive packets integrate out with known links.
        actions = [0,1,0,1]
        for u0,u1 in ((F(1,4),F(3,4)), (F(2,5),F(2,5)),(F(7,8),F(1,8))):
            truth = float(u1-u0)
            mass = F(0)
            miss = [F(0), F(0)]
            for v0, v1, *packet in product((0,1), (0,1), (None,0,1), (None,0,1)):
                weight = (u0 if v0 else 1-u0)*(u1 if v1 else 1-u1)
                reports = []
                for i,y in enumerate(packet,2):
                    a = actions[i]
                    mu = (u0,u1)[a]
                    r1,r0 = (F(3,4),F(1,4)) if a else (F(1,4),F(3,4))
                    weight *= {0:(1-mu)*r0,1:mu*r1,None:1-(1-mu)*r0-mu*r1}[y]
                    if y is not None:
                        reports.append(dict(day=i+1,y=y,sources=[i],hint=i))
                o = world(actions,{0:v0,1:v1},reports)
                ans = e.combine(o,share=.05,grid=32)
                self.assertFalse(ans.get("failed"))
                mass += weight
                miss[0] += weight * int(ans["lo"]>truth)
                miss[1] += weight * int(ans["hi"]<truth)
            self.assertEqual(mass,F(1))
            self.assertLessEqual(max(miss),F(1,20))

    def test_exhaustive_false_hints_with_open_and_closed_windows(self):
        # Marginalize the unobserved outcomes exactly. All reports arrive
        # the next day but the given maximum delay is two days. The last
        # day can explain a report and cannot be treated as closed.
        actions=[0,1]*3
        truths=[(F(9,10),F(1,10)),(F(1,2),F(1,2)),(F(1,10),F(9,10))]
        totals=[[F(0)]*4 for t in truths]
        for packet in product((None,0,1),repeat=6):
            messages=[dict(day=i+1,y=y,sources=[i-1,i] if i else [i],hint=max(0,i-1))
                      for i,y in enumerate(packet) if y is not None]
            o=world(actions,{},messages,r=(.5,.75),D=2)
            pred=e.combine(o,share=.05,grid=32)
            self.assertFalse(pred.get("failed"))
            for j,(u0,u1) in enumerate(truths):
                prob=F(1)
                for i,y in enumerate(packet):
                    a=actions[i]
                    mu=(u0,u1)[a]
                    r1,r0=(F(3,4),F(1,2)) if a else (F(1,2),F(3,4))
                    prob*={0:(1-mu)*r0,1:mu*r1,None:1-(1-mu)*r0-mu*r1}[y]
                a,b=pred["lo"],pred["hi"]
                for z,v in enumerate([1,int(a>u1-u0),int(b<u1-u0),int(b-a<2)]):
                    totals[j][z]+=prob*v
        self.assertEqual(totals,[
            [1, F(135567,51200000),0,F(16875531,51200000)],
            [1, F(243,32768),F(1,1024),F(8515,16384)],
            [1, 0,F(11681,6400000),F(28678259,51200000)]])
        for mass,left,right,informative in totals:
            self.assertEqual(mass,1)
            self.assertLessEqual(max(left,right),F(1,20))
            self.assertGreater(max(left,right),0)
            self.assertGreater(informative,0)

    def test_tiny_retention_never_wraps_or_divides_by_zero(self):
        for r in (2.**-62,2.**-70,2.**-750,2.**-1074):
            for i in (0,1):
                o=world([0,1]*128,{i:1},[],r=(r,r),D=5)
                d=f.choose(o,"positive")
                self.assertLessEqual(max(d.weights),10000**2)
                for arm in (0,1):
                    support,_=f.dominating_mass(o,d,arm,4)
                    self.assertTrue((np.diff(support)>0).all())
                self.assertFalse(normalize(e.combine(o,share=.05))["failed"])

    def test_missing_arm_and_impossible_message(self):
        o=world([0]*10,{},[],r=(0.,0.))
        self.assertEqual(e.combine(o,share=.05)["hi"],1.)
        self.assertEqual(f.choose(o,"positive").mode,"audit")
        o=world([0,1],{0:0},[dict(day=1,y=1,sources=[0],hint=0)])
        with self.assertRaises(ValueError):
            e.combine(o,share=.05)


if __name__ == "__main__":
    unittest.main()
