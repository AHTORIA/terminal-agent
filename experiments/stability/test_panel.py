"""Tests use small hand-written examples only. No access to evaluation worlds."""
from itertools import product
import json
from math import atanh, tanh
from pathlib import Path
import random
import sys
import unittest

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import panel
from stability import matched
from stability.recourse import Retract, regret
from core.credit_bounds import Observation

PLAN=json.loads((HERE/"thresholds.json").read_bytes())
A=(((0,1),(1,0)),((True,(0,1),0),(False,(1,),1)))
B=(((0,0),),((False,(0,),None),))
C=(((1,1),),((True,(0,),0),(True,(0,),0)))
EMPTY=((),())


class Reversal(unittest.TestCase):
    def test_full_branching(self):
        # Enumerate actual replacements with a different expression for
        # retirement. Both signs, exact cancellation, and zero scores.
        log=[(.5,-.8,.5),(.1,0.,.9),(-.5,-.5,.6),(1.,0.,1.),(-1.,-1.,0.)]
        for h,rate in product((1/24,.27,.5),(0.,.2,.5,1.)):
            ledger=Retract(hazard=h,rate=rate)
            for row in log:
                ledger.update(Observation(*row))
            viable=[]
            for edits in product(range(3),repeat=len(log)):
                if sum(bool(i) for i in edits)>1:
                    continue
                u=0.
                for j,i in enumerate(edits):
                    a=atanh((1-2*h)*u)
                    b=atanh(.8*log[j][i])
                    if a>=0:
                        a=(1-rate)*a+rate*max(0.,a+min(0.,b))
                    else:
                        a=(1-rate)*a+rate*min(0.,a+max(0.,b))
                    u=tanh(a+b)
                viable.append(u)
            lo,hi=ledger.bounds()
            self.assertAlmostEqual(min(viable),lo,places=12)
            self.assertAlmostEqual(max(viable),hi,places=12)
        for rate in (-.1,1.1):
            with self.assertRaises(ValueError):
                Retract(rate=rate)

    def test_regret(self):
        for l,h in product((-.8,-.2,0,.1,.9),repeat=2):
            if l>h:
                continue
            regret0=max(0.,l,h)
            regret1=max(0.,-l,-h)
            self.assertAlmostEqual(regret((l,h)),regret0-regret1)
        z=Retract()
        z.update(Observation(1,0,1))
        self.assertGreater(regret(z.bounds()),0)
        self.assertIsNone(z.direction())


class Calibration(unittest.TestCase):
    def test_threshold_monotonicity_and_optimality(self):
        generator=random.Random(14321)
        for _ in range(14):
            rows=[[tuple(generator.choice([0.,1e-16,-1.,-.5,.3,.8]) for c in (0,1))
                   for day in range(5)] for _ in range(3)]
            levels=sorted({abs(x) for t in rows for pair in t for x in pair if abs(x)>matched.EPS}|{2.})
            for fn in (matched.changes,matched.count_claims):
                counts=[fn(rows,level) for level in levels]
                self.assertEqual(counts,sorted(counts,reverse=True))
                for target in range(32):
                    chosen=matched.closest(rows,target,fn)
                    self.assertEqual(chosen["count"],min(counts,key=lambda n:(abs(n-target),n)))
                    self.assertEqual(chosen["count"],fn(rows,chosen["level"]))

    def test_calibration_reads_no_truth(self):
        scores=[(.5,0.),(1.,-1.),(-1.,0.)]
        item=dict(choices={"k1":[(0,0),(1,0),(1,0)]},
                  strength={k:scores for k in (*matched.CONTROLS,"k1")})
        a=matched.fit([item])
        b=matched.fit([{**item,"truth":object(),"scene":"hidden"}])
        self.assertEqual(a,b)
        self.assertEqual((a["edits"],a["claims"]),(1,4))
        with self.assertRaises(ValueError):
            matched.apply({**a,"methods":{}},item)
        with self.assertRaises(ValueError):
            matched.thresholded(scores,0)

    def test_action_can_differ_from_declaration(self):
        plan={"methods":{k:dict(edit=dict(level=.9),claim=dict(level=.3)) for k in matched.CONTROLS}}
        history=[(.4,.9),(-1.,-.7)]
        decision,claim=matched.apply(plan,{"strength":{k:history for k in matched.CONTROLS}})
        self.assertEqual(decision["matched_k0"],[(0,1),(0,1)])
        self.assertEqual(claim["matched_k0"],[(1,1),(-1,-1)])


class Chronology(unittest.TestCase):
    def test_every_method_predicts_before_seeing_today(self):
        seq=(A,A,B,C,EMPTY,B,C,A,B,C,A,A)
        def view(rows,y=(1,0),actor="x"):
            record,d,_=panel.assess(actor,"mock",tuple((m,q,y) for m,q in rows),plan=PLAN)
            return record,d
        r,d=view(seq)
        self.assertEqual(len(d["choices"]),77)
        self.assertEqual(view(seq,(None,None),"other")[1],d)
        self.assertEqual(view(seq,(0,1),"held")[0]["history"],r["history"])
        for t in range(len(seq)):
            # Give each method a *different final observation* at step t.
            alt=EMPTY if seq[t]!=EMPTY else B
            _,prefix=view(seq[:t]+(alt,))
            for field in ("choices","strength","actions"):
                for name,v in d[field].items():
                    self.assertEqual(v[:t+1],prefix[field][name],(field,name,t))
            self.assertEqual(prefix["wealth"][:t],d["wealth"][:t])

    def test_timing_counters_and_person_weights(self):
        truth=[(0,0)]*16+[(1,0)]*8
        pred=[(0,1)]*17+[(1,0)]*7
        strength=[(.5,.5)]*6+[(0.,.5)]+[(-.7,0.)]*17
        s=panel.count_all(pred,strength,truth,False)
        self.assertEqual((s["hits"],s["edits"],s["harm"],s["benefit"]),(30,3,1,2))
        self.assertEqual((s["d7"],s["d7_hits"],s["steady"],s["steady_edits"]),(7,6,45,2))
        self.assertEqual((s["retain"],s["retain_hits"]),(12,2))
        self.assertEqual((s["claims"],s["persist"],s["wrong"]),(30,1,21))
        other=panel.count_all([(0,0)],None,[(1,1)],False)
        # Equal weights by person, never by number of observed outcomes.
        m=panel.summarize([dict(actor=str(i),methods={"a":dict(x,scored=1)},null=False)
                           for i,x in enumerate((s,other))])["a"]
        self.assertEqual(m["accuracy"],dict(people=2,mean=.3125))
        self.assertEqual(m["precision"]["people"],1)
        self.assertEqual(m["recovery"]["people"],1)

    def test_null_cannot_score_accuracy_or_infer_labels(self):
        s=panel.count_all([(0,1)]*8,[(0.,-.9)]*6+[(0.,0.),(0.,-.9)],[(None,None)]*8,True)
        self.assertNotIn("wrong",s)
        m=panel.metrics(dict(null=True,methods={"a":s}),"a")
        self.assertNotIn("accuracy",m)
        self.assertEqual((m["ever"],m["persistent"]),(1,0))
        with self.assertRaises(ValueError):
            panel.assess("a","n",[(*A,(None,1))])
        with self.assertRaises(ValueError):
            panel.count_all([(0,False)],None,[(1,1)],False)


if __name__=="__main__":
    unittest.main()
