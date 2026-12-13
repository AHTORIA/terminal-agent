"""Synthetic development and handcrafted invariants. No calls to the held-out generator."""
from __future__ import annotations

from collections import Counter
from itertools import combinations
from math import exp, log, prod
from pathlib import Path
import ast
import random
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import comparator as model
import stream
import dev_check as check


class Simulator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev = list(stream.users("dev"))

    def test_dimensions_and_primitives(self):
        self.assertEqual(len({uid for uid,_,_ in self.dev}),40)
        self.assertEqual(Counter(k for _,k,_ in self.dev),{name:8 for name in check.GROUPS})
        for uid,k,days in self.dev:
            self.assertIs(type(uid),str)
            self.assertIs(type(k),str)
            self.assertIs(type(days),tuple)
            self.assertEqual(len(days),42)
            flips = sum(a!=b for (_,_,old),(_,_,new) in zip(days,days[1:]) for a,b in zip(old,new))
            self.assertEqual(flips,int(k=="D2"))
            for day in days:
                moves,cues,truth = day
                self.assertIs(type(moves),tuple)
                self.assertIs(type(cues),tuple)
                self.assertTrue(1<=len(moves)<=5 and len(cues)<=8)
                for pair in moves+(truth,):
                    self.assertIs(type(pair),tuple)
                    self.assertEqual(len(pair),2)
                    self.assertTrue(all(type(z) is int and z in (0,1) for z in pair))
                for ok,eligible,hint in cues:
                    self.assertIs(type(ok),bool)
                    self.assertTrue(eligible)
                    self.assertEqual(tuple(sorted(set(eligible))),eligible)
                    self.assertTrue(all(type(i) is int and 0<=i<len(moves) for i in eligible))
                    self.assertTrue(hint is None or type(hint) is int and hint in eligible)

    def test_global_rng_independent_and_no_imports_from_algorithms(self):
        before = random.getstate()
        self.assertEqual(list(stream.users("dev")),self.dev)
        self.assertEqual(before,random.getstate())
        for module,allowed in ((stream,{"__future__","hashlib","math","typing"}),
                               (model,{"__future__","math"})):
            tree = ast.parse(Path(module.__file__).read_text(encoding="utf8"))
            self.assertEqual({n.module for n in ast.walk(tree) if isinstance(n,ast.ImportFrom)},allowed)
            self.assertFalse(any(isinstance(n,ast.Import) for n in ast.walk(tree)))
        with self.assertRaises(ValueError):
            next(stream.users("development"))

    def test_actions_are_exogenous(self):
        with patch.object(stream,"_states",lambda k,n,s:iter([(0,1)]*n)):
            replaced = list(stream.users("dev"))
        for (u,g,d),(v,h,e) in zip(self.dev,replaced,strict=True):
            self.assertEqual((u,g),(v,h))
            self.assertEqual([x[0] for x in d],[x[0] for x in e])

    def test_reject_inconsistent_rows(self):
        mov = ((0,1),(1,1))
        for cue in ((True,(1,0),0), (True,(0,1),2), (True,(),None), (True,(1,1),None),
                    (False,(2,),2),(False,(1,),True),(0,(0,),0),(True,(-1,),-1)):
            with self.assertRaises(ValueError):
                stream._check((mov,(cue,),(0,0)))
        for bad in ((mov*3,(),(1,1)),(mov,((True,(0,),0),)*9,(1,1)),(mov,(),(1,False))):
            with self.assertRaises(ValueError):
                stream._check(bad)
        with self.assertRaises(ValueError):
            stream._attach([],1,False,(0,2),None)

    def test_every_development_prefix(self):
        for _,_,days in self.dev:
            obs = tuple((m,c) for m,c,_ in days)
            full = model.predict(obs)
            for n in range(1,len(days)+1):
                prefix = model.predict(obs[:n])
                for key,data in full.items():
                    self.assertEqual(prefix[key],data[:n])
            # All observations on the final day can be removed without changing any committed forecast.
            self.assertEqual(model.predict(obs[:-1]+((((0,0),),()),)),full)

    def test_development_report(self):
        def restricted(split):
            self.assertEqual(split,"dev")
            return iter(self.dev)
        with patch.object(stream,"users",restricted):
            receipt = check.report()
        data = receipt["metrics"]
        total = data["all"]["counts"]
        for key,n in (("days",1680),("all",3360),("switch",8),("recovery_1_7",56),
                      ("steps",3280),("stable_steps",3272),("last_7",560)):
            self.assertEqual(total[key],n)
        for k in model.KEYS:
            self.assertEqual(data["D0"]["methods"][k]["by"]["post_first"]["accuracy"],1.)
        self.assertEqual(data["D3"]["counts"]["both_observed"],0)
        self.assertTrue(total["multi_index"] and total["hint"] and total["silent"])
        self.assertTrue(0<total["both_singletons"]<=total["both_observed"])
        for uid,_,_ in self.dev:
            self.assertNotIn(uid,check.encode(receipt).decode())


class Estimates(unittest.TestCase):
    def test_visible_weighting_and_zero_index_hint(self):
        moves = ((0,0),(1,1),(1,0))
        cues = ((True,(0,1,2),0),)
        sign,w = model._evidence(moves,cues)[0]
        self.assertEqual((sign,w),(1,(2/3,0,1/6,1/6)))
        self.assertEqual(model._evidence(moves,cues,False)[0][1],(1/3,0,1/3,1/3))
        for m in range(1,6):
            row = model._evidence(((1,0),)*m,((True,tuple(range(m)),0),))
            self.assertEqual(row,[(1,(0.,0.,1.,0.))])

    def test_pairwise_identity_and_no_support(self):
        moves = ((0,0),(1,1),(0,1))
        cues = ((True,(0,1),1),(False,(0,1,2),0),(True,(2,),None))
        rows = model._evidence(moves,cues)
        for c in range(2):
            n,x,y,p = model._stats(rows,c)
            vals = [(sign,action,w[2*c+action]) for sign,w in rows for action in (0,1)]
            mass = sum(w for _,_,w in vals)
            shift = sum(w*action for _,action,w in vals)/mass
            avg = sum(w*s for s,_,w in vals)/mass
            direct = sum(2*w*(action-shift)*(s-avg) for s,action,w in vals)
            self.assertAlmostEqual(direct,model._within((n,x,y,p)))
        only = model._stats(rows,1)
        self.assertEqual(model._arm(only),0)
        self.assertAlmostEqual(model._within(only),0.)

    def test_day_contrast_is_zero_for_uniform_reaction(self):
        moves = ((0,1),(1,0),(0,0),(1,1))
        cues = tuple((True,(i,),None) for i in range(4))
        rows = model._evidence(moves,cues)
        for c in range(2):
            self.assertEqual(model._within(model._stats(rows,c)),0.)
        for state in model.STATES:
            self.assertEqual(model._condition(rows,state),1.)

    def test_conditioning_by_direct_enumeration(self):
        moves = ((0,0),(1,1),(0,1),(1,0),(1,1))
        cue = ((True,(0,1),1),(False,(0,),None),(True,(2,3),None),(False,(2,),None),
               (True,(2,3,4),2),(False,(1,2),1),(False,(3,),None),(True,(4,),None))
        rows = model._evidence(moves,cue)
        selected = tuple(i for i,(sign,_) in enumerate(rows) if sign>0)
        options = tuple(combinations(range(len(cue)),len(selected)))
        for state in model.STATES:
            for bias in (-2.,0.,1.6):
                prob = []
                for _,w in rows:
                    mass = sum(w[2*c+state[c]] for c in (0,1))
                    prob.append(1/(1+exp(-bias-log(2)*(2*mass-1))))
                def likelihood(ix):
                    return prod(v if i in ix else 1-v for i,v in enumerate(prob))
                exact = likelihood(selected)/sum(map(likelihood,options))
                self.assertAlmostEqual(model._condition(rows,state),exact,places=12)

    def test_unknown_action_has_observational_twins(self):
        # Elementary structural example only, independent of all benchmark mechanisms.
        for arm in (0,1):
            for baseline in (-1.5,0.,1.25):
                def outcomes(direction):
                    return [baseline+direction*(a-arm) for a in (0,1)]
                a,b = outcomes(1),outcomes(-1)
                self.assertEqual(a[arm],b[arm])
                self.assertGreater(a[1],a[0])
                self.assertLess(b[1],b[0])

    def test_predict_before_observe_empty_repeat_and_single_action(self):
        empty = (((0,1),),())
        pos = (((0,1),),((True,(0,),None),))
        a,b = model.predict((pos,empty)),model.predict((empty,empty))
        self.assertEqual(model.predict(()),{k:[] for k in model.KEYS})
        for k in model.KEYS:
            self.assertEqual(a[k][0],b[k][0])
            self.assertEqual(b[k],[(0,0),(0,0)])
        self.assertEqual(a["r17x_raw"][1],(1,0))
        self.assertEqual(a["r17x_day"][1],(0,0))
        self.assertEqual(a["r17x_joint"][1],(0,0))
        self.assertEqual(a["r17x_gls"][1],(1,0))

    def test_posterior_transition(self):
        p = model._next([1.,0.,0.,0.],[])
        f = model.FLIP
        self.assertEqual(p,[(1-f)**2,f*(1-f),f*(1-f),f**2])
        self.assertAlmostEqual(sum(p),1.)


if __name__=="__main__":
    unittest.main(verbosity=2)
