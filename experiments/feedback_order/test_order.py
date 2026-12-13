"""R19X checks limited to public developer logs and hand-constructed numeric examples."""
from __future__ import annotations

import ast
from collections import Counter
from math import isclose,sqrt
from pathlib import Path
import random
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import stream
import comparator as m
import diagnostics
import dev_check


def singleton(moves,ok):
    return tuple(moves),tuple((v,(j,),None) for j,v in enumerate(ok))


class Data(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.people = list(stream.users("dev"))

    def test_shape_and_bounds(self):
        self.assertEqual(len({u for u,_,_ in self.people}),40)
        self.assertEqual(Counter(g for _,g,_ in self.people),{k:8 for k in dev_check.GROUPS})
        for uid,tag,days in self.people:
            self.assertEqual((type(uid),type(tag),type(days),len(days)),(str,str,tuple,48))
            changes = sum(a!=b for (_,_,old),(_,_,new) in zip(days,days[1:]) for a,b in zip(old,new))
            self.assertEqual(changes,int(tag=="D4"))
            for moves,cues,truth in days:
                self.assertTrue(type(moves) is tuple and type(cues) is tuple)
                self.assertTrue(1<=len(moves)<=5 and len(cues)<=8)
                for pair in moves+(truth,):
                    self.assertTrue(type(pair) is tuple and len(pair)==2)
                    self.assertTrue(all(type(x) is int and x in (0,1) for x in pair))
                for ok,eligible,hint in cues:
                    self.assertIs(type(ok),bool)
                    self.assertTrue(eligible)
                    self.assertEqual(tuple(sorted(set(eligible))),eligible)
                    self.assertTrue(all(type(j) is int and 0<=j<len(moves) for j in eligible))
                    self.assertTrue(hint is None or type(hint) is int and hint in eligible)

    def test_pure_imports_and_repeatability(self):
        old = random.getstate()
        self.assertEqual(self.people,list(stream.users("dev")))
        self.assertEqual(old,random.getstate())
        for module,expected in ((stream,{"__future__","hashlib","math","typing"}),
                                (m,{"__future__","collections","math"})):
            tree = ast.parse(Path(module.__file__).read_text(encoding="utf8"))
            self.assertFalse(any(isinstance(x,ast.Import) for x in ast.walk(tree)))
            self.assertEqual({x.module for x in ast.walk(tree) if isinstance(x,ast.ImportFrom)},expected)
        with self.assertRaises(ValueError):
            next(stream.users("invalid"))

    def test_exogenous_actions_and_reaction_schedule(self):
        with patch.object(stream,"_truth",lambda tag,n,key:iter([(1,1)]*n)):
            altered = list(stream.users("dev"))
        for (u,s,days),(v,g,alt) in zip(self.people,altered,strict=True):
            self.assertEqual((u,s),(v,g))
            for (a,c,_),(b,d,_) in zip(days,alt,strict=True):
                self.assertEqual(a,b)
                self.assertEqual([x[1:] for x in c],[x[1:] for x in d])

    def test_invalid_rows(self):
        moves = ((0,1),(1,0))
        for cue in ((True,(0,0),0),(1,(1,),1),(False,(0,1),2),(False,(1,0),0),
                    (True,(),None),(True,(1,),True),(True,(-1,),None),(False,(2,),None)):
            with self.assertRaises(ValueError):
                stream._check((moves,(cue,),(0,1)),False)
        for bad in ((moves*3,(),(0,1)),(moves,((False,(1,),1),)*9,(0,1)),
                    (moves,(),(1,False)),(moves,(),(None,None))):
            with self.assertRaises(ValueError):
                stream._check(bad,False)
        self.assertEqual(stream._check((moves,(),(None,None)),True)[2],(None,None))
        with self.assertRaises(ValueError):
            stream._check((moves,(),(0,0)),True)

    def test_dev_only_receipt(self):
        def only(split):
            self.assertEqual(split,"dev")
            return iter(self.people)
        with patch.object(stream,"users",only):
            data = dev_check.report()
        overall = data["metrics"]["all"]
        for key,n in (("actors",40),("days",1920),("positions",3840),("switch",8),
                      ("recovery_1_7",56),("steps",3760),("stable_steps",3752)):
            self.assertEqual(overall["counts"][key],n)
        self.assertTrue(all(not x["signal_without_info"] for x in overall["methods"].values()))
        self.assertTrue(all(uid not in dev_check.encode(data).decode() for uid,_,_ in self.people))

    def test_all_1920_development_prefixes(self):
        for _,_,days in self.people:
            obs = tuple((moves,cues) for moves,cues,_ in days)
            whole = m.measure(obs)
            for length in range(1,len(days)+1):
                before = m.measure(obs[:length-1]+((((0,1),),()),))
                for small,tall in zip(before,whole,strict=True):
                    for key in m.KEYS:
                        self.assertEqual(small[key],tall[key][:length])


class Estimates(unittest.TestCase):
    def test_same_slot_action_gives_no_identification(self):
        scripted = singleton([(0,0),(0,0),(0,1),(0,1)],[False,False,True,True])
        p,z,i = m.measure((scripted,)*16)
        self.assertTrue(z["r19x_day"][-1][0]>3)
        for k in ("r19x_position","r19x_twoway","r19x_both","r19x_recent"):
            self.assertTrue(all(v==(0.,0.) for v in z[k]))
            self.assertTrue(all(v==(0.,0.) for v in i[k]))
            self.assertEqual(p[k][-1],(0,0))

    def test_balanced_swap_reveals_support_effect(self):
        a = singleton([(0,0),(0,1)],[False,True])
        b = singleton([(0,1),(0,0)],[True,False])
        for days in ((a,b,a),(b,a,a)):
            p,z,i = m.measure(days)
            self.assertEqual(p["r19x_twoway"][-1],(1,0))
            self.assertAlmostEqual(i["r19x_twoway"][-1][0],2.)
            self.assertAlmostEqual(z["r19x_twoway"][-1][0],2/sqrt(3))
            self.assertEqual(p["r19x_twoway"][1],(0,0))

    def test_common_day_effect_and_no_foreknowledge(self):
        a = singleton([(0,1),(0,0),(0,1)],[True]*3)
        b = singleton([(0,0),(0,1),(0,0)],[False]*3)
        inputs = (a,b)*10
        parts = m.measure(inputs)
        self.assertEqual(parts,(m.predict(inputs),m.evidence(inputs),m.information(inputs)))
        self.assertEqual(m.measure(inputs[:-1]+(a,)),parts)
        self.assertGreater(parts[1]["r19x_raw"][-1][0],0.)
        self.assertTrue(all(x==(0.,0.) for x in parts[1]["r19x_day"]))
        self.assertEqual(m.predict(()),{k:[] for k in m.KEYS})
        self.assertEqual(m.information((b,))["r19x_raw"],[(0.,0.)])

    def test_long_empty_tail_removes_only_recent_data(self):
        a = singleton([(0,0),(0,1)],[False,True])
        b = singleton([(0,1),(0,0)],[True,False])
        none = (((1,0),),())
        _,_,info = m.measure((a,b)+(none,)*23)
        self.assertGreater(info["r19x_twoway"][-1][0],0.)
        self.assertEqual(info["r19x_recent"][-1][0],0.)

    def test_one_observation_per_reaction(self):
        moves = ((1,1),(0,1),(0,0))
        cues = ((True,(0,1,2),0),)
        low = m._rows(moves,cues,0)
        high = m._rows(moves,cues,1)
        self.assertAlmostEqual(low[0][0],1/3)
        self.assertAlmostEqual(high[0][0],2/3)
        self.assertEqual(low[0][1][0],0.)
        self.assertEqual(high[0][1][0],1.)
        rows = m._rows(moves,cues*8,1)
        self.assertEqual(len(rows),8)
        self.assertAlmostEqual(sum(w for w,_ in rows),1.)
        self.assertEqual(m._partial(m._matrices(low)[1],()),(0.,0.))

    def test_feedback_order_and_action_order_can_differ(self):
        # The action-referenced target is clear. The cue order reverses while the final
        # reply remains last, with all feedback arriving at the end of the conversation.
        x = (((0,0),(0,1)),((False,(0,),None),(True,(1,),None)))
        y = (((0,0),(0,1)),((True,(1,),None),(False,(0,),None)))
        _,z,i = m.measure((x,y,x))
        self.assertEqual(i["r19x_twoway"][-1],(0.,0.))
        self.assertGreater(i["r19x_cue"][-1][0],0.)
        self.assertGreater(z["r19x_cue"][-1][0],0.)

    def test_manually_unlabeled_only_reports_signal_diagnostics(self):
        days = tuple((((0,0),),(),(None,None)) for _ in range(6))
        values = [(0,0),(2,0),(3,0),(-3.1,0),(0,0),(-2,0)]
        reports = ({"test":[(int(x>0),0) for x,_ in values]},
                   {"test":values},{"test":[(0.,0.)]+[(1.,0.)]*5})
        report = diagnostics.summarize([(days,reports)],null=True)
        detail = report["methods"]["test"]
        self.assertNotIn("accuracy",detail)
        self.assertNotIn("stable_changes",detail)
        self.assertNotIn("switch",report["counts"])
        flags = detail["thresholds"]["2"]
        self.assertEqual(flags["occupancy"],{"n":12,"count":4,"rate":.33333333})
        self.assertEqual((flags["entries"],flags["exits"],flags["flips"]),(2,1,1))
        with self.assertRaises(ValueError):
            diagnostics.summarize([(days,reports)],null=False)
        incorrect = tuple((m,c,(0,0)) for m,c,_ in days)
        with self.assertRaises(ValueError):
            diagnostics.summarize([(incorrect,reports)],null=True)


if __name__=="__main__":
    unittest.main(verbosity=2)
