"""Development and invented edge cases only. No calls to the sealed partition."""
from __future__ import annotations

import ast
import inspect
from pathlib import Path
import random
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import dev_check as dc
import stream


class TestExternal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev = list(stream.users("dev"))

    def test_development_shape_and_immutable_types(self):
        dc.validate_dev(self.dev)
        for uid,tag,days in self.dev:
            self.assertIs(type(uid),str)
            self.assertIs(type(tag),str)
            for day in days:
                moves,cues,truth = day
                self.assertIs(type(day),tuple)
                self.assertTrue(1<=len(moves)<=5 and len(cues)<=8)
                for binary_pair in moves+(truth,):
                    self.assertIs(type(binary_pair),tuple)
                    self.assertEqual(len(binary_pair),2)
                    self.assertTrue(all(type(x) is int and x in (0,1) for x in binary_pair))
                for approve,eligible,hinted in cues:
                    self.assertIs(type(approve),bool)
                    self.assertTrue(eligible)
                    self.assertEqual(eligible,tuple(sorted(set(eligible))))
                    self.assertTrue(all(type(i) is int and 0<=i<len(moves) for i in eligible))
                    self.assertTrue(hinted is None or (type(hinted) is int and hinted in eligible))

    def test_pure_interface(self):
        self.assertEqual(tuple(inspect.signature(stream.users).parameters),("split",))
        before = random.getstate()
        self.assertEqual(self.dev,list(stream.users("dev")))
        self.assertEqual(before,random.getstate())
        code = ast.parse(Path(stream.__file__).read_text(encoding="utf8"))
        modules = {node.module for node in ast.walk(code) if isinstance(node,ast.ImportFrom)}
        self.assertEqual(modules,{"__future__","hashlib","typing"})
        self.assertFalse(any(isinstance(node,ast.Import) for node in ast.walk(code)))
        with self.assertRaises(ValueError):
            next(stream.users("test"))

    def test_truth_does_not_drive_the_logging_policy(self):
        def swap(tag, days, rng):
            yield from [(0,0)]*days
        with patch.object(stream, "_states", swap):
            altered = list(stream.users("dev"))
        for (u,s,a),(v,t,b) in zip(self.dev,altered,strict=True):
            self.assertEqual((u,s),(v,t))
            self.assertEqual([row[0] for row in a],[row[0] for row in b])

    def test_ambiguity_and_silence(self):
        signals = [x for _,_,days in self.dev for _,cues,_ in days for x in cues]
        self.assertTrue(any(h is None for _,_,h in signals))
        self.assertTrue(any(h is not None and h!=indices[-1] for _,indices,h in signals))
        self.assertTrue(any(len(indices)>1 for _,indices,_ in signals))
        self.assertTrue(any(not cues for _,_,days in self.dev for _,cues,_ in days))
        self.assertEqual({a for a,_,_ in signals},{False,True})

    def test_rejects_malformed_values_and_future_targets(self):
        good = (((0,1), (1,0)), ((True,(0,1),0),), (1,0))
        stream._check(good)
        for wrong in ((True,(0,1),2),(True,(1,0),1),(True,(0,0),0),(True,(),None),
                      (False,(2,),None),(False,(-1,),None),(1,(1,),1),(True,(1,),True)):
            with self.assertRaises(ValueError):
                stream._check((good[0],(wrong,),good[2]))
        for wrong in (((),(),good[2]), (good[0],good[1]*9,good[2]),
                      (good[0]*3,(),good[2]),(good[0],(),(True,0))):
            with self.assertRaises(ValueError):
                stream._check(wrong)
        with self.assertRaises(ValueError):
            stream._append([],0,True,(0,1),0)

    def test_one_step_wrong_reference(self):
        rng = stream._Draw("unit")
        for end in range(5):
            for start in range(end+1):
                for width in range(1,6):
                    window = stream._eligible(start,end,width)
                    self.assertIn(start,window)
                    self.assertTrue(all(0<=x<=end for x in window))
                    pointer = stream._hint(rng,start,window,1,1)
                    if len(window) == 1:
                        self.assertEqual(pointer, start)
                    else:
                        self.assertIn(pointer, window)
                        self.assertEqual(abs(pointer-start), 1)

    def test_frozen_before_observation_and_reset(self):
        silent = (((1,0),),())
        update = (((0,1),),((True,(0,),None),))
        x = dc.predict_stream([silent,update,silent])
        y = dc.predict_stream([silent,silent,silent])
        self.assertEqual(x[:2],y[:2])
        for name in ("last","hint","cumulative","week"):
            self.assertEqual(x[2][name],(1,0))
            self.assertEqual(y[2][name],(0,0))
            self.assertEqual(dc.predict_stream([silent])[0][name],(0,0))

    def test_truth_is_evaluation_only(self):
        obs = [(((0,1),),((True,(0,),None),))]*4
        a = dc.summary([("p","lab",[x+((0,0),) for x in obs])])
        b = dc.summary([("q","lab",[x+((1,1),) for x in obs])])
        for method in dc.METHODS:
            x,y = a["methods"][method],b["methods"][method]
            self.assertEqual(x["prediction_changes"],y["prediction_changes"])
            self.assertEqual(x["by"]["all"]["correct"]+y["by"]["all"]["correct"],8)

    def test_vote_mass_and_week_boundary(self):
        controls = dc.Controls()
        controls.observe(((0,1),(1,1),(0,0)), ((True,(0,1,2),1),))
        self.assertEqual(controls.sums,[0,20])
        self.assertEqual(controls.predict()["hint"],(0,1))
        self.assertEqual(controls.predict()["last"],(0,0))
        for _ in range(6):
            controls.observe(((0,1),),())
        self.assertEqual(controls.predict()["week"],(0,1))
        controls.observe(((1,1),),())
        self.assertEqual(controls.predict()["week"],(0,0))
        self.assertEqual(controls.predict()["cumulative"],(0,1))

    def test_dev_only_report_and_denominators(self):
        def only_dev(key):
            self.assertEqual(key,"dev")
            return iter(self.dev)
        with patch.object(stream,"users",only_dev):
            report = dc.report()
        overall = report["metrics"]["all"]
        self.assertEqual(overall["actors"],32)
        for key,n in (("all",2048),("first",64),("last_seven",448),("switch",8),
                      ("after_switch_1_6",48)):
            self.assertEqual(overall["counts"][key],n)
            for method in dc.METHODS:
                self.assertEqual(overall["methods"][method]["by"][key]["n"],n)
        self.assertFalse(any(uid in dc.encoded(report).decode() for uid,_,_ in self.dev))


if __name__=="__main__":
    unittest.main(verbosity=2)
