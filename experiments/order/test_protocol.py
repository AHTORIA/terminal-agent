"""Order-sensitive inference uses only complete, strictly earlier feedback."""
from copy import deepcopy
from math import log
import unittest

from benchmark import monitor, evidence_table, population
from methods import measure, predict
from predict import predict as reference

EMPTY = (((0, 0),), ())


class ProtocolTest(unittest.TestCase):
    def test_all_arms_before_reaction(self):
        for name in ("dev", "bias-dev", "order-dev"):
            days = next(iter(population(name)))[2][:12]
            visible = tuple((m,c) for m,c,_ in days)
            full, signals, _ = predict(visible)
            for i in (0, 3, 6, 9):
                short, scores, _ = predict(visible[:i]+(EMPTY,))
                self.assertEqual(set(short),set(full))
                for k in full:
                    self.assertEqual(list(short[k]),list(full[k][:i+1]), (i,k))
                for k in signals:
                    self.assertEqual(list(scores[k]),list(signals[k][:i+1]), (i,k))

    def test_unchanged_core(self):
        days = next(iter(population("order-dev")))[2][:14]
        visible = tuple((m,c) for m,c,_ in days)
        old, _ = reference(visible)
        full, _, detail = measure(visible)
        self.assertAlmostEqual(sum(detail["mixture"]),1.)
        for k in ("G", "H", "mix"):
            self.assertEqual(full[k],old[k],k)
        self.assertEqual(detail["pairs"],7)
        self.assertLessEqual(detail["informative"],detail["variable"])

    def test_null_does_not_assign_direction(self):
        fake = [((),(),(None,None))]*3
        row = monitor(fake,[(0,1),(0,0),(1,1)],([(0.,1.)]*3,.8),True)
        self.assertEqual(row,dict(cases=6,changes=3,expressed=3,ever=1))
        record=dict(proof=dict(pairs=1,variable=1,informative=0,j_peak=0.,h_peak=log(20)+.1),
                    monitor={"pair":row},cutoffs={"pair":.8})
        info=evidence_table([record,deepcopy(record)],True)
        self.assertEqual(info["h_crossed"],2)
        self.assertEqual(info["j_crossed"],0)
        self.assertNotIn("right",info["activities"]["pair"])
        self.assertEqual(info["activities"]["pair"]["opportunities"],8)

    def test_partial(self):
        with self.assertRaises(ValueError):
            monitor([None]*2,[(1,1)],None,True)
        with self.assertRaises(ValueError):
            monitor([None],[(1,1)],([],1.),True)
        visible = (EMPTY,)*7
        choices, confidence, proof = measure(visible)
        self.assertEqual(proof["pairs"],3)
        self.assertEqual(proof["j_peak"],0.)
        for k in choices:
            self.assertEqual(choices[k],[(0,0)]*7)
            for row in confidence[k]:
                for v in row:
                    self.assertAlmostEqual(v,0.)


if __name__=="__main__":
    unittest.main()
