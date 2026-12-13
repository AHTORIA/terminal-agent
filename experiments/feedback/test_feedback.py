import json
from pathlib import Path
import tempfile
import unittest

import evaluate as ev
import world
from players import (ARMS, Filter, Model, bayes, evidence, predict)


class TestProtocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev = list(world.users("dev"))

    def test_deterministic_ids_and_limits(self):
        self.assertEqual(self.dev, list(world.users("dev")))
        self.assertEqual(len(self.dev), len(set(k for k, _, _ in self.dev)))
        for _, _, days in self.dev:
            for moves, cues, truths in days:
                self.assertTrue(1 <= len(moves) <= 5 and len(cues) <= 8)
                self.assertTrue(len(truths) == 2 and all(k in (0, 1) for k in truths))
                evidence(moves, cues).validate(2, 2)

    def test_forecasts_prefix_and_lag(self):
        stream = tuple((m, c) for m, c, _ in self.dev[0][2][:16])
        full = predict(stream)
        self.assertTrue(all(v[0] == (0, 0) for v in full.values()))
        for n in (1, 3, 5, 9, 14):
            part = predict(stream[:n] + ((((1, 1),), ()),))
            for k in full:
                self.assertEqual(part[k], full[k][:n+1], k)

    def test_fast_binary_matches_full_switch(self):
        for arm in ARMS[:2]:
            stream = tuple((m, c) for m, c, _ in self.dev[2][2][:14])
            fast = bayes(stream, arm)
            filt = Filter(Model(shared=arm.shared, exclusive=arm.exclusive, repairs=arm.guard=="repair"))
            guards = ["delete", "point", "cue", "day"] + (["repair"] if arm.guard=="repair" else [])
            for t,(moves,cues) in enumerate(stream[:-1]):
                filt.add(evidence(moves,cues))
                for guard in guards:
                    method = arm.code if guard == "point" else arm.code+"_"+guard
                    old = fast[method][t]
                    new = tuple(filt.choose(i, old[i], guard).action for i in (0, 1))
                    self.assertEqual(new, fast[method][t+1])
                if arm.code == "joint":
                    new = tuple(filt.choose(i, fast["point34"][t][i], "point", threshold=.34).action
                                for i in (0, 1))
                    self.assertEqual(new, fast["point34"][t+1])

    def test_credit_signs_and_unknown(self):
        self.assertFalse(evidence(((0,0),), ((True, (), None),)).cues)
        for a in (0,1):
            for yes in (True, False):
                block = evidence(((0, a),), ((yes, (0,), 0),))
                edge = block.cues[0].links[0]
                self.assertEqual(edge.factors[a] > 1, yes)
                self.assertEqual(edge.factors[1-a] > 1, not yes)
        for obs in ((True,(1,),0), (1,(0,),0), (True,(0,0),0)):
            with self.assertRaises(ValueError):
                evidence(((0,0),), (obs,))

    def test_edit_and_delay_denominators(self):
        days = [(((0,0),), (), truth) for truth in [(0,0)]*4+[(1,0)]*7]
        pred = [(0,0)]*5+[(1,1)]+[(1,0)]*5
        row = ev.counts(ev.eligible(days), pred)
        self.assertEqual((row["changed"],row["helpful"],row["harmful"]), (3,2,1))
        self.assertEqual((row["shifts"],row["wait"],row["stuck"]), (1,1,0))
        self.assertEqual((row["absence"],row["retained"]), (7,6))
        never = ev.counts(ev.eligible(days), [(0,0)]*11)
        self.assertEqual((never["wait"],never["stuck"]), (7,1))
        self.assertIsNone(ev.aggregate([never])["precision"])
        self.assertEqual(ev.contrast([row], [row], draws=100)["match"]["permutation_p"],1.)

    def test_write_once(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"trial.json"
            ev.save(path, {"a": 1})
            ev.save(path, {"a": 1})
            with self.assertRaises(ValueError):
                ev.save(path, {"a": 2})
            self.assertEqual(json.loads(path.read_bytes()), {"a": 1})


if __name__ == "__main__":
    unittest.main()
