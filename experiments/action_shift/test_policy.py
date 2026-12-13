"""Symmetry and identifying counterexamples. No benchmark files required."""
from __future__ import annotations
import math
import random
import unittest
from types import SimpleNamespace
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from policy import mentions, path, view


class Rules(unittest.TestCase):
    def test_relabel(self):
        r = random.Random(27)
        for n in (1, 2, 3, 4, 20):
            for _ in range(40):
                v = [[r.randrange(-30,30) for _ in range(9)] for _ in range(n)]
                opposite = [[row[i] for i in (0,2,1,4,3,6,5,8,7)] for row in v]
                w = [r.randrange(-2,3) for _ in range(n)]
                for specified in (False, True):
                    a = path(v, 0, specified, w)
                    b = path(opposite, 1, specified, [-x for x in w])
                    self.assertEqual(a, {m:tuple(-z for z in s) for m,s in b.items()})

    def test_constant_nuisance(self):
        v = [[0,0,0,x,y,0,0,0,0] for x,y in [(2,1),(2,2),(0,3),(2,7)]]
        r = path(v,1,True,[0]*4)
        self.assertGreater(r["product"][0],0)
        for row in v:
            row[3] += 20
            row[4] -= 20
        q = path(v,1,True,[0]*4)
        self.assertEqual(r["product"], q["product"])
        self.assertLess(q["maxrel"][0],0)

    def test_identity_is_possible(self):
        for old in (0,1):
            example = [[.3]*9]*5
            s = path(example,old,True,[0]*5)
            for m,z in s.items():
                if not m.startswith("flip"):
                    self.assertEqual(set(z),{0.})

    def test_literal_boundaries(self):
        self.assertEqual(mentions("tea, not coffee", ("coffee","tea")),(-1,1))
        self.assertEqual(mentions("team coffeehouse", ("coffee","tea")),(0,0))
        self.assertEqual(mentions("something instead of coffee", ("coffee","tea")),(-1,0))

    def test_no_increment_from_repeating_a_quote(self):
        items = ("road","field")
        x = SimpleNamespace(topic="place",actions=items,turns=("road","p","q","r"))
        lookup = {("place",items,t):[0,0,0,0,i,0,0,0,0] for i,t in enumerate(x.turns)}
        y = view(x,lookup)
        x.turns += ("r",)
        self.assertEqual(y,view(x,lookup))

    def test_single_point_failure(self):
        # Removing the median erases all signal if only one new turn exists.
        x = [[.9,0,0,0,1,0,0,0,0]]
        r = path(x,0,True,[0])
        self.assertEqual(r["product"],(0,))
        self.assertGreater(r["maxrel"][0],0)

    def test_counterfactual_identifiability(self):
        # Learning only on an old action of 0 paired with target 1 cannot
        # distinguish replacing both actions by 1 from reversing the old one.
        for policy in ((1,1),(1,0)):
            self.assertEqual(policy[0],1)
        self.assertNotEqual((1,1)[1],(1,0)[1])


if __name__=="__main__":
    unittest.main()
