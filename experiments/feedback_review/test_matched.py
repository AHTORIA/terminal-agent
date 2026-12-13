"""Algebraic checks. No app bootstrap, data, or synthetic-world imports."""
from itertools import product
from math import fsum
import sys
import unittest
from unittest.mock import patch

from matched import equalize
from verify import Block, Cue, Link, Model, CONFIGS, condition, hand


class MarginalControl(unittest.TestCase):
    def test_default_entrypoint_preserves_type_and_no_collisions(self):
        moves = ((0, 1), (1, 0))
        block = hand(moves, (((0,), None), ((1,), None), ((), None)), (True, False, True))
        with patch.dict(sys.modules, {"core.credit": sys.modules["_r16review.credit"]}):
            result = equalize(block)
        self.assertIs(type(result), type(block))
        self.assertEqual(result, block)

    def test_one_source_formula(self):
        for count in (1, 2, 4, 12):
            block = hand(((0, 1),), (((0,), None),) * count, (True,) * count)
            result = equalize(block, model_type=Model)
            for row in result.cues:
                self.assertAlmostEqual(row.links[0].weight, .76 / (.24 + count*.76))
                self.assertAlmostEqual(row.outside, 1 - .76 / (.24 + count*.76))

    def test_first_derivative_matches_joint(self):
        moves, links = CONFIGS[-1]
        block = hand(moves, links, (True, False, True, False))
        def value(theta, do_match):
            def edge(e):
                values = tuple(1 + theta * (1 if x > 1. else -1) for x in e.factors)
                return Link(e.source, e.weight, values, values[::-1])
            b = Block(block.contexts, tuple(Cue(c.outside, tuple(edge(e) for e in c.links))
                                                 for c in block.cues))
            if do_match:
                b = equalize(b, model_type=Model)
            return Model(exclusive=not do_match).compile(b).value
        def slope(mode):
            delta = 1e-5
            a, b, c = (value(t, mode) for t in (-delta, 0., delta))
            return [(z-x) / (2*delta*y) for x, y, z in zip(a, b, c)]
        for a, b in zip(slope(False), slope(True)):
            self.assertAlmostEqual(a, b, places=8)

    def test_no_sign_signal_and_normalization(self):
        model = Model(exclusive=False)
        moves, links = CONFIGS[-1]
        structural = set()
        outcomes = []
        for signs in product((False, True), repeat=len(links)):
            result = equalize(hand(moves, links, signs), model_type=Model)
            structural.add(tuple((c.outside, *(e.weight for e in c.links)) for c in result.cues))
            outcomes.append(condition(model, result, signs).emission(.37))
        self.assertEqual(len(structural), 1)
        for masses in zip(*outcomes):
            self.assertAlmostEqual(fsum(masses), 1.)

    def test_null_only_and_three_options(self):
        blank = Block((), (Cue(1.),))
        self.assertEqual(equalize(blank, model_type=Model), blank)
        link = Link(0, .999999, (.8, 1., 1.2), (1.2, 1., .8))
        base = Block((0,), (Cue(.000001, (link,)),) * 4)
        x = equalize(base, contexts=1, options=3, model_type=Model)
        self.assertEqual(x.cues[0].links[0].factors, link.factors)
        self.assertGreater(x.cues[0].outside, .75)
        self.assertEqual(base.cues[0].outside, .000001)


if __name__ == "__main__":
    unittest.main()
