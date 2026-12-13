"""Independent enumeration checks for the attribution/decision equations."""
import itertools
import random
import unittest

from core.credit import Block, Cue, Filter, Link, Model


def enumerate_edges(block, state, exclusive=True, change=()):
    rows = []
    for j, cue in enumerate(block.cues):
        legal = [(None, cue.outside)]
        alternatives = [(None, 1.)]
        for edge in cue.links:
            preference = state[block.contexts[edge.source]]
            legal.append((edge.source, edge.weight * edge.factors[preference]))
            for v in (edge.factors, edge.reversed_factors):
                if v:
                    alternatives.append((edge.source, v[preference]))
        rows.append([alternatives[change[1]]] if change and j == change[0] else legal)
    total = 0.
    for matching in itertools.product(*rows):
        indexes = [k for k, _ in matching if k is not None]
        if exclusive and len(indexes) > len(set(indexes)):
            continue
        p = 1.
        for _, weight in matching:
            p *= weight
        total += p
    return total


def replay(model, blocks, ctx, replace=None):
    """Brute matching and full dense inference with unscaled messages."""
    v = list(model.prior)
    for b, block in enumerate(blocks):
        if not replace or replace[:2] != (b, -1):
            change = replace[1:] if replace and replace[0] == b else ()
            v = [w * enumerate_edges(block, x, model.exclusive, change)
                 for w, x in zip(v, model.profiles)]
        before, v = v, []
        for start, end, h, _ in model.groups:
            for j in range(start, end):
                v.append(sum(before[i] * (h / (end - start) + (i == j) * (1 - h))
                             for i in range(start, end)))
    return [sum(p for x, p in zip(model.profiles, v) if x[ctx] == a) / sum(v)
            for a in range(model.options)]


def block(rng, k):
    def factors():
        return tuple(rng.uniform(.1, 2) for _ in range(k))
    m = rng.randint(1, 3)
    cues = []
    for _ in range(rng.randint(0, 3)):
        weights = [rng.uniform(.1, 1) for _ in range(m+1)]
        mass = sum(weights)
        links = tuple(Link(i, w / mass, factors(), factors() if rng.random() < .5 else ())
                      for i, w in enumerate(weights[:-1]))
        cues.append(Cue(weights[-1] / mass, links))
    return Block(tuple(rng.randrange(2) for _ in range(m)), tuple(cues))


class AttributionTest(unittest.TestCase):
    def test_exact_partition_and_all_repairs(self):
        rng = random.Random(1612)
        for k, exclusive in itertools.product([2, 3], [True, False]):
            model = Model(2, k, exclusive=exclusive, repairs=True)
            for _ in range(12):
                b = block(rng, k)
                e = model.compile(b)
                for i, state in enumerate(model.profiles):
                    self.assertAlmostEqual(e.value[i], enumerate_edges(b, state, exclusive), places=11)
                    for j, alternatives in enumerate(e.forced):
                        for v, z in enumerate((e.omitted[j], *alternatives)):
                            ref = enumerate_edges(b, state, exclusive, (j, v))
                            self.assertAlmostEqual(z[i], ref, places=11)

    def test_every_margin_and_witness_against_replay(self):
        rng = random.Random(4923)
        for k, exclusive in [(2, True), (3, True), (2, False)]:
            model = Model(2, k, (.015, .24), .36, exclusive=exclusive, repairs=True)
            history = [block(rng, k) for _ in range(4)]
            f = Filter(model)
            for b in history:
                f.add(b)
            for ctx in range(2):
                expected = {None: replay(model, history, ctx)}
                for actual, ref in zip(f.forecast(ctx), expected[None]):
                    self.assertAlmostEqual(actual, ref, places=11)
                for alt in f.alternatives(ctx, "repair"):
                    key = (alt.block, alt.cue, alt.variant)
                    self.assertNotIn(key, expected)
                    expected[key] = replay(model, history, ctx, key)
                    for actual, ref in zip(alt.probabilities, expected[key]):
                        self.assertAlmostEqual(actual, ref, places=11)
                count = 1 + sum(bool(b.cues) + sum(1 + sum(1 + bool(e.reversed_factors) for e in c.links)
                                                    for c in b.cues) for b in history)
                self.assertEqual(len(expected), count)
                for inc in range(k):
                    choice = f.choose(ctx, inc, "repair")
                    ref = max(min(x[a] - x[inc] for x in expected.values()) for a in range(k) if a != inc)
                    self.assertAlmostEqual(choice.margin, ref, places=11)
                    values = expected[choice.witness]
                    self.assertAlmostEqual(values[choice.candidate] - values[inc], ref, places=11)
                    self.assertEqual(choice.action == inc, ref <= 1e-12)

    def test_two_positive_reactions_to_one_action(self):
        cue = Cue(.2, (Link(0, .8, (.4, 1.6), (1.6, .4)),))
        b = Block((0,), (cue, cue))
        f = Filter(Model(shared=0., repairs=True))
        self.assertEqual(f.choose(0, 0).action, 0)
        f.add(b)
        self.assertEqual(f.choose(0, 0, "point").action, 1)
        self.assertEqual(f.choose(0, 0, "cue").action, 1)
        self.assertEqual(f.choose(0, 0, "day").action, 0)
        self.assertEqual(f.choose(0, 0).action, 0)
        self.assertEqual(f.choose(1, 0).action, 0)
        f.add(b)
        self.assertEqual(f.choose(0, 0).action, 1)
        self.assertLessEqual(f.choose(0, 0, "repair").margin, f.choose(0, 0).margin)
        # True erasure means rebuilding the policy from scratch. An old action
        # fed back as incumbent would otherwise be sticky even with no data.
        rebuilt = Filter(f.model)
        rebuilt.add(Block((0,)))
        rebuilt.add(b)
        self.assertEqual(rebuilt.choose(0, 0).action, 0)
        self.assertEqual(rebuilt.choose(0, 1).action, 1)

    def test_ambiguous_target_can_move_the_decision(self):
        # The second cue strongly claims source 0. Removing it reallocates the
        # first cue. Simply subtracting the second cue's contribution misses it.
        e = Link(0, .45, (.4, 1.6))
        first = Cue(.1, (e, Link(1, .45, (1.6, .4))))
        second = Cue(.05, (Link(0, .95, (1., 1.)),))
        b = Block((0, 0), (first, second))
        f = Filter(Model(1, 2))
        f.add(b)
        self.assertLess(f.forecast(0)[1], .5)
        self.assertAlmostEqual(list(f.alternatives(0, "cue"))[1].probabilities[1], .5)
        other = Filter(Model(1, 2, exclusive=False))
        other.add(b)
        self.assertAlmostEqual(other.forecast(0)[1], .5)

    def test_long_history_and_no_evidence(self):
        f = Filter(Model())
        for _ in range(1000):
            f.add(Block((0,), (Cue(.1, (Link(0, .9, (.15, 1.85)),)),)))
        self.assertGreater(f.choose(0, 0).margin, .8)
        for _ in range(500):
            f.add(Block(()))
        self.assertAlmostEqual(f.forecast(0)[1], .5, places=4)
        f = Filter(Model(hazards=(1.,)))
        f.add(Block((0,), (Cue(.1, (Link(0, .9, (.15, 1.85)),)),)))
        self.assertEqual(f.choose(0, 0, "point").action, 0)

    def test_reject_invalid_inputs_without_mutation(self):
        f = Filter(Model())
        for b in (Block((0,) * 9), Block((), (Cue(1.),) * 13), Block((-1,)), Block((0,), (Cue(.4),)),
                  Block((1,), (Cue(.5, (Link(0, .5, (1., float("nan"))),)),)),
                  Block((1,), (Cue(.5, (Link(1, .5, (1., 1.)),)),)),
                  Block((1,), (Cue(.5, (Link(0, .25, (1., 1.)),) * 2),))):
            with self.assertRaises(ValueError):
                f.add(b)
        self.assertEqual(len(f.history), 0)
        for args in [(0, 0, "repair"), (-1, 0, "cue"), (0, 2, "delete"), (0, 1, "no")]:
            with self.assertRaises(ValueError):
                f.choose(*args)


if __name__ == "__main__":
    unittest.main()
