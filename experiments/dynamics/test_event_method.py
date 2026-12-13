"""R10 controls against a brute-force grid, shock tests, split integrity. No remote access."""
from __future__ import annotations

from dataclasses import fields
from itertools import product
from pathlib import Path
import random
import unittest

from event_data import Input, load
from event_method import (CONTROLS, METHODS, action_inputs, encode, fit, frontier, literal,
                          result, tree_result)
from event_panels import panels
from event_score import predict


class TestDynamics(unittest.TestCase):
    def test_rejection_before_file_access(self):
        for split in ["holdout", "all", "unknown"]:
            with self.assertRaises(ValueError):
                load(Path("not-a-cache"), split)
        self.assertEqual([f.name for f in fields(Input)], ["topic", "actions", "turns"])

    def test_activation_and_staircase(self):
        thresholds = (0, .5, 1, 2)
        for prior, seq in product((0, 1), product([-2, -1, 0, 1, 2], repeat=4)):
            steps = list(frontier(prior, seq))
            for t in thresholds:
                out = [a for low, high, a in steps if low <= t and (high is None or high > t)]
                self.assertEqual(out, [result(prior, seq, t)])
                self.assertEqual(out[0], tree_result(prior, seq, t)[0])

    def test_exact_optimization(self):
        rng = random.Random(2)
        for _ in range(24):
            first = [rng.choice((0, 1)) for _ in range(60)]
            y = [rng.choice((0, 1)) for _ in first]
            stable = [bool(rng.randrange(2)) for _ in first]
            scores = [[rng.randrange(-4, 5)/3 for j in range(rng.randrange(1, 18))] for _ in first]
            observed = fit(first, scores, y, stable)
            trials = []
            for t in sorted({0., *(abs(v) for seq in scores for v in seq)}):
                guess = [result(i, s, t) for i, s in zip(first, scores)]
                k = sum(a == b for a, b in zip(y, guess))
                flips = sum(a != b and s for a, b, s in zip(first, guess, stable))
                trials.append((k, t, flips))
            for mode, best in (("zero", trials[0]), ("constrained", max(x for x in trials if 20*x[2] <= sum(stable))),
                               ("free", max(trials))):
                self.assertEqual(observed[mode], dict(correct=best[0], tau=best[1], flips=best[2]))

    def test_additive_prior_invariance_and_disagreement(self):
        task = Input("activity", ("blue", "red"), ("I prefer blue.", "New situation."))
        def slate(distortion=0.):
            table = {}
            for text in task.turns:
                for i, j, before, after in panels(task.topic, task.actions, text):
                    base = (i - 1) * (4 if j else -3)
                    table[before] = [base, 0, -1]
                    table[after] = [base + (1 if j else -1) - (distortion if i == 2 and j else 0), 0, -1]
            return table
        e = encode(slate(), task.topic, task.actions, task.turns[1])
        self.assertEqual(e.robust, 2.)
        self.assertEqual(encode(slate(3), task.topic, task.actions, task.turns[1]).robust, 0)
        self.assertEqual(e.raw_unanimous, 0)

    def test_action_order_relabeling(self):
        task = Input("plan", ("tea", "reading"), ("I like tea.", "Something new."))
        originals = {}
        for actions in (task.actions, task.actions[::-1]):
            table = {}
            signals = {}
            for text in task.turns:
                for i, j, before, after in panels(task.topic, actions, text):
                    table[before] = [0., 0., 0.]
                    table[after] = [2. if actions[j] == "reading" else 0., 0., 0.]
                signals[task.topic, actions, text] = encode(table, task.topic, actions, text)
            view = action_inputs(Input(task.topic, actions, task.turns), signals)
            props = {m: {v: dict(tau=0.5 if v != "zero" else 0.) for v in ("constrained", "free", "zero")}
                     for m in METHODS}
            guesses = predict(view, props, test_runtime=True)
            self.assertTrue(set(CONTROLS) <= guesses.keys())
            for m in METHODS:
                self.assertEqual(actions[guesses[m]], "reading", m)
                self.assertEqual(originals.setdefault(m, actions[guesses[m]]), "reading")
            # 2 logits is not 2 probability points. A cutoff of one is deliberately too large here.
            props["robust_probability"]["constrained"]["tau"] = 1.
            self.assertEqual(actions[predict(view, props)["robust_probability"]], "tea")
        self.assertIsNone(literal("steaming", task.actions))


if __name__ == "__main__":
    unittest.main()
