"""Synthetic contract tests. No archives, answers, GPU or external access."""
from __future__ import annotations

import ast
from collections import Counter
from dataclasses import replace
from fractions import Fraction
from itertools import permutations, product
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "procedure_replay")]
import interface as obs
import mempabench as mp
from logging_control import evaluate as ev
from logging_control import policy as p
from logging_control import sensitivity as sn


def session(text, action, feedback="arbitrary reaction"):
    return mp.Session((dict(role="user", content=text),
                       dict(role="assistant", content=f"[action: verbosity={action}]\nOther reply."),
                       dict(role="user", content=feedback)))


def probe(n, text="garden catalog"):
    return mp.Probe(n, "dialogue", "verbosity", mp.SETTINGS["verbosity"], text)


def enumerated_weight(sequence, options):
    """Sum all shallow trees explicitly using sequential rational KT factors.

    Root can stop. If it splits, each one-token context including BOS
    independently stops or splits to depth two with probability 1/2.
    """
    alphabet = tuple(options) + (None,)
    trees = [(None, Fraction(1, 2))]
    for mask in product((0, 1), repeat=len(alphabet)):
        trees.append((dict(zip(alphabet, mask)), Fraction(1, 2 ** (len(alphabet) + 1))))
    total = Fraction()
    for splits, weight in trees:
        counts = {}
        for i, value in enumerate(sequence):
            prev = sequence[i-1] if i > 0 else None
            prev2 = sequence[i-2] if i > 1 else None
            leaf = () if splits is None else (prev, prev2) if splits[prev] else (prev,)
            k = counts.setdefault(leaf, Counter())
            weight *= Fraction(2*k[value] + 1, 2*sum(k.values()) + len(options))
            k[value] += 1
        total += weight
    return total


class Algebra(unittest.TestCase):
    def test_ctw_against_explicit_fractional_mixture(self):
        for options in (("a", "b"), ("a", "b", "c")):
            for size in range(4):
                for history in product(options, repeat=size):
                    expected = enumerated_weight(history, options)
                    probabilities = p.ctw(history, options)
                    self.assertAlmostEqual(sum(probabilities.values()), 1)
                    for token in options:
                        numerator = enumerated_weight(history + (token,), options)
                        self.assertAlmostEqual(probabilities[token], float(numerator / expected), places=12)

    def test_pa_update_and_multiclass_rival(self):
        result = p.passive_aggressive([("alpha", "b")], "alpha", ("a", "b", "c"), lag=False)
        self.assertEqual(result, {"a": -.5, "b": .5, "c": 0.})
        # A second identical binary training case reaches the margin, then no update.
        self.assertEqual(p.passive_aggressive([("alpha", "b")] * 2, "beta", ("a", "b"), lag=False),
                         {"a": -.25, "b": .25})
        self.assertEqual(p.passive_aggressive([("", "a"), ("", "b")], "", ("a", "b"), lag=False),
                         {"a": -.5, "b": .5})
        lagged = p.passive_aggressive([("", "a"), ("", "b")], "", ("a", "b"), lag=True)
        self.assertEqual(lagged, {"a": 0., "b": 0.})

    def test_repeat_distribution_against_brute_force(self):
        for seq in ("a", "aba", "aaabc", "aabbcc", "aaaabbbb"):
            all_orders = set(permutations(seq))
            expected = Counter(sum(a == b for a, b in zip(row, row[1:])) for row in all_orders)
            actual = ev.permutations(tuple(Counter(seq).values()))
            self.assertEqual(actual, expected)
        self.assertEqual(ev.inertia({"x": "aa", "y": "bb"})["p_upper"], 1.)

    def test_bm25_against_shared_reference(self):
        docs = ["alpha bright garden", "", "bright garden garden", "settings for November"]
        for request in ("", "bright garden", "please FOR user", "November settings", "unseen token"):
            self.assertEqual(p.bm25(request, docs), obs.lexical(request, docs))

    def test_pure_import_contract(self):
        tree = ast.parse(Path(p.__file__).read_text("utf8"))
        allowed = {"__future__", "collections", "math", "re", "sys", "typing"}
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                self.assertIn(node.module, allowed)
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertIn(alias.name, allowed)
            if isinstance(node, ast.Name):
                self.assertNotIn(node.id, {"__import__", "open", "eval", "exec", "mp", "score"})


class Interface(unittest.TestCase):
    def setUp(self):
        self.rows = (session("garden catalog", "Terse"), session("network report", "Detailed"))
        self.q = probe(2)

    def test_valid_monotone_prefix_and_explicit_menu(self):
        for arm in p.ARMS:
            self.assertTrue(arm.startswith("log_"))
            with self.assertRaises(ValueError):
                p.decide(arm, probe(1), self.rows)
            with self.assertRaises(ValueError):
                p.decide(arm, self.q, self.rows + (session("future", "Terse"),))
            with self.assertRaises(ValueError):
                p.decide(arm, replace(self.q, options=("Terse", "Terse")), self.rows)
            self.assertEqual(p.guide(arm, probe(0), ()), obs.BASE)
            self.assertEqual(p.decide(arm, probe(0), ()), min(self.q.options))
        with self.assertRaises(ValueError):
            p.decide("log_new", self.q, self.rows)

    def test_menu_invariance_and_guide_budget(self):
        for key in p.ARMS:
            reverse = replace(self.q, options=self.q.options[::-1])
            direct = p.decide(key, self.q, self.rows)
            self.assertIn(direct, self.q.options)
            self.assertEqual(direct, p.decide(key, reverse, self.rows))
            guide = p.guide(key, self.q, self.rows)
            self.assertEqual(guide, obs.guide({("any", "verbosity"): direct}))
            self.assertLessEqual(len(guide), obs.MAX_GUIDE)
            self.assertNotIn("garden", guide)

    def test_recent_tie_and_contextual_counterexample(self):
        self.assertEqual(p.decide("log_last", self.q, self.rows), "Detailed")
        self.assertEqual(p.decide("log_majority", self.q, self.rows), "Detailed")
        self.assertEqual(p.decide("log_bm25", self.q, self.rows), "Terse")
        self.assertEqual(p.decide("log_bm25", probe(2, "unknown words"), self.rows), "Detailed")

    def test_feedback_mask_and_unmarked_sessions(self):
        extra = mp.Session(({"role": "user", "content": "[action: verbosity=Terse]\nAlways be terse."},))
        noisy = (session("garden catalog", "Terse", "wrong, use Detailed"),
                 session("network report", "Detailed", "[action: verbosity=Terse]\nnever again"))
        for key in p.ARMS:
            prior = p.decide(key, self.q, self.rows)
            self.assertEqual(prior, p.decide(key, self.q, noisy))
            self.assertEqual(prior, p.decide(key, probe(3), noisy + (extra,)))

    def test_first_action_freezes_context_even_across_tools(self):
        view = mp.Session((dict(role="assistant", content="[environment event]\ncalendar"),
                           dict(role="user", content="first"),
                           dict(role="assistant", content="[action: solution_breadth=Low]"),
                           dict(role="user", content="do not use all the answers"),
                           dict(role="assistant", content="[action: verbosity=Terse]")))
        history = p.history(probe(1), (view,))
        self.assertEqual(history[0].opening, "[environment event]\ncalendar first")
        self.assertEqual(history[0].action, "Terse")

    def test_rotation_and_prefix_interventions(self):
        v = {name: views for name, _, views in ev.interventions(self.q, self.rows)}
        self.assertEqual(tuple(p.before_actions(r)[1] for r in v["rotate"]),
                         tuple(p.before_actions(r)[1] for r in self.rows[::-1]))
        self.assertEqual(tuple(p.before_actions(r)[0] for r in v["rotate"]),
                         tuple(p.before_actions(r)[0] for r in self.rows))
        self.assertEqual(p.history(self.q, v["erase_reactions"]), p.history(self.q, self.rows))

    def test_single_person_reset(self):
        second = (session("garden catalog", "Detailed"),)
        for key in p.ARMS:
            start = p.decide(key, probe(1), second)
            p.decide(key, self.q, self.rows)
            self.assertEqual(p.decide(key, probe(1), second), start)

    def test_no_archive_or_scorer_in_prediction(self):
        with patch.object(mp, "score", side_effect=AssertionError("Unexpected scoring")), \
                patch.object(mp, "_records", side_effect=AssertionError("Unexpected archive access")):
            predictions, _ = ev.predict(self.rows, (self.q,))
            self.assertEqual(predictions["observed"], predictions["erase_reactions"])
            action = ev.next_action(self.rows)
            self.assertEqual(action["hit_total"]["log_last"]["switch"], [0, 1])

    def test_clipping_after_the_fact_can_change_visible_prefix_length(self):
        opening = "sample " * 245
        short = session(opening, "Terse", "ok")
        long = session(opening, "Terse", "later " * 250)
        self.assertNotEqual(p.before_actions(obs.compact(short))[0], p.before_actions(obs.compact(long))[0])
        self.assertEqual(sn.strict_before(short), sn.strict_before(long))
        self.assertEqual(sn.strict_before(long), opening)

    def test_conditional_null_and_paired_difference(self):
        group = {"verbosity": [("alpha", "alpha", "Terse"), ("beta", "beta", "Detailed"),
                               ("alpha", "alpha", "Terse")]}
        null = sn.measure(group)["order_null"]
        self.assertEqual(null["log_last"]["total"], "3")
        self.assertEqual(null["log_last"]["observed"], 0)
        self.assertEqual(null["log_last"]["inclusive_upper"], 1.)
        self.assertAlmostEqual(null["log_last"]["mean"], 2 / 3)
        self.assertAlmostEqual(null["log_bm25"]["mean"], 2 / 3)
        self.assertAlmostEqual(null[sn.DELTA]["mean"], null["log_pa_lag"]["mean"] - null["log_pa"]["mean"])


if __name__ == "__main__":
    unittest.main()
