"""Offline structural checks and synthetic counterexamples. No public conversation text is embedded."""
from __future__ import annotations

import itertools
import json
from pathlib import Path
import random
import unittest

import bind
from dev import DESIGN, people
from estimate import contrast, correct_holm
from intervene import Pair, mirror
from verify import ROOT, check_contrasts, load, verify


class TestR13(unittest.TestCase):
    def setUp(self):
        self.history = tuple(f"simple sample record spoken near lake number {word}" for word in (
            "plum", "pear", "jade", "cedar", "marble", "canyon", "coral", "lemon", "maple", "lilac",
            "ginger", "cobalt"))
        self.order = tuple(reversed(range(len(self.history))))
        self.index = bind.Index(self.history)

    def test_release_blocked_before_IO(self):
        with self.assertRaisesRegex(ValueError, "Only internal dev"):
            people(Path("definitely-does-not-exist"), "holdout")

    def test_aligned_budget(self):
        for i in bind.materialize(self.order):
            for method in ("center", "whole", "bound"):
                release = bind.materialize(self.order, {i}, method)
                self.assertEqual(len(set(release)), bind.K)
                if method != "center":
                    self.assertNotIn(i, release)

    def test_neighbor_reintroduces_source(self):
        revoked = 10
        self.assertIn(revoked, bind.materialize(self.order, {revoked}, "center"))
        self.assertNotIn(revoked, bind.materialize(self.order, {revoked}, "bound"))

    def test_unknown_reference_can_leak_by_backfill(self):
        # Deliberately outside the stress test's scope. A plausible UI target is ranked sixth.
        history = list(self.history)
        history[6] = "violet garden trams roll west before dawn"
        index = bind.Index(history)
        cues = json.dumps({"withdraw": history[6]})
        outputs = bind.decide(index, self.order, cues, DESIGN["methods"])
        self.assertNotIn(6, outputs["raw"])
        self.assertIn(6, outputs["hybrid/bound"])
        # A trusted direct reference to the true source avoids this unsafe guess.
        self.assertNotIn(6, bind.materialize(self.order, {6}))

    def test_backfill_for_all_seven_center_orderings(self):
        # Post-freeze invariant, independent of any split, wording, or resolver.
        # Blocking b of the first K visible items promotes exactly the next b.
        n = bind.K + 2
        for order in itertools.permutations(range(n)):
            expanded = tuple(dict.fromkeys(x for c in order for x in (c, c - 1) if x >= 0))
            visible = expanded[:bind.K]
            self.assertEqual(visible, bind.materialize(order))
            for b in (1, 2):
                for wrong in itertools.combinations(visible, b):
                    kept = tuple(x for x in visible if x not in wrong)
                    promoted = expanded[bind.K:bind.K + b]
                    self.assertEqual(kept + promoted, bind.materialize(order, wrong))

    def test_control_cannot_include_target_ID(self):
        with self.assertRaises(ValueError):
            bind.Request.parse(json.dumps({"withdraw": "an excerpt", "target": 5}))

    def test_mirrors_indistinguishable(self):
        pair = Pair(10, 11, True)
        for action in ("correct", "withdraw"):
            a, b = mirror("hypothetical request", self.index.words, pair, "ambiguous", action)
            self.assertEqual(a[0], b[0])
            self.assertEqual(a[1:], b[:0:-1])
            replies = bind.decide(self.index, self.order, a[0], DESIGN["methods"])
            self.assertTrue(all(not (a[1] not in r and a[2] in r and b[1] not in r and b[2] in r)
                                for r in replies.values()))

    def test_greedy_matches_assignment(self):
        rng = random.Random(717)
        slate = bind.materialize(self.order)

        class Matrix:
            def strength(self, cue, candidates):
                return {i: {"test": values[cue][i]} for i in candidates}

        for _ in range(100):
            values = {key: {i: rng.randrange(6) for i in slate} for key in ("a", "b")}
            out = bind.decide(Matrix(), self.order, '{"misattributed":"a","mine":"b"}', ["test"])
            expected = max(values["a"][i] + values["b"][j] for i, j in itertools.permutations(slate, 2))
            chosen, = set(slate) - set(out["test/greedy"])
            score = values["a"][chosen] + max(values["b"][j] for j in slate if j != chosen)
            self.assertEqual(expected, score)

    def test_exact_sign_and_holm(self):
        x = contrast([[1, 3, 5], [0, 3, 8]])
        self.assertEqual(x["p_sign"], 1 / 16)
        self.assertEqual(x["ties"], 8)
        data = correct_holm([{"p_sign": p} for p in (.1, .008, .01)])
        self.assertEqual([r["p_holm"] for r in data], [.1, .024, .024])

    def test_changed_comparison_fails(self):
        s = load(ROOT / "recheck.json")["statistics"]
        s["contrasts"][0]["counts"][0][0] += 1
        with self.assertRaises(ValueError):
            check_contrasts(s, load(ROOT / "freeze.json")["binder"])

    def test_summaries(self):
        self.assertIn(verify(), DESIGN["methods"])


if __name__ == "__main__":
    unittest.main()
