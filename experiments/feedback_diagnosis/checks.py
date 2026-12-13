"""Offline controls on invented inputs and the approved frozen generator only."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score
import supplement as extra
from score import pre


class Diagnosis(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.obs = pre.source(SNAPSHOT)[0]

    def setUp(self):
        obs = self.obs
        a, b, c = "verbosity", "tone_formality", "solution_breadth"
        d, e = pre.KNOWN

        def signal(domain, attr, k, good):
            return obs.Reading(domain, attr, obs.SETTINGS[attr][k], pre.SIGNS[int(not good)],
                               "unspecified", "eligible", "")

        self.rows = (signal(d, a, 0, True), signal(d, a, 0, False), signal(e, b, 0, True),
                     signal(e, b, 2, False), signal(d, a, 1, True), signal(e, b, 0, False),
                     signal(d, c, 1, True))
        design = [(1, a, d), (3, b, e), (7, a, d), (7, b, e), (7, a, e), (7, b, "unclear")]
        self.probes = [SimpleNamespace(attribute=k, cutoff=n) for n, k, _ in design]
        self.base = [(z, obs.SETTINGS[k][-1]) for n, k, z in design]
        self.actual = {mode: {order: self.base for order in pre.ORDERS}
                       for mode in (*pre.MODES, "none")}
        self.gold = [obs.SETTINGS[k][j % len(obs.SETTINGS[k])] for j, (_, k, _) in enumerate(design)]
        self.cutoffs = sorted({p.cutoff for p in self.probes})

    def test_copy_changes_only_eligible_sign(self):
        accepted, rejected = self.rows[:2]
        self.assertEqual(pre.copy_action(rejected), accepted)
        for r in (accepted, replace(rejected, reason="unverified"),
                  replace(rejected, stance="request"), replace(rejected, stance="unclear")):
            self.assertEqual(pre.copy_action(r), r)

    def test_reject_ternary_and_prefix(self):
        # Rejection of a different three-way option retains the older value.
        r, s = self.rows[2:4]
        self.assertIsNone(self.obs.target(s))
        self.assertEqual(self.obs.typed((r, s), "last"), self.obs.typed((r,), "last"))
        self.assertEqual(self.obs.typed((r, replace(r, stance="reject")), "last"), {})
        for mode in pre.MODES:
            a = pre.tables(self.obs, self.rows, self.probes, mode)
            b = pre.tables(self.obs, self.rows[:3], self.probes[:2], mode)
            self.assertEqual(a[:2], b)

    def test_routing_and_fallback(self):
        table = {"professional": "A", "any": "B"}
        self.assertEqual(pre.project(table, "professional", "primary"), "A")
        self.assertEqual(pre.project(table, "personal", "primary"), "B")
        self.assertIsNone(pre.project(table, "personal", "same"))
        self.assertEqual(pre.project(table, "personal", "opposite"), "A")
        self.assertIsNone(pre.project(table, "unclear", "opposite"))
        self.assertIsNone(pre.project({"professional": "A"}, "unclear", "fill"))
        self.assertEqual(score.fill([None, "B", None], ["X", "Y", None]), ["X", "B", None])
        self.assertRaises(ValueError, pre.project, table, "professional", "invented")

    def test_frozen_origins(self):
        groups = pre.cells(self.obs, self.probes, self.rows, self.actual)
        controls = {mode: {"anchored": {"observed": pre.direct(
            self.obs, self.probes, self.rows, mode, self.actual)}} for mode in pre.MODES}
        pre.confirm_cells(groups, self.actual, controls)
        # Unused cells still count against the budget.
        self.assertTrue(any(not item["indices"]["forward"] for item in groups))
        self.assertRaises(ValueError, pre.cells, self.obs, self.probes,
                          [replace(self.rows[0], domain="unclear")], self.actual)

    def test_lock_precedes_scoring(self):
        fake = SimpleNamespace(_answer_index=lambda *a, **kw: self.fail("premature label access"))
        with patch.object(pre, "freeze", return_value=({}, {"wrong": True}, fake)):
            self.assertRaises(ValueError, score.run, None, None, None)
            self.assertRaises(ValueError, extra.run, None, None, None)

    def test_stage_projection(self):
        stage = pre.read(pre.STAGE)
        original = pre.stage_projection(stage)
        for method in stage["algorithms"].values():
            for order in method["outcomes"].values():
                order["metrics"] = object()
                order["choices"] = object()
        self.assertEqual(original, pre.stage_projection(stage))
        stage["algorithms"]["not_approved"] = {}
        self.assertRaises(ValueError, pre.stage_projection, stage)

    def test_full_sign_enumeration(self):
        # Independent brute force constructs each entire ledger, reruns the
        # generator and checks the convolution using the same prefixes.
        raw = self.rows
        base = [choice for _, choice in self.base]
        cells = pre.cells(self.obs, self.probes, raw, self.actual)
        observed = [(j, asdict(r)) for j, r in enumerate(raw)]
        condition = extra.masks(cells, observed, self.cutoffs)

        def criteria(seq, rule):
            index = Counter()
            for i, r in enumerate(seq):
                if r.stance == "reject":
                    key = {"domain": r.domain, "global": 0,
                           "domain_action": (r.domain, r.attribute, r.setting),
                           "interval": (r.domain, sum(c <= i for c in self.cutoffs))}[rule]
                    index[key] += 1
            return index

        for mode in pre.MODES:
            def full(seq):
                out = []
                for q, (domain, fallback) in zip(self.probes, self.base):
                    table = self.obs.typed(seq[:q.cutoff], mode)
                    out.append(table.get((domain, q.attribute), fallback))
                return out

            def hits(seq):
                return [a == b for a, b in zip(seq, self.gold)]

            real = hits(full(raw))
            for scheme in ("domain", "global", "domain_action", "interval"):
                patterns = []
                for signs in product(pre.SIGNS, repeat=len(raw)):
                    sample = [replace(r, stance=s) for r, s in zip(raw, signs)]
                    if criteria(sample, scheme) == criteria(raw, scheme):
                        patterns.append(full(sample))
                if scheme == "interval":
                    result = extra.blocked(cells, condition, mode, "forward", base, self.gold, 2)
                else:
                    result = score.randomization(cells, mode, "forward", scheme, base, self.gold, 2)
                    var = [len(set(x)) > 1 for x in zip(*patterns)]
                    self.assertEqual(result["variable_early"], sum(var[:2]))
                    self.assertEqual(result["variable_final"], sum(var[2:]))
                self.assertEqual(result["assignments"], len(patterns))
                for tag, sl in (("early", slice(None, 2)), ("final", slice(2, None))):
                    values = sorted(sum(hits(o)[sl]) for o in patterns)
                    actual = sum(real[sl])
                    self.assertEqual(result[tag]["observed"], actual)
                    self.assertEqual(result[tag]["min"], values[0])
                    self.assertEqual(result[tag]["max"], values[-1])
                    self.assertEqual(result[tag]["tie"], values.count(actual))
                    self.assertEqual(result[tag]["at_least"], sum(v >= actual for v in values))
                    self.assertEqual(result[tag]["mean"], sum(values)/len(values))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    SNAPSHOT = parser.parse_args().snapshot
    unittest.main(argv=[sys.argv[0]], verbosity=2)
