"""Offline checks for the fixed workload and archived numeric artifacts. No application imports."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pair_report
import report
from workload import marker, POSTS, PROTOCOL, sample, turn_id

RESULTS = Path(__file__).resolve().parents[2] / "results" / "r07"


class TestScale(unittest.TestCase):
    def test_cycle_and_clock(self):
        for n, days in zip(PROTOCOL["scales"], [17, 167, 500]):
            self.assertEqual((sample("a", n).day - sample("a", 1).day).days + 1, days)
        for p in PROTOCOL["profiles"]:
            rows = [sample(p, i) for i in range(1, 101)]
            self.assertEqual(Counter(t.kind for t in rows), Counter(PROTOCOL["cycle"] * 10))
            self.assertEqual(sum(t.kind in POSTS for t in rows), 50)
            self.assertTrue(all(f["value"] in t.text for t in rows for f in t.proposal["facts"]))
            self.assertEqual(rows[-3].target, turn_id(2))
            self.assertEqual(rows[-5].target, turn_id(91))
            self.assertEqual(rows[-4].target, turn_id(43))
            self.assertIn(marker(p, 10), rows[-10].text)
        self.assertNotEqual(marker("a", 5), marker("b", 5))

    def test_rank(self):
        summary = report.stats(range(1, 49))
        self.assertEqual((summary["n"], summary["p50"], summary["p95"]), (48, 24, 46))
        self.assertIsNone(report.stats([]))

    def test_numeric_pragma_formats(self):
        info = dict(pages=4, free_pages=1, db_bytes=16384)
        for size in ("4096", 4096):
            self.assertEqual(report.page_size(dict(info, page_size=size)), 4096)
        for size in ("4096 ", "4096.0", 2048):
            with self.assertRaises(ValueError):
                report.page_size(dict(info, page_size=size))

    def test_primary_recomputed(self):
        self.assertEqual(report.report(RESULTS / "raw"), report.load(RESULTS / "summary.json"))

    def test_rejects_incomplete_run(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            m = report.load(RESULTS / "raw" / "manifest.json")
            m["smoke"] = True
            (root / "manifest.json").write_text(json.dumps(m), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "complete"):
                report.report(root)

    def test_rejects_malformed_samples(self):
        data = report.load(RESULTS / "raw" / "raw-vault.json")["checkpoints"]["100"]
        data["rows"][-1] = data["rows"][0]
        with self.assertRaisesRegex(ValueError, "coverage"):
            report.validate_rows("vault", 100, data)
        data["checks"]["controls"]["rejected_swapped_file"] = False
        with self.assertRaisesRegex(ValueError, "controls"):
            report.validate_checks("vault", 100, data)

    def test_rejects_changed_bytes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            reference = RESULTS / "raw"
            (root / "manifest.json").write_bytes((reference / "manifest.json").read_bytes())
            (root / "raw-session.json").write_bytes((reference / "raw-session.json").read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "raw data digest"):
                report.report(root)

    def test_rejects_reordered_pair(self):
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / "pair.json"
            data = report.load(RESULTS / "crossover.json")
            data["rows"][0][2] = "vault"
            file.write_text(json.dumps(data), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "arm order"):
                pair_report.summarize(file)

    def test_paired_recomputed(self):
        self.assertEqual(pair_report.summarize(RESULTS / "crossover.json"),
                         report.load(RESULTS / "crossover-summary.json"))

    def test_legacy_retention(self):
        data = report.load(RESULTS / "retention.json")
        self.assertEqual(data["scripts"], {k: report.digest(report.HERE / k)
                                          for k in report.FILES | {"retention.py"}})
        self.assertEqual([r["change"] for r in data["checks"]], ["one", "all"])
        for record in data["checks"]:
            self.assertTrue(record["active_preferred"] and record["old_file_unchanged"])
            self.assertEqual(record["active_after"]["events"], 49 if record["change"] == "one" else 0)
            self.assertFalse(record["active_after"]["has_original"])
            self.assertTrue(record["backup_default_blocked"])
            self.assertEqual(record["backup_explicit_import"], record["before"])
            self.assertEqual(record["backup_reintroduced"],
                             bool(record["backup_explicit_import"]
                                  and record["backup_explicit_import"]["has_original"]))


if __name__ == "__main__":
    unittest.main()
