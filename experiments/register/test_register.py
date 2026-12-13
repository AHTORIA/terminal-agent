"""In-memory mutation tests. No network, benchmark reader, or record writes."""
from __future__ import annotations

import copy
from pathlib import Path
import re
import runpy
import unittest
from unittest.mock import patch


api = runpy.run_path(str(Path(__file__).resolve().with_name("check.py")))
check = api["check"]
digest = api["digest"]
render = api["render"]
verify_report = api["verify_report"]


class RegisterTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = api["load"]()
        cls.stats = check(cls.original)

    def setUp(self):
        self.data = copy.deepcopy(self.original)
        self.rows = {row["id"]: row for row in self.data["entries"]}

    def fails(self, expression):
        with self.assertRaisesRegex(ValueError, expression):
            check(self.data)

    def test_checked_in_report(self):
        expected = render(self.data, self.stats)
        verify_report(expected, api["REPORT"].read_text("utf-8"))
        with self.assertRaisesRegex(ValueError, "differs"):
            verify_report(expected, expected + "extra material")
        tabular_rows = [line for line in expected.splitlines() if line.startswith("| **")]
        self.assertEqual(len(tabular_rows), self.stats["entries"])
        self.assertTrue(all(line.count("|") == 5 for line in tabular_rows))
        links = set(re.findall(r"\]\(([^)]+)\)", expected))
        remote = {url for url in links if url.startswith("https://")}
        self.assertEqual(len(remote), self.stats["urls"])
        self.assertEqual(len(links - remote), self.stats["local_targets"])

    def test_canonical_digest(self):
        # Object key order does not matter. Changing even one scope note matters.
        self.assertEqual(digest(self.data), digest(dict(reversed(self.data.items()))))
        self.rows["tutor"]["limit"] += "x"
        self.assertNotEqual(digest(self.original), digest(self.data))

    def test_proof_boundary_and_line_movement(self):
        read = Path.read_text
        calls = set()

        def audited_read(path, *args, **kwargs):
            name = path.relative_to(api["ROOT"]).as_posix()
            self.assertIn(name, api["ALLOWED_PROOF"] | {api["PINS"]})
            calls.add(name)
            return "\r\n" + read(path, *args, **kwargs).replace("\n", "\r\n")

        with patch.object(Path, "read_text", audited_read):
            self.assertEqual(check(self.data), self.stats)
        proofs = {file for row in self.rows.values() for file in row["evidence"]}
        self.assertEqual(calls, proofs | {api["PINS"]})

    def test_unapproved_file_rejected_before_open(self):
        with patch.object(Path, "read_text", side_effect=AssertionError("opened file")):
            with self.assertRaisesRegex(ValueError, "unapproved evidence"):
                api["proof_lines"]("research/unknown.md")

    def test_release_digest(self):
        self.rows["mhb"]["pins"]["mhb.zip"] = "f" * 64
        self.fails("digest mismatch")

    def test_cross_release_metadata(self):
        # All hashes are authentic but an input is attached to a different release.
        self.rows["gdb"]["pins"]["EA.jsonl"] = self.rows["emo"]["pins"].pop("EA.jsonl")
        self.fails("another release")

    def test_duplicate_key_or_resource(self):
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            api["unique"]([("a", 0), ("a", 1)])
        self.data["entries"].append(copy.deepcopy(self.rows["horizon"]))
        self.fails("bad id")

    def test_foreign_or_changed_link(self):
        # Still a real HTTPS URL but supported by another resource only.
        self.rows["esconv"]["source"][0] = self.rows["pm1"]["source"][0]
        self.fails("unverifiable URL")

    def test_changed_version(self):
        self.rows["mempa"]["version"] = "错误版本 deadbeef"
        self.fails("version not in evidence")

    def test_changed_anchor(self):
        lines = self.rows["locomo"]["evidence"]["research/AMEM.md"]
        lines[next(iter(lines))] = "0" * 64
        self.fails("evidence changed")

    def test_unsafe_relative_path(self):
        self.rows["esconv"]["results"] = ["results/../file.json"]
        self.fails("unsafe path")

    def test_result_without_evaluation(self):
        self.rows["benchpres"]["results"] = self.rows["tutor"]["results"]
        self.fails("unverified result")

    def test_incorrect_denominator(self):
        self.rows["esm"]["sums"]["检验题"][0] += 1
        self.fails("inconsistent count")

    def test_product_error(self):
        self.rows["tutor"]["products"]["每裁判评分格"][2] = 24
        self.fails("inconsistent count")

    def test_missing_round_despite_screening_rows(self):
        self.data["entries"].remove(self.rows["tutor"])
        self.fails("unrepresented rounds")


if __name__ == "__main__":
    unittest.main(verbosity=2)
