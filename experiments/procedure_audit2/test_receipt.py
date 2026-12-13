"""Synthetic local receipt checks, plus public user_a aggregate consistency."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit
from certify import build
from test_audit import calls, suite_fixture


class Receipts(unittest.TestCase):
    def fixture(self, folder):
        plan, proof, release, a, b = suite_fixture()
        plan["controls"] = {"procedure_replay/score.py":"a"*64}
        data = SimpleNamespace(proof=folder/"proof.json", plan_sha256=a, proof_sha256=b,
                               report_sha256="3"*64, receipt=None, scorer=folder/"score.py")
        message = dict(plan_sha256=a,proof_sha256=b,report_sha256=data.report_sha256)
        expected = (json.dumps(message, sort_keys=True, separators=(",",":"))+"\n").encode()
        emitted = folder/(b+".released.json")
        emitted.write_bytes(expected)
        return data,plan,release,proof,emitted,expected

    def test_final_receipt_and_pending_fail_closed(self):
        with TemporaryDirectory() as folder:
            data,plan,release,_,path,payload = self.fixture(Path(folder))
            self.assertEqual(audit.validate_receipt(data,plan,release),sha256(payload).hexdigest())
            data.report_sha256 = "5"*64
            with self.assertRaisesRegex(ValueError, "receipt differs"):
                audit.validate_receipt(data,plan,release)
            data.report_sha256 = "3"*64
            data.proof.with_name(data.proof.name+".pending").write_bytes(b"interrupted")
            with self.assertRaisesRegex(ValueError, "Unresolved scoring"):
                audit.validate_receipt(data,plan,release)

    def test_line_endings_cannot_excuse_source_changes(self):
        with TemporaryDirectory() as folder:
            data,plan,release,_,path,payload = self.fixture(Path(folder))
            lf = b"fixture line\n"
            crlf = lf.replace(b"\n",b"\r\n")
            data.scorer.write_bytes(lf)
            plan["controls"]["procedure_replay/score.py"] = sha256(crlf).hexdigest()
            for result in release["reports"].values():
                result["scorer_sha256"] = sha256(lf).hexdigest()
            path.write_bytes(payload.replace(b"\n",b"\r\n"))
            self.assertEqual(audit.validate_receipt(data,plan,release),sha256(payload).hexdigest())
            data.scorer.write_bytes(b"another fixture\n")
            with self.assertRaisesRegex(ValueError, "source differs"):
                audit.validate_receipt(data,plan,release)

    def test_unexpected_usage(self):
        for mutation in (dict(seconds=True),dict(seconds=float("inf")),dict(complete_usage=2),
                         dict(http_200=-1),dict(finish={"ok":2})):
            with self.assertRaises(ValueError):
                audit.meter(dict(calls(1),**mutation))

    def test_sign_resolution_and_no_artificial_replication(self):
        matrix = suite_fixture()
        self.assertEqual(len(matrix[0]["seeds"]),2)
        jobs = audit.validate_suite(*matrix)
        report = audit.summarize(jobs,["candidate:control"])
        scores = report["profiles"]["tiny:cap"]["contrasts"]["candidate:control"]
        self.assertEqual(scores["psa"]["n"],3)
        self.assertEqual(scores["psa"]["minimum_two_sided_sign_p"],0.25)
        self.assertEqual(scores["cs"]["minimum_two_sided_sign_p"],0.5)
        self.assertIsNone(scores["order_change"]["minimum_two_sided_sign_p"])

    def test_aggregate_development_recheck(self):
        report = build()
        v2 = report["releases"]["v2-D"]
        v3 = report["releases"]["v3-all"]
        self.assertEqual(v2["metric_summary"]["psa"]["aggregate_only"]["point"],21)
        self.assertEqual(v2["conditions"]["k_commit"]["aggregate"]["psa"],[14,14])
        self.assertEqual(v3["metric_summary"]["psa"]["direct_inside"],26)
        self.assertEqual(v3["conditions"]["fewshot"]["direct"]["psa"],21)
        self.assertEqual(v3["conditions"]["none"]["direct"]["psa"],7)
        self.assertEqual(v3["physical"]["attempts"],1451)
        self.assertEqual(v3["logical"]["attempts"],3369)
        for key in ("choices","predictions","prompt_digest","messages","truth","answers"):
            self.assertNotIn('"'+key+'"',json.dumps(report))


if __name__ == "__main__":
    unittest.main()
