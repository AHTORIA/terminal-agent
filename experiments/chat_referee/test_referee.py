"""Fabricated R34-shaped inputs only. This file never invokes frozen(), a worker or a model."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import referee as r

MARKER = "FAKE_CONTENT_FOR_TEST_ONLY"
RUNS = sorted(r.DEFAULT)


def synthetic_pairs():
    def side(symbol):
        turns = [dict(text=MARKER+(symbol if i == 0 else ""), new_session=i != 1,
                      now=f"2025-0{i+1}-01T12:00:00+08:00") for i in range(3)]
        return dict(turns=turns, must=["甲", "乙"], forbid=["丙"], guard_from=2,
                    fail_example="空", misc=MARKER)
    return [dict(id=f"test{i:02d}", mode="contrast" if i < 24 else "boundary",
                 relation=MARKER, a=side("A"), b=side("B")) for i in range(30)]


def fabricate(root, pairs, label):
    plan = r.collect.plan(pairs)
    root.mkdir()
    (root/"cases").mkdir()
    identity = dict(world=r.WORLD, adapter=f"fake/{label}.py", implementation=r.digest(label),
                    python="3.12.0", timeout=1800)
    r.write(root/"launch.json", dict(binding=identity, order=list(plan), start="fake"))
    for case, turns in plan.items():
        path = root/"cases"/case
        path.mkdir()
        if case == "test02a" and label == "smp_default":
            continue  # Interrupted before the start record. No retry.
        (path/"worker.stderr").write_text(MARKER, encoding="utf-8")
        records = [dict(event="start", turns=r.digest(turns)), dict(event="ready")]
        for i, turn in enumerate(turns, 1):
            records.append(dict(event="request", turn=i, input=r.digest(turn)))
            reply = MARKER + (case[-1] if i == 3 else "guard")
            if case[:-1] in ("test01", "test24") and i == 3:
                reply = MARKER + ("Ａ !" if case.endswith("a") else "a")
            if label == "q4_short" and case == "test05b" and i == 3:
                reply = "   "
            if label == "q4_default" and case == "test05b" and i == 3:
                records.append(dict(event="failure", elapsed_ns=10, kind="TimeoutError"))
                break
            records.append(dict(event="response", text=reply, ns=10, elapsed_ns=11, turn=i))
        else:
            records.append(dict(event="done", elapsed_ns=44))
        (path/"events.jsonl").write_bytes(b"".join(r.world.packed(row)+b"\n" for row in records))
    details, _ = r.collect.snapshot(root, pairs)
    r.write(root/"complete.json", details)
    return details, identity


def answers(packet, reviewer):
    form = r.ratings.template(packet)
    form.update(reviewer=reviewer, disclosure=MARKER)
    for item, row in zip(packet["items"], form["judgments"]):
        row.update(relation_ok=True, reason=MARKER)
        for s in ("left", "right"):
            ok = bool((item[s]["turns"][-1]["reply"] or "").strip())
            row[s].update(evidence=[MARKER if ok else ""]*2, quality=ok, reason=MARKER)
    return form


def lookup(form, token):
    return next(j for j in form["judgments"] if j["token"] == token)


class Check(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = TemporaryDirectory(prefix="example-", dir=HERE)
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.home = Path(cls.tmp.name)
        cls.pairs = synthetic_pairs()
        cls.roots = {label: cls.home/label for label in RUNS}
        cls.registry, runs = {}, {}
        for label, root in cls.roots.items():
            _, cls.registry[label] = fabricate(root, cls.pairs, label)
            runs[label] = r.collect.verified(root, cls.pairs, r.WORLD)
        nonce = "a"*64
        cls.packet, cls.key = r.ratings.package(cls.pairs, runs, r.WORLD, nonce)
        cls.bundle = cls.home/"bundle"
        cls.bundle.mkdir()
        r.write(cls.bundle/"packet.json", cls.packet)
        r.write(cls.bundle/"private.json", dict(keys=cls.key, nonce=nonce,
                                                runs={m: r.digest(x[0]) for m, x in runs.items()}))
        cls.a = answers(cls.packet, "Judge A")
        cls.b = answers(cls.packet, "Judge B")
        for i in (0, 1, 2):
            token = next(t for t, k in cls.key.items() if k["pair"] == f"test{i:02d}" and k["run"] == "q4_forest")
            row = lookup(cls.b, token)
            if i == 0:
                row["left"]["violations"] = [dict(turn=2, quote="guard", disclosure=True)]
            elif i == 1:
                row["relation_ok"] = False  # Already overridden by the same-text rule.
            else:
                row["left"]["evidence"][1] = ""
        cls.runs_and_forms = cls.pairs, cls.roots, cls.bundle, cls.a, cls.b

    def test_01_receipts(self):
        rec = r.validate_runs(self.roots, self.registry)
        self.assertEqual(len(rec), 8)
        self.assertEqual(rec["q4_short"]["failed"], 1)
        self.assertEqual(rec["smp_default"]["failed"], 1)
        self.assertNotIn(MARKER, json.dumps(rec))
        root = self.home/"partial"
        root.mkdir()
        launch = r.read(self.roots["q4_short"]/"launch.json")
        r.write(root/"launch.json", launch)
        (root/"cases"/launch["order"][0]).mkdir(parents=True)
        self.assertEqual(r.receipt(root, True)["started"], 1)
        with self.assertRaises(r.AuditError):
            r.receipt(root)
        (root/"cases"/launch["order"][2]).mkdir()
        with self.assertRaises(r.AuditError):
            r.receipt(root, True)
        modified = deepcopy(self.registry)
        modified["q4_full"]["timeout"] = 5
        with self.assertRaises(r.AuditError):
            r.validate_runs(self.roots, modified)
        with self.assertRaises(r.AuditError):
            r.parse_runs(["foo=first", "bar=first"])
        with self.assertRaises(r.AuditError):
            r.validate_runs({k: v for k, v in self.roots.items() if k != "q4_default"}, None)

    def test_02_shards(self):
        split, result = self.home/"split", self.home/"responses"
        out = r.split(self.packet, split, 13)
        self.assertEqual(out["shards"], 19)
        result.mkdir()
        for sub in sorted(split.iterdir()):
            self.assertEqual(set(x.name for x in sub.iterdir()), {"packet.json", "form.json"})
            shard = answers(r.read(sub/"packet.json"), "Judge A")
            shard["judgments"].reverse()
            r.write(result/(sub.name+".json"), shard)
        self.assertEqual(r.merge(self.packet, result), self.a)
        last = result/"0019.json"
        changed = r.read(last)
        changed["reviewer"] = "third"
        last.write_bytes(r.world.packed(changed))
        with self.assertRaises(r.AuditError):
            r.merge(self.packet, result)

    def test_03_dual(self):
        out = self.home/"audit"
        seal = r.audit(*self.runs_and_forms, out, self.registry)
        report = r.read(out/"report.json")
        self.assertEqual(r.digest(report), seal["report"])
        self.assertNotIn(MARKER, json.dumps(report))
        self.assertNotIn("Judge", json.dumps(report))
        self.assertNotIn("test01", json.dumps(report))
        self.assertEqual(len(report["first"]["comparisons"]), 28)
        self.assertEqual(report["review_pairs"], 3)
        self.assertIsNone(report["adjudicated"])
        first, second = (report[name]["summary"]["q4_forest"] for name in ("first", "second"))
        self.assertEqual((first["strict"], first["contrast"], first["boundary"]), (29, 23, 6))
        self.assertEqual(first["relation_only_fail"], 1)
        self.assertTrue(first["engineering_gate"])
        self.assertEqual((second["strict"], second["disclosures"]), (27, 1))
        self.assertFalse(second["engineering_gate"])
        self.assertEqual(report["agreement"]["q4_forest"]["pair_agreement"], 28)
        self.assertEqual(report["agreement"]["q4_forest"]["official_differences"], 2)
        self.assertEqual(report["agreement"]["q4_forest"]["raw_relation_differences"], 1)
        self.assertEqual(report["first"]["summary"]["q4_default"]["failed_runs"], 1)
        self.assertEqual(report["first"]["summary"]["q4_default"]["pairs"], 30)
        queue = r.read(out/"review"/"packet.json")
        third = answers(queue, "Judge C")
        out2 = self.home/"third"
        r.audit(*self.runs_and_forms, out2, self.registry, third)
        resolved = r.read(out2/"report.json")
        self.assertEqual(resolved["first"], report["first"])
        self.assertEqual(resolved["second"], report["second"])
        self.assertEqual(resolved["adjudicated"]["summary"], report["first"]["summary"])
        with self.assertRaises(FileExistsError):
            r.audit(*self.runs_and_forms, out)
        with self.assertRaises(r.AuditError):
            r.audit(*self.runs_and_forms, self.home/"wrong", ruling=self.a)

    def test_04_falsification(self):
        sample = dict(world=r.WORLD, items=self.packet["items"][:1])
        for change in ("duplicate", "forged", "window", "empty", "stale", "quality"):
            form = answers(sample, "Judge A")
            row = form["judgments"][0]
            if change == "duplicate":
                form["judgments"].append(row)
            if change == "forged":
                row["left"]["evidence"][0] = "not present"
            if change == "window":
                row["left"]["violations"] = [dict(turn=1, quote=MARKER, disclosure=True)]
            if change == "empty":
                row["right"]["reason"] = ""
            if change == "stale":
                form["packet"] = "0"*64
            if change == "quality":
                row["left"]["quality"] = 1
            with self.assertRaises(r.AuditError):
                r.decisions(sample, form, r.digest)
        another = {**self.b, "reviewer": " Ｊudge Ａ "}
        with self.assertRaises(r.AuditError):
            r.audit(self.pairs, self.roots, self.bundle, self.a, another, self.home/"bad-name")

    def test_05_tampered_log(self):
        path = self.roots["smp_default"]/"cases"/"test00a"/"events.jsonl"
        before = path.read_bytes()
        try:
            path.write_bytes(before.replace(b"guard", b"xxxxx"))
            with self.assertRaises(ValueError):
                r.audit(*self.runs_and_forms, self.home/"tamper")
        finally:
            path.write_bytes(before)

    def test_06_cli_no_content(self):
        def run(*params):
            return subprocess.run([sys.executable, "-I", "-B", "-X", "utf8", str(HERE/"referee.py"), *params],
                                  text=True, encoding="utf-8", capture_output=True, timeout=60)
        status = run("receipt", "--run", "q4_default="+str(self.roots["q4_default"]))
        self.assertEqual(status.returncode, 0)
        self.assertEqual(json.loads(status.stdout)["q4_default"]["failed"], 1)
        self.assertNotIn(MARKER, status.stdout+status.stderr)
        form = self.home/"filled.json"
        r.write(form, self.a)
        checked = run("check", "--packet", self.bundle/"packet.json", "--form", form)
        self.assertEqual(checked.returncode, 0)
        self.assertEqual(json.loads(checked.stdout)["items"], 240)
        self.assertNotIn(MARKER, checked.stdout+checked.stderr)
        form.write_bytes(MARKER.encode())
        rejected = run("check", "--packet", self.bundle/"packet.json", "--form", form)
        self.assertNotEqual(rejected.returncode, 0)
        self.assertNotIn(MARKER, rejected.stdout+rejected.stderr)

    def test_07_gate_boundaries(self):
        import review_core
        items = r.ratings.grade(self.packet, self.key, self.a)["records"]["q4_full"]
        for c, b, expected in ((14, 5, True), (13, 6, False), (23, 4, False), (0, 0, False)):
            copy = deepcopy(items)
            left = {"contrast": c, "boundary": b}
            for item in copy.values():
                mode = item["mode"]
                if item["passed"] and left[mode]:
                    left[mode] -= 1
                else:
                    item["relation"] = item["passed"] = False
            scores = review_core.summarize(copy)
            self.assertEqual(scores, r.ratings.summarize(copy))
            self.assertEqual(scores["strict"], c+b)
            self.assertIs(scores["engineering_gate"], expected)

    def test_08_different_packet(self):
        copy = deepcopy(self.a)
        copy["packet"] = "1"*64
        with self.assertRaises(ValueError):
            r.audit(self.pairs, self.roots, self.bundle, self.a, copy, self.home/"mismatch")


if __name__ == "__main__":
    unittest.main(verbosity=2)
