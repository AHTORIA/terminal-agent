"""Synthetic post-release and accounting checks. No study path or model input."""
from __future__ import annotations

import ast
from collections import Counter
from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parent))
import review as v
import test_rebuild

r, ledger, rules = v.r, v.ledger, v.rules


def receipt(a):
    a.proof_sha256 = r.fingerprint(a.proof)
    a.report_sha256 = r.fingerprint(a.report)
    a.proof.with_name(a.proof_sha256 + ".started").write_bytes(r.PLAN.encode())
    path = a.proof.with_name(a.proof_sha256 + ".released.json")
    r.note(path, plan_sha256=r.PLAN, proof_sha256=a.proof_sha256, report_sha256=a.report_sha256)
    return path


def aggregate(calls):
    return dict(attempts=len(calls), http_200=sum(c.get("http") == 200 for c in calls),
                tokens_metered=sum(c.get("input") is not None and c.get("output") is not None for c in calls),
                prompt=sum(c.get("input") or 0 for c in calls), output=sum(c.get("output") or 0 for c in calls),
                finish=dict(Counter(str(c.get("stop")) for c in calls)), functions={},
                http_seconds=round(sum(c.get("ms", 0) for c in calls) / 1000, 3))


def fake_event(key, stage, capacity=1, count=1):
    calls = [dict(http=200, input=10, output=1, ms=5.0, stage=stage, body="a"*64, prompt_digest="b"*64,
                  output_limit=dict(read=160, extract=256, edit=1536)[stage], stop="stop")
             for _ in range(count)]
    return dict(key=key, http=calls, cap=capacity, error=None if count else "SyntheticError",
                value=ledger.BASE if count else None, stage=stage)


def fixture(root):
    """Simulate 31 completed arms, shared reads and extraction, and a partial Gradient optimizer."""
    def save(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(r.encode(value))

    old, new = root / "source", root / "copy"
    cfg = dict(cap="cap", sessions=99)
    save(old / "config.json", cfg)
    save(new / "config.json", cfg)
    extracts = []
    for i in range(99):
        row = fake_event(r.digest(i), "extract", count=int(i > 0))
        extracts.extend(row["http"])
        save(old / f"signals/{i:03}.json", row)
    save(old / "verified.json", dict(usage=aggregate(extracts), readings=[{}]*99))
    branches = {}
    for order in rules.ORDERS:
        choices, calls, failures = [], [], []
        for i in range(33):
            key = r.digest([i, order])
            choices.append(dict(key=key))
            row = fake_event(key, "read")
            if i == 1:
                row.update(error="SyntheticError", value=None)
                row["http"][0]["http"] = 400
                failures.append([i, "SyntheticError"])
            calls.extend(row["http"])
            save(old / ("reads/" + key + ".json"), row)
        branches[order] = dict(choices=choices, reader=aggregate(calls), failures=failures)
    weekly = ledger.window_ends("gradient7", [44, 49, 52, 57, 61], [])
    for arm in rules.CAP_ARMS[:32]:
        extraction = [] if arm in (*rules.RAW, "none", "fewshot") or arm.startswith("log_") else extracts
        edits, updates = [], []
        ends = list(range(1, 100)) if arm in ("plain1", "prompt_memory1") else weekly if arm in rules.RAW else []
        if ends:
            save(new / arm / "predictions.json", dict(updates=[dict(after=i) for i in ends]))
        for i in ends:
            if arm == "gradient7" and i == 42:
                (old / r.PENDING).write_bytes(b"a"*64)
                break
            count = 2 if arm == "gradient7" else 1
            row = fake_event(r.digest([arm, i]), "edit", 99 - len(edits), count)
            if arm == "gradient7" and i == 7:
                row["http"][0] = dict(row["http"][0], input=None, http=None)
                del row["http"][0]["ms"]
            edits.extend(row["http"])
            save(old / arm / f"edits/{i:03}.json", row)
            updates.append(dict(after=i, attempted=count, failure=None, guide_size=len(ledger.BASE),
                                new_hash=ledger.digest(ledger.BASE), changed=False))
        if arm != "gradient7":
            save(old / arm / "predictions.json", dict(arm=arm, shared_extraction=aggregate(extraction),
                 editor=aggregate(edits), outcomes=branches, updates=updates))
    return old, new, 98+66+2*99+2*len(weekly)+10


class Costs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.old, cls.new, cls.expected = fixture(Path(tmp.name))
        cls.files = r.inventory(cls.old)["files"]
        cls.checked = r.inventory(cls.new)["files"]
        cls.matrix = ledger.cost(fake_event("a"*64, "edit", 27, 27)["http"])

    def test_unique_costs_and_partial_without_imputation(self):
        result = v.spending(self.matrix, self.old, self.files, self.new, self.checked)
        old = result["abandoned"]
        self.assertTrue(old["verified"])
        self.assertEqual(old["completed_arm_read_slots"], 2046)
        self.assertEqual(old["physical_read_files"], 66)
        self.assertEqual(old["logical_failed_read_slots"], 62)
        self.assertEqual(old["stages"]["extract"]["known"]["attempts"], 98)
        self.assertEqual(old["editors"]["gradient7"]["physical"]["attempts"], 10)
        self.assertEqual(old["pending_call_ceiling_under_cap"], 89)
        self.assertEqual(old["known_physical"]["attempts"], self.expected)
        self.assertEqual(old["known_physical"]["unknown_usage"], 1)
        self.assertEqual(old["stages"]["edit"]["missing_ms"], 1)
        self.assertEqual(old["zero_http_checkpoints"], 1)
        self.assertFalse(old["old_accuracy_computed"])
        total = result["known_physical_subtotal"]
        self.assertEqual(total["attempts"], self.expected + 27)
        self.assertEqual(total["prompt"], 10*(self.expected + 27 - 1))
        self.assertEqual(total["milliseconds"], 5*(self.expected + 27 - 1))
        self.assertEqual(total["http_200"], self.expected + 27 - 3)
        self.assertIsNone(result["exact_research_cost"])
        for field in ("attempts", "input", "output", "milliseconds"):
            self.assertIsNone(result["unresolved"][0][field])

    def test_missing_or_unallocated_receipt_withholds_total(self):
        for key in ("signals/002.json", "gradient7/edits/035.json", "extra.json"):
            files = self.files.copy()
            if key in files:
                del files[key]
            else:
                files[key] = "0" * 64
            result = v.spending(self.matrix, self.old, files, self.new, self.checked)
            self.assertFalse(result["abandoned"]["verified"])
            self.assertIsNone(result["known_physical_subtotal"])
            self.assertEqual(result["matrix_physical"], self.matrix)

    def test_bad_aggregate_and_cap_rejected(self):
        for key in ("plain1/predictions.json", "gradient7/edits/014.json"):
            path = self.old / key
            old = path.read_bytes()
            try:
                record = r.read(path)
                if key.startswith("plain"):
                    record["editor"]["attempts"] += 1
                else:
                    record["cap"] = 99
                path.write_bytes(r.encode(record))
                files = self.files | {key: r.fingerprint(path)}
                with self.assertRaises(ValueError):
                    v.abandoned(self.old, files, self.new, self.checked)
            finally:
                path.write_bytes(old)


class Gates(unittest.TestCase):
    def test_early_stop_then_complete_receipt(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = SimpleNamespace(proof=root / "check.json", report=root / "report.json",
                                proof_sha256="0"*64, report_sha256="1"*64, released=False)
            with self.assertRaisesRegex(ValueError, "authorization"):
                v.gate(a)
            a.released = True
            pending = root / "check.json.pending"
            pending.touch()
            with self.assertRaisesRegex(ValueError, "Scoring still pending"):
                v.gate(a)
            pending.unlink()
            a.proof.write_bytes(b"proof")
            a.report.write_bytes(b"report")
            path = receipt(a)
            self.assertEqual(v.gate(a)["receipt_lf_sha256"], v.lf_hash(path))
            path.write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "Incomplete release"):
                v.gate(a)

    def test_only_expected_roots(self):
        study = v.Study(Path("old"), Path("new"))
        self.assertEqual(study / "data", Path("old/data"))
        self.assertEqual(study / "runs", Path("new/runs"))
        self.assertEqual(study / "logs", Path("new/logs"))
        with self.assertRaises(KeyError):
            study / "other"

    def test_synthetic_reconstruction_release_and_bad_source(self):
        # Reuse the synthetic launcher fixture, with fake processes and no corpus.
        case = test_rebuild.Reconstruction()
        case.setUpClass()
        self.addCleanup(case.doCleanups)
        case.setUp()
        a = case.args
        ctx = case.prepare()
        a.finish_sha256 = r.execute(ctx, case.synthetic)
        records = r.verify(ctx)["runs"]
        a.proof, a.report = case.new / "check.json", case.new / "report.json"
        r.note(a.proof, plan_sha256=r.PLAN,
               jobs={k: dict(files_sha256=item["files_sha256"]) for k, item in records.items()})
        a.report.write_bytes(b"synthetic")
        receipt(a)
        a.released, a.summary, a.summary_sha256 = True, None, None
        synthetic = dict(launch=dict(verified=False), totals=dict(physical=ledger.cost([])))
        with patch.object(v.verify, "validate", return_value=synthetic) as validate:
            result = v.audit(a)
            self.assertFalse(result["launch"]["single_run_verified"])
            self.assertTrue(result["launch"]["two_stage_records_checked"])
            self.assertEqual(validate.call_args.args[0].study / "data", a.study / "data")
            # Fixture contains placeholder bytes, so old accounting cannot be asserted.
            self.assertIsNone(result["spending"]["known_physical_subtotal"])
            self.assertFalse(result["spending"]["abandoned"]["verified"])
            case.marker.write_bytes(b"4"*64)
            with self.assertRaisesRegex(ValueError, "Old receipts"):
                v.audit(a)
            self.assertEqual(validate.call_count, 1)


class Decisions(unittest.TestCase):
    def test_all_clauses_and_per_person_hits_match(self):
        scores = {(m,b): {name: {person: dict(psa=(i+t) % 29, pet=i % 6, windows=1, errors=0)
                                  for t, person in enumerate(rules.PEOPLE)}
                           for i,name in enumerate(rules.ARMS[b])}
                  for m in rules.MODELS for b in rules.BUDGETS}
        conclusions = rules.decision(scores)
        profiles = {}
        for (m, b), arms in scores.items():
            hits = {}
            for arm, people in arms.items():
                counts = {metric: {p: record[metric] for p, record in people.items()} for metric in ("psa", "pet")}
                hits[arm] = dict(**counts, totals={k: sum(v.values()) for k,v in counts.items()})
            official = rules.EDITORS if b == "cap" else rules.NATIVE
            top = max(hits[arm]["totals"]["psa"] for arm in official)
            profiles[m+":"+b] = dict(joint_hits=hits,
                strongest_official=[arm for arm in official if hits[arm]["totals"]["psa"] == top])
        source = r.REPO / "experiments/procedure_audit2/confirm/decision.py"
        body = ast.parse(source.read_text(encoding="utf8")).body
        verdict = next(node for node in body if isinstance(node, ast.FunctionDef) and node.name == "verdict")
        env = dict(PRIMARY=rules.PRIMARY, ACTORS=rules.PEOPLE, OFFICIAL=rules.EDITORS,
                   PAIR=[("signal_"+k, k) for k in ("prompt_memory7", "gradient7")])
        exec(compile(ast.Module(body=[verdict], type_ignores=[]), str(source), "exec"), env)
        decisions = env["verdict"](profiles)
        inputs = {"plan_sha256": r.PLAN}
        summary = dict(inputs=inputs, profiles=profiles, decisions=decisions,
                       joint_model_replication=all(decisions[k]["passed"] for k in ("P1", "P2", "P5")))
        v.compare(summary, conclusions, inputs)
        bad = deepcopy(summary)
        condition = bad["decisions"]["P4"]["conditions"]
        condition["smp:cap_pet_gain"] = not condition["smp:cap_pet_gain"]
        with self.assertRaisesRegex(ValueError, "preregistered clause"):
            v.compare(bad, conclusions, inputs)
        bad = deepcopy(summary)
        bad["profiles"]["smp:cap"]["joint_hits"]["last"]["pet"][rules.PEOPLE[0]] += 1
        with self.assertRaisesRegex(ValueError, "Joint hit count"):
            v.compare(bad, conclusions, inputs)


class FullMatrix(unittest.TestCase):
    def test_cross_root_validation_all_282_synthetic_arms(self):
        # Exercise the original validate(), ledger and rule engine end-to-end.
        # Only archive lookup is replaced with a fictional menu and fixed cuts.
        import test_referee
        plan = v.verify.registration()
        labels = test_referee.labels(different=False)
        info = rules.matrix(labels, test_referee.DUMMY)
        cuts = [44, 49, 52, 57, 61] + [99]*28
        with TemporaryDirectory() as tmp:
            old, new = Path(tmp) / "old", Path(tmp) / "new"
            (old / "data").mkdir(parents=True)
            (new / "runs").mkdir(parents=True)
            (new / "logs").mkdir()
            jobs, reports = {}, {}
            for key, actor, model, budget, ident in v.verify.sequence(plan):
                folder = new / "runs" / key
                jobs[key], reports[key] = self.synthesize(folder, budget, ident, cuts, labels)
            totals = {kind: ledger.sumcost(row[kind] for row in jobs.values()) for kind in ("logical", "physical")}
            args = SimpleNamespace(proof=new / "check.json", report=new / "all.json", released=True)
            proof_sha = r.note(args.proof, plan_sha256=r.PLAN, jobs=jobs, **totals)
            r.note(args.report, plan_sha256=r.PLAN, proof_sha256=proof_sha, reports=reports)
            receipt(args)
            v.gate(args)
            args.study = v.Study(old, new)
            args.proof_sha, args.report_sha = args.proof_sha256, args.report_sha256
            with patch.object(v.verify, "released_data", return_value=(info, cuts)) as lookup:
                result = v.verify.validate(args, plan)
                self.assertEqual(lookup.call_count, 3)
                self.assertTrue(all(c.args[0] == old / "data" for c in lookup.call_args_list))
            self.assertEqual(len(result["jobs"]), 12)
            self.assertEqual(sum(len(j["arms"]) for j in result["jobs"].values()), 282)
            self.assertEqual(result["totals"], totals)
            self.assertFalse(any(result["conclusions"]["verdict"].values()))

    def synthesize(self, folder, budget, ident, cuts, labels):
        def store(name, data):
            path = folder / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(r.encode(data))

        def cost(n):
            return dict(attempts=n, http_200=n, complete_usage=n, unknown_usage=0,
                        prompt=10*n, output=n, milliseconds=5*n)

        cfg = dict(ident, visible="x", probe_sha="y", sessions=99, messages=99, original_chars=99, view_chars=99)
        store("config.json", cfg)
        readings = [dict(reason="skip") for _ in range(99)]
        extracts = []
        for i in range(99):
            event = fake_event(r.digest(i), "extract")
            store(f"signals/{i:03}.json", event)
            extracts.extend(event["http"])
        store("verified.json", dict(readings=readings, usage=aggregate(extracts)))
        branches, published = {}, {}
        for order in rules.ORDERS:
            choices, calls = [], []
            for i, name in enumerate(rules.ITEMS):
                key = r.digest([order,i])
                read = fake_event(key, "read")
                read["value"] = dict(choice=labels[name]["setting"], domain="unclear")
                read["http"][0]["schema_digest"] = ledger.menu_digest(labels[name]["attribute"], order)
                choices.append(dict(key=key, guide_chars=len(ledger.BASE), guide_sha=r.digest(ledger.BASE),
                                    **read["value"]))
                calls.extend(read["http"])
                store("reads/" + key + ".json", read)
            branches[order] = dict(choices=choices, reader=aggregate(calls), failures=[])
            published[order] = dict(reader=cost(33), digest=r.digest(branches[order]), choices=[1]*5 + [0]*28,
                metrics=dict(psa=1.0, cs=None, pet=1.0, invalid=0,
                             counts=dict(psa=[28,28],pre=[5,5],pet=[5,5],cs=[0,0]),
                             auxiliary=dict(e3_cellwise=None,e4_cellwise=1.0)))
        arms = rules.ARMS[budget]
        users = {a for a in arms if a not in (*rules.RAW, "none", "fewshot") and not a.startswith("log_")}
        accounts, results, edits = {}, {}, 0
        for arm in arms:
            ext = extracts if arm in users else []
            updates, calls = [], []
            for end in ledger.window_ends(arm, cuts[:5], readings):
                cap = 99-len(calls) if budget == "cap" else None
                edit = fake_event(r.digest([arm, end]), "edit", capacity=cap)
                calls.extend(edit["http"])
                store(f"{arm}/edits/{end:03}.json", edit)
                updates.append(dict(after=end, changed=False, guide_size=len(ledger.BASE), attempted=1,
                                    failure=None, new_hash=r.digest(ledger.BASE)))
            edits += len(calls)
            store(arm + "/predictions.json", dict(arm=arm, shared_extraction=aggregate(ext), updates=updates,
                                                  editor=aggregate(calls), outcomes=branches))
            accounts[arm] = dict(extraction=cost(len(ext)), editor=cost(len(calls)),
                readers={o: cost(33) for o in rules.ORDERS}, failed_reads={o: 0 for o in rules.ORDERS},
                editor_cap=99 if budget == "cap" else None, failed_edits=0, failed_extractions=0,
                slots_without_http=0, logical=cost(66+len(ext)+len(calls)),
                amortized=cost(66/len(arms) + len(ext)/len(users) + len(calls)))
            results[arm] = dict(editor=cost(len(calls)), changes=0, editor_windows=len(calls), editor_errors={},
                both_orders=dict(psa=[28,28],pre=[5,5],pet=[5,5],cs=[0,0]), order_sensitive=0, outcomes=published)
        proof = dict(sessions=99, slots_per_order=33, arms=accounts, physical=cost(165+edits),
                     logical=cost(99*len(users)+66*len(arms)+edits), files_sha256=r.digest(ledger.inventory(folder)))
        report = dict(run=cfg, archive=cfg["archive"], algorithms=results, distinct_http_for_selected=proof["physical"],
                      scorer_sha256=v.verify.registration()["controls"]["procedure_replay/score.py"])
        return proof, report


if __name__ == "__main__":
    sys.addaudithook(v.offline)
    unittest.main()
