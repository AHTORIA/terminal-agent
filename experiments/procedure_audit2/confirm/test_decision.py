"""Only fabricated counts and release files. Never inspect an external study.

The fixed public registration supplies method names, seeds and file hashes.
These are shape constraints for testing and say nothing about model quality.
"""
from __future__ import annotations

from contextlib import redirect_stdout
from copy import deepcopy
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import decision as d
import proof as p
from audit import meter, total, validate_suite
from test_audit import arm_fixture, calls


def fake_http(n):
    return dict(calls(n), finish={"stop": n} if n else {})


def make():
    plan = p.read(p.PLAN, p.PIN)
    proof = dict(plan_sha256=p.PIN, jobs={})
    release = dict(plan_sha256=p.PIN, reports={})
    for i, (name, profile) in enumerate(p.jobs(plan)):
        actor = name.split("--")[0]
        who = d.ACTORS.index(actor)
        cap = profile["budget"]
        base = next(x for x in plan["allowed"] if x["model"] == plan["models"][profile["model"]]
                    and x["cap"] == cap)
        run = dict(base, archive=plan["archives"][actor], sessions=99, messages=101, original_chars=41,
                   view_chars=40, visible="sim"+actor, probe_sha="sim-query"+actor)
        arms = profile["arms"]
        observed = [a for a in arms if not (a.startswith("log_") or a in ("none","fewshot")
                                             or a in p.RAW_EDITS)]
        algorithms, ledger = {}, {}
        for a in arms:
            rec = arm_fixture((0,2,8)[who], a in ("k_advice","signal_gradient7","signal_prompt_memory7"))
            edits = int(a in p.RAW_EDITS | p.FILTERED_EDITS)
            reads = 99 if a in observed else 0
            rec.update(editor=fake_http(edits), extraction=fake_http(reads), editor_windows=edits)
            for o in p.ORDERS:
                rec["outcomes"][o]["reader"] = fake_http(33)
            algorithms[a] = rec
            amortized = meter(calls(66+edits))
            for k,v in meter(calls(reads)).items():
                amortized[k] += v / len(observed)
            ledger[a] = dict(logical=meter(calls(66+edits+reads)), editor=meter(calls(edits)),
                             extraction=meter(calls(reads)), readers={o:meter(calls(33)) for o in p.ORDERS},
                             failed_reads={o:0 for o in p.ORDERS}, editor_cap=99 if cap=="cap" else None,
                             failed_extractions=0, failed_edits=0, slots_without_http=0, amortized=amortized)
        count = 99 + 66*len(arms) + sum(row["editor_windows"] for row in algorithms.values())
        proof["jobs"][name] = dict(files_sha256=sha256(str(i).encode()).hexdigest(), slots_per_order=33,
                                   sessions=99, arms=ledger, physical=meter(calls(count)),
                                   logical=total(r["logical"] for r in ledger.values()))
        release["reports"][name] = dict(archive=run["archive"], run=run, algorithms=algorithms,
                                        scorer_sha256=plan["controls"]["procedure_replay/score.py"],
                                        distinct_http_for_selected=fake_http(count))
    for k in ("physical","logical"):
        proof[k] = total(job[k] for job in proof["jobs"].values())
    return plan, proof, release


def emit(folder, proof, report):
    def write(name, content):
        data = (json.dumps(content, sort_keys=True, separators=(",",":"))+"\n").encode()
        path = folder/name
        path.write_bytes(data)
        return path, sha256(data).hexdigest()
    path, key = write("proof.json", proof)
    out, digest = write("report.json", dict(report, proof_sha256=key))
    (folder/(key+".started")).write_bytes(p.PIN.encode())
    write(key+".released.json", dict(plan_sha256=p.PIN, proof_sha256=key, report_sha256=digest))
    return SimpleNamespace(proof=path, proof_sha256=key, report=out, report_sha256=digest)


class SmallSample(unittest.TestCase):
    def test_exact_tail_and_discrete_quantiles(self):
        def calc(x):
            return d.sensitivity(dict(zip(d.ACTORS,x)), 5)
        for x, tail in (((1,1,1),.25), ((1,1,0),.5), ((0,0,0),1), ((1,-1,1),1), ((3,2,-1),.5)):
            info = calc(x)
            self.assertEqual(info["two_sided_tail"], tail, x)
            self.assertEqual(len(info["sign_sums"]), 8)
            self.assertEqual(len(info["sorted_resampled_sums"]), 27)
        info = calc((-1,0,1))
        self.assertEqual(info["cluster_quantiles"], [-.2,0.,.2])
        self.assertEqual(info["leave_one_out"], [-.1,.1])
        self.assertEqual([info[k] for k in ("wins","ties","losses")],[1,1,1])
        self.assertEqual([info["sorted_resampled_sums"].count(i) for i in range(-3,4)], [1,3,6,7,6,3,1])

    def test_no_seed_or_menu_inflation(self):
        for values in ([], [1], [2,3], [1,1,1.], [5,5,-6]):
            with self.assertRaises(ValueError):
                d.sensitivity(dict(zip(d.ACTORS,values)),5)

    def test_strongest_official_is_not_a_per_person_oracle(self):
        # Each rival wins on a different simulated person. Selecting a separate
        # winner per person creates a comparator no single method attains.
        scores = {d.PRIMARY:(12,12,12), "a":(28,0,0), "b":(0,28,0)}
        rows = {k:dict(psa=dict(zip(d.ACTORS,x))) for k,x in scores.items()}
        result = d.official_sensitivity(rows,["a","b"])
        self.assertEqual(result["full"]["best"],["a","b"])
        self.assertAlmostEqual(result["full"]["delta"], 8/84)
        self.assertEqual(result["omit"][d.ACTORS[0]]["best"], ["b"])
        self.assertEqual(result["omit"][d.ACTORS[1]]["best"], ["a"])
        self.assertEqual(result["cluster_wins"], 13)
        self.assertEqual(result["cluster_losses"], 14)
        self.assertEqual(result["cluster_best_including_ties"], dict(a=17,b=17))

    def test_directional_conjunctions_and_ties(self):
        plan, proof, release = make()
        jobs = validate_suite(plan, proof, dict(release, proof_sha256="f"*64), p.PIN, "f"*64)
        report = d.analyze(jobs)
        original = report["profiles"]
        self.assertTrue(all(r["passed"] for r in report["decisions"].values()))
        self.assertEqual(set(original["q4:cap"]["strongest_official"]), set(d.OFFICIAL))
        self.assertTrue(report["joint_model_replication"])
        for model,arm,metric,rule in (
                ("q4:cap","last","psa","P1"), ("q4:cap","prompt_memory1","psa","P2"),
                ("q4:cap","metaprompt_two7","psa","P2"), ("q4:cap","k_scope0","psa","P3"),
                ("smp:cap","k_commit","pet","P4"), ("q4:cap","k_commit","pet","P4"),
                ("smp:cap","log_last","psa","P5"), ("smp:cap","gradient7","psa","P5"),
                ("q4:native","gradient7","psa","P6"), ("q4:native","prompt_memory7","psa","P6")):
            tmp = deepcopy(original)
            tmp[model]["joint_hits"][arm]["totals"][metric] = 3*d.DENOM[metric]
            self.assertEqual([k for k,r in d.verdict(tmp).items() if not r["passed"]], [rule])
        # A larger aggregate cannot cancel the loss of one person under P1.
        hits = original["q4:cap"]["joint_hits"]
        hits["last"]["psa"][d.ACTORS[1]] = 21
        hits["last"]["totals"]["psa"] = 21
        hits[d.PRIMARY]["psa"][d.ACTORS[1]] = 20
        hits[d.PRIMARY]["totals"]["psa"] = 76
        self.assertFalse(d.verdict(original)["P1"]["passed"])

    def test_required_secondary_inequalities_and_sensitivity_only(self):
        plan, proof, release = make()
        jobs = validate_suite(plan, proof, dict(release, proof_sha256="f"*64), p.PIN, "f"*64)
        for job in jobs.values():
            if job["profile"] == "q4:native" and job["actor"] == d.ACTORS[1]:
                for arm in d.NATIVE:
                    job["arms"][arm]["cost"]["editor_failures"] = 1
        profiles = d.analyze(jobs)["profiles"]
        self.assertEqual(profiles["q4:native"]["official_zero_failed_windows"], [])
        self.assertIsNone(profiles["q4:native"]["best_clean_official_total"])
        rows = profiles["q4:cap"]["joint_hits"]
        rows["k_scope0"]["totals"]["pet"] = 15
        rows["k_commit"]["totals"]["psa"] = 84
        self.assertTrue(d.verdict(profiles)["P3"]["passed"])
        self.assertTrue(d.verdict(profiles)["P4"]["passed"])
        rows[d.PRIMARY]["totals"].update(pet=14, psa=83)
        self.assertFalse(d.verdict(profiles)["P3"]["passed"])
        self.assertFalse(d.verdict(profiles)["P4"]["passed"])


class Integrity(unittest.TestCase):
    def test_aggregate_pins_and_complete_cli(self):
        plan, proof, release = make()
        self.assertEqual(p.inspect(plan,proof)["conditions"], 282)
        with TemporaryDirectory() as folder:
            path = Path(folder)
            args = emit(path, proof, release)
            target = path/"summary.json"
            argv = ["decision.py", "--released", "--proof", str(args.proof), "--proof-sha256",
                    args.proof_sha256, "--report", str(args.report), "--report-sha256", args.report_sha256]
            for flag in ("--out", "--match"):
                with redirect_stdout(StringIO()), patch.object(sys,"argv",argv + [flag, str(target)]):
                    d.main()
            with self.assertRaises(FileExistsError), patch.object(sys,"argv",argv + ["--out", str(target)]):
                d.main()
            out = json.loads(target.read_bytes())
            self.assertEqual(out["summary"]["profiles"]["q4:cap"]["actors_with_cs"], 2)
            self.assertEqual(len(out["summary"]["jobs"]),12)
            self.assertEqual(out["profiles"]["q4:cap"]["joint_hits"]["none"]["totals"]["psa"], 0)
            self.assertEqual(out["profiles"]["q4:cap"]["joint_hits"]["k_advice"]["totals"]["psa"], 84)
            self.assertEqual(out["repeatability"][d.ACTORS[1]]["q4"]["none"]["forward"]["different"], 0)
            for key in ("choices","messages","truth","targets","prompt_digest","predictions"):
                self.assertNotIn('"'+key+'"',target.read_text(encoding="utf8"))

    def test_reject_incomplete_proof_and_extra_cost(self):
        plan, proof, _ = make()
        for mutate in (
            lambda data,job:data["jobs"].pop(next(reversed(data["jobs"]))),
            lambda data,job:job["arms"].pop("metaprompt_one7"),
            lambda data,job:job["arms"]["none"]["logical"].update(attempts=True),
            lambda data,job:job["arms"]["none"].update(slots_without_http=1),
            lambda data,job:job["arms"]["k_advice"]["extraction"].update(attempts=100),
            lambda data,job:job["arms"]["facts"]["extraction"].update(prompt=98),
            lambda data,job:job["arms"]["plain1"].update(editor_cap=None),
            lambda data,job:job["arms"]["plain1"]["editor"].update(milliseconds=float("inf")),
            lambda data,job:job.update(files_sha256="missing"),
        ):
            copy = deepcopy(proof)
            mutate(copy,next(iter(copy["jobs"].values())))
            with self.assertRaises(ValueError):
                p.inspect(plan,copy)

    def test_receipt_must_precede_report_and_pending_blocks(self):
        _, proof, release = make()
        for name in ("claim","receipt","pending"):
            with TemporaryDirectory() as folder:
                path = Path(folder)
                args = emit(path,proof,release)
                bad = dict(claim=args.proof_sha256+".started", receipt=args.proof_sha256+".released.json",
                           pending="proof.json.pending")[name]
                (path/bad).write_bytes(b"interrupted")
                with patch.object(d,"read",side_effect=AssertionError("report opened too early")):
                    with self.assertRaises(ValueError):
                        d.confirmed(args)

    def test_reject_unpaired_released_matrix(self):
        _, proof, release = make()
        for r in release["reports"].values():
            for a in r["algorithms"].values():
                a.pop("both_orders")
        with TemporaryDirectory() as folder:
            args = emit(Path(folder),proof,release)
            with self.assertRaisesRegex(ValueError, "Exact joint"):
                d.confirmed(args)


if __name__ == "__main__":
    unittest.main()
