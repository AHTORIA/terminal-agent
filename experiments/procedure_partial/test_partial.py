"""Fictional choices and invented labels only. No route to a real study or release."""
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import partial as p

MENU = p.rules.MENU
WHO, GAP = p.MISSING


def fabricate(attribute="information_elicitation", changed=False):
    cells = [(c, k) for c in ("work", "personal") for k in MENU]
    hole = cells.index(("work", attribute))
    cells[12], cells[hole] = cells[hole], cells[12]
    pre = [cells[12]] * int(changed) + [x for x in cells if x != cells[12]][:5 - int(changed)]
    keys = pre + cells
    table = {}
    for actor in p.rules.PEOPLE:
        table[actor] = {uid: dict(persona_id=actor, context=c, attribute=a, setting=MENU[a][int(i < 5)],
                                  allowed_settings=list(MENU[a]))
                        for i, (uid, (c, a)) in enumerate(zip(p.rules.ITEMS, keys, strict=True))
                        if (actor, uid) != p.MISSING}
    return table, attribute


def simulated_jobs(table):
    jobs = {}
    for who in p.rules.PEOPLE:
        truth = [table[who][k]["setting"] if (who, k) != p.MISSING else MENU["information_elicitation"][0]
                 for k in p.rules.ITEMS]
        for model in p.rules.MODELS:
            for budget in p.rules.BUDGETS:
                arms = {}
                for arm in p.rules.ARMS[budget]:
                    picks = truth.copy()
                    if who == WHO and arm not in ("k_advice", "k_scope0", "signal_gradient7", "signal_prompt_memory7"):
                        picks[p.HOLE] = MENU["information_elicitation"][1]
                    arms[arm] = dict(choices={o: tuple(picks) for o in p.rules.ORDERS}, windows=1,
                                     errors=0, editor_errors={}, stops={})
                jobs[f"{who}--{model}--{budget}--s1729"] = dict(actor=who, model=model, budget=budget, arms=arms)
    return jobs


class MissingLabel(unittest.TestCase):
    def test_candidate_filter_and_fixed_endpoint(self):
        for attr, changed, expected in (("tone_formality", False, 3), ("tone_formality", True, 2),
                                        ("guidance_level", False, 2), ("guidance_level", True, 1)):
            table, visible = fabricate(attr, changed)
            before = deepcopy(table)
            options = p.completions(table, visible)
            self.assertEqual(len(options), expected)
            self.assertEqual(table, before)
            for case in options:
                info, labels = case[WHO]
                self.assertEqual(len(labels), 33)
                self.assertEqual(p.HOLE in info["endpoints"], changed)
                self.assertEqual(labels[p.HOLE][:2], ("work", attr))
                if changed:
                    self.assertNotEqual(labels[0][2], labels[p.HOLE][2])

    def test_only_registered_gap_and_schema(self):
        table, visible = fabricate()
        for bad in ("extra", "absent", "order", "duplicate", "unchanged", "wrong_person", "wrong_cue"):
            t = deepcopy(table)
            if bad == "extra":
                t[WHO][GAP] = t[WHO]["fin_01"]
            if bad == "absent":
                del t["user_b"]["fin_14"]
            if bad == "order":
                t[WHO]["fin_14"]["allowed_settings"].reverse()
            if bad == "duplicate":
                t[WHO]["fin_14"] = t[WHO]["fin_01"]
            if bad == "unchanged":
                t[WHO]["pre_01"]["setting"] = t[WHO]["fin_01"]["setting"]
            if bad == "wrong_person":
                t[WHO]["fin_03"]["persona_id"] = "user_b"
            with self.assertRaises(ValueError, msg=bad):
                p.completions(t, visible if bad != "wrong_cue" else "verbosity")

    def test_exact_projection_once_per_person(self):
        table, visible = fabricate()
        def simulated_read(base, actor, pattern):
            self.assertFalse(pattern.fullmatch("round_2/judge_input/fin_01/ground_truth.json"))
            self.assertFalse(pattern.fullmatch("round_1/steps/fin_12/transcript.jsonl"))
            result = {f"round_1/judge_input/{k}/ground_truth.json": json.dumps(v) for k, v in table[actor].items()}
            if actor == WHO:
                result[f"round_1/steps/{GAP}/transcript.jsonl"] = "\n".join(map(json.dumps, [
                    dict(kind="beat_enter", active_ix_tools=["IX_" + visible]),
                    dict(kind="simulator_turn", message="fictional request")]))
            self.assertTrue(all(pattern.fullmatch(k) for k in result))
            return result
        with patch.object(p.mp, "_records", side_effect=simulated_read) as reader:
            self.assertEqual(p.read_labels(None), (table, visible))
            self.assertEqual(reader.call_count, 3)

    def test_zero_credit_pet_and_four_way_intersection(self):
        case = p.completions(*fabricate("guidance_level", True))[0][WHO]
        both = [row[2] for row in case[1]]
        f, b = both.copy(), both.copy()
        f[1], b[2], f[-1], b[-2] = None, None, None, None
        choices = dict(forward=f, reverse=b)
        original = deepcopy(choices)
        normal = p.endpoints(case, choices, False)
        forced = p.endpoints(case, choices, True)
        self.assertEqual(normal["both"]["psa"], [26, 28])
        self.assertEqual(normal["both"]["pet"], [3, 5])
        self.assertEqual(forced["both"]["psa"], [25, 28])
        self.assertEqual(forced["both"]["pet"], [2, 5])
        self.assertEqual(forced["both"]["e4_cellwise"], [7, 10])
        self.assertEqual(choices, original)

    def test_full_cases_and_paired_bounds(self):
        table, visible = fabricate()
        jobs = simulated_jobs(table)
        answer = p.analyze(jobs, table, visible)
        legal, zero = answer["admissible"], answer["zero_credit"]
        self.assertFalse(answer["original_release_complete"])
        self.assertIsNone(answer["official_decisions"])
        self.assertEqual(answer["cases"], 3)
        self.assertEqual(answer["candidate_menu_index_zero_based"], {"C1": 0, "C2": 1, "C3": 2})
        for case in legal["scenarios"].values():
            self.assertEqual(len(case["decisions"]), 6)
            profiles = case["counts"]
            self.assertEqual(sum(len(actors) for group in profiles.values() for actors in group.values()), 282)
            same = [arms["k_advice"][WHO][menu]["psa"][0] for arms in profiles.values() for menu in p.VIEWS]
            self.assertEqual(len(set(same)), 1)
        by_case = [case["decisions"] for case in legal["scenarios"].values()]
        self.assertEqual([row["P1"]["passed"] for row in by_case], [True, False, False])
        self.assertEqual(legal["bounds"]["decisions"]["P1"]["passed"], "varies")
        self.assertEqual(zero["bounds"]["decisions"]["P1"]["passed"], "none")
        q4 = legal["bounds"]["profiles"]["q4:cap"]
        self.assertEqual(q4["paired_mean_delta"]["k_advice-k_scope0"]["psa"], [0, 0])
        self.assertEqual(q4["paired_mean_delta"]["k_advice-last"]["psa"], [-1/84, 1/84])
        k = q4["scores"]["k_advice"]["both"]
        self.assertEqual(k["psa"]["hits"], [83, 84])
        self.assertEqual(k["cs"]["contributing_people"], [0, 1])
        self.assertEqual(k["cs"]["undefined_cases"], 1)
        self.assertEqual(k["cs"]["mean"], [0, 0])
        self.assertEqual(zero["bounds"]["profiles"]["q4:cap"]["scores"]["k_advice"]["both"]["psa"]["hits"],
                         [83, 83])
        wire = p.r.encode(answer)
        self.assertNotIn(b'"choices"', wire)
        self.assertNotIn(b'"setting"', wire)
        self.assertEqual(p.r.digest(answer), p.r.digest(json.loads(wire)))

    def test_decision_disagreement_stops(self):
        table, visible = fabricate()
        case = p.completions(table, visible)[0]
        original = p.rules.decision
        def wrong(scores):
            result = original(scores)
            result["verdict"]["P4"] = not result["verdict"]["P4"]
            return result
        with patch.object(p.rules, "decision", side_effect=wrong):
            with self.assertRaises(ValueError):
                p.score_case(simulated_jobs(table), case)

    def test_conjunction_is_classified_as_a_whole(self):
        rows = [(True, False), (False, True)]
        self.assertEqual(p.classify(all(row) for row in rows), "none")
        self.assertEqual([p.classify(x) for x in zip(*rows)], ["varies", "varies"])
        self.assertEqual(p.classify([True]), "all")
        self.assertIsNone(p.span([None, None]))


class Guards(unittest.TestCase):
    def test_offline_full_export_and_reopen(self):
        """Use a virtual run tree. Check every real prediction parser path with invented bytes."""
        table, visible = fabricate()
        jobs = simulated_jobs(table)
        plan = p.verify.registration()
        proof = {"jobs": {}}
        finish = {"runs": {}}
        contents = {}
        with TemporaryDirectory() as folder:
            base = Path(folder)
            transport = dict(attempts=0, finish={})
            for key, actor, model, budget, ident in p.verify.sequence(plan):
                files = {}
                details = {}
                finish["runs"][key] = dict(files=files)
                proof["jobs"][key] = dict(arms=details)
                def remember(path, row):
                    files[path] = p.r.digest(row)
                    contents[base/"runs"/key/path] = row
                remember("config.json", dict(ident, sessions=99, messages=1, original_chars=1, view_chars=1,
                                             visible=actor, probe_sha=actor))
                for arm, entry in jobs[key]["arms"].items():
                    trials = {}
                    for order, picks in entry["choices"].items():
                        answers = []
                        for i, value in enumerate(picks):
                            token = p.r.digest([order, i, value])
                            files["reads/" + token + ".json"] = token
                            answers.append(dict(choice=value, domain="unclear", key=token))
                        trials[order] = dict(choices=answers, reader=transport, failures=[])
                    remember(arm + "/predictions.json", dict(arm=arm, updates=[], outcomes=trials,
                                                            editor=transport, shared_extraction=transport))
                    details[arm] = dict(failed_edits=0, failed_reads=dict(forward=0, reverse=0))
            state = SimpleNamespace(plan=plan, proof=proof, finish=finish, pins={"demo": 1}, totals={})
            args = SimpleNamespace(check=False, analyze=True, analysis_sha256=p.r.digest(state.pins),
                                   out=base/"demo", study=base, new_study=base, failure_log=None)
            read = p.r.read
            def virtual(path, pin):
                if path in contents:
                    data = contents.pop(path)
                    self.assertEqual(p.r.digest(data), pin)
                    return data
                return read(path, pin)
            with patch.object(p, "gate", return_value=state) as gate, patch.object(p, "failed_state"), \
                    patch.object(p, "read_labels", return_value=(table, visible)) as labels, \
                    patch.object(p.r, "read", side_effect=virtual), redirect_stdout(StringIO()):
                p.run(args)
                self.assertEqual(gate.call_count, 2)
                labels.assert_called_once()
            self.assertFalse(contents)
            self.assertEqual({x.name for x in args.out.iterdir()}, {"attempt.json", "partial.json"})
            report = p.r.read(args.out / "partial.json")
            self.assertEqual(report["admissible"]["bounds"]["decisions"]["P1"]["passed"], "varies")
            self.assertEqual(report["zero_credit"]["bounds"]["decisions"]["P1"]["passed"], "none")

    def test_frozen_public_sources(self):
        plan = p.verify.registration()
        manifest = dict(suite_path=str(p.EXP / "procedure_suite/suite.py"), plan_path=str(p.costs.PLAN))
        p.source_checks(plan, manifest)
        self.assertEqual(sha256(p.r.PLAN.encode()).hexdigest(), p.STARTED)
        self.assertEqual(sha256(p.PROOF.encode()).hexdigest(), p.PENDING)

    def test_failure_controls(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            log = root / "dummy.log"
            log.write_bytes(b"imaginary failure")
            claim, pending = root / "fiction.started", root / "check.json.pending"
            claim.write_bytes(b"example")
            pending.write_bytes(b"fiction")
            with patch.object(p.r, "PLAN", "example"), patch.multiple(
                    p, PROOF="fiction", FAILURE=p.r.fingerprint(log), STARTED=p.r.fingerprint(claim),
                    PENDING=p.r.fingerprint(pending)):
                p.failed_state(root, log)
                for name in ("all.writing", "all.json", "fiction.released.json"):
                    existing = root / name
                    existing.mkdir()
                    with self.assertRaises(ValueError):
                        p.failed_state(root, log)
                    existing.rmdir()
                pending.write_bytes(b"modified")
                with self.assertRaises(ValueError):
                    p.failed_state(root, log)

    def test_check_no_labels_and_exclusive_attempt(self):
        with TemporaryDirectory() as folder:
            args = SimpleNamespace(check=True, analyze=False, out=Path(folder)/"example", new_study=None)
            staged = SimpleNamespace(pins={"mock": 1}, totals={"conditions": 282})
            with patch.object(p, "gate", return_value=staged), patch.object(p, "read_labels") as labels, \
                    patch.object(p, "predictions", side_effect=ValueError("invented interruption")) as load:
                with redirect_stdout(StringIO()):
                    p.run(args)
                self.assertFalse(args.out.exists())
                args.check, args.analyze, args.analysis_sha256 = False, True, "0" * 64
                with self.assertRaises(ValueError):
                    p.run(args)
                self.assertFalse(args.out.exists())
                args.analysis_sha256 = p.r.digest(staged.pins)
                with self.assertRaisesRegex(ValueError, "invented"):
                    p.run(args)
                self.assertTrue((args.out/"attempt.json").exists())
                self.assertFalse((args.out/"partial.json").exists())
                with self.assertRaises(FileExistsError):
                    p.run(args)
                load.assert_called_once()
                labels.assert_not_called()


if __name__ == "__main__":
    unittest.main()
