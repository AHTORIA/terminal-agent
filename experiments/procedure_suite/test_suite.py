"""R14P suite regression. No labels, sockets, server, model files or external calls."""
from __future__ import annotations

from contextlib import redirect_stdout, ExitStack
from io import StringIO
import json
import os
from pathlib import Path
from shutil import copytree
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
DEV = None
if __name__ == "__main__":
    def offline(event, args):
        if event in {"socket.connect", "socket.getaddrinfo", "socket.bind", "subprocess.Popen"}:
            raise RuntimeError("Offline tests only")
    sys.addaudithook(offline)
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    if "--dev-root" in sys.argv:
        index = sys.argv.index("--dev-root")
        DEV = Path(sys.argv[index+1])
        del sys.argv[index:index+2]

import suite as s
from suite import rp, mp, obs
from native import Meter
import httpx


def forbidden(*args, **kwargs):
    raise AssertionError("Access to real data or labels is forbidden")


def synthetic(root, actor):
    if actor not in {"user_a", "synthetic"}:
        raise AssertionError("Unexpected actor")
    sessions = tuple(mp.Session((dict(role="user", content=x),)) for x in ("first", "broken input", actor))
    probes = tuple(mp.Probe(n, "dialogue", "verbosity", mp.SETTINGS["verbosity"], text)
                   for n, text in ((1, "before"), (3, "broken read"), (3, "final " + actor)))
    return sessions, probes


def scripted(meter, system, data, scheme, limit):
    # No HTTP client. The real request-meter hooks receive in-memory messages.
    body = dict(response_format=scheme, max_tokens=limit, messages=[
        dict(content=system, role="system"), dict(content=data, role="user")])
    request = httpx.Request("POST", "http://127.0.0.1:1/v1/chat/completions", json=body)
    meter.start(request)
    if "broken" in data:
        meter.finish(httpx.Response(503, json={}))
        raise ValueError("Synthetic failure")
    meter.finish(httpx.Response(200, json=dict(usage=dict(prompt_tokens=2, completion_tokens=1),
                 choices=[dict(message=dict(content=""), finish_reason="stop")])))
    if system == obs.EDIT:
        return {"guide": obs.BASE}
    if system == obs.EXTRACT:
        return dict(domain="unclear", attribute="unknown", stance="unclear", setting="unknown",
                    scope="unspecified", quote="", fact="")
    if system in (rp.focused.INTRO+rp.focused.DIRECTIVE,rp.focused.INTRO+rp.focused.RESPONSE):
        return dict(domain="unclear",verdict="none",evidence="none",duration="unspecified",fact="")
    assert system in (obs.READER,rp.focused.DECIDE)
    return dict(domain="professional", choice=scheme["json_schema"]["schema"]["properties"]["choice"]["enum"][0])


def replay(folder, job, server, model_path, logs):
    raw, probes = logs
    opts = SimpleNamespace(actor=job.actor, budget=job.ident["cap"], out=folder, model=model_path,
                           server=server, orders=job.ident["orders"], seed=job.ident["seed"],
                           output=job.ident["output"], observer=job.ident["observer"],
                           reader=job.ident["reader"],guide_limit=job.ident["guide_limit"])
    ident = rp.identity(opts)
    if ident != job.ident:
        raise AssertionError("Plan is not replay-compatible")
    rp.write_once(folder/"config.json", dict(ident, **s.feature_identity(raw, probes)))
    meter = Meter()
    chat = (meter, meter, SimpleNamespace(poll=lambda: None))
    with patch.object(rp, "structured", scripted), redirect_stdout(StringIO()):
        readings, calls = (), []
        if any(obs.needs_readings(a) for a in job.arms):
            readings, calls = rp.extract(chat, folder, tuple(obs.compact(x) for x in raw),opts.observer)
        for arm in job.arms:
            rp.run_arm(opts, chat, arm, tuple(obs.compact(x) for x in raw), probes, readings, calls)


def fake_score(root, predictions, actor):
    if len(predictions) != 3:
        raise AssertionError("Dropped probe")
    return dict(invalid=predictions.count(None), counts=dict(psa=[0, 2], cs=[0, 1], pet=[0, 1], pre=[0, 1]))


def fixtures(base):
    server, model = base/"server.bin", base/"model 'one'.bin"
    server.write_bytes(b"fake binary")
    model.write_bytes(b"fake model")
    return server, model


def rewrite(path, change):
    doc = s.read(path)
    change(doc)
    path.write_text(json.dumps(doc), encoding="utf8")


class Matrix(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        for key, value in dict(PRE=("p",), FINAL=("x", "y"), PROBE_IDS=("p", "x", "y"),
                               load=synthetic, _records=forbidden, _answer_index=forbidden,
                               score=forbidden).items():
            stack.enter_context(patch.object(mp, key, value))
        stack.enter_context(patch.dict(mp.HASHES, synthetic="1"*64))
        cls.base = Path(stack.enter_context(TemporaryDirectory(dir=HERE)))
        cls.server, cls.model = fixtures(cls.base)
        cls.plan_file = cls.base/"plan.json"
        cls.actors = ["user_a", "synthetic"]
        argv = ["suite.py", "freeze", "--plan", str(cls.plan_file), "--actors", *cls.actors, "--model",
                "toy="+str(cls.model), "--server", str(cls.server), "--profile", "toy:cap:none,facts,last,plain7",
                "--profile", "toy:native:none,plain7"]
        with patch.object(sys, "argv", argv), redirect_stdout(StringIO()):
            s.main()
        cls.plan_sha = s.file_sha(cls.plan_file)
        cls.plan = s.verified_plan(cls.plan_file, cls.plan_sha)
        cls.jobs = list(s.jobs(cls.plan))
        for j in cls.jobs:
            replay(cls.base/"template"/j.key, j, cls.server, cls.model, synthetic(None, j.actor))

    def setUp(self):
        temp = TemporaryDirectory(dir=HERE)
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.runs = copytree(self.base/"template", self.folder/"runs")
        self.args = SimpleNamespace(root=self.folder/"unused", runs=self.runs, out=self.folder/"report.json",
                                    sha256=self.plan_sha, release=True, proof=self.folder/"proof.json",
                                    plan=self.plan_file, model=["toy="+str(self.model)], server=self.server,
                                    jobs=None, select=None, resume=False)
        self.first, self.last = self.runs/self.jobs[0].key, self.runs/self.jobs[-1].key

    def check(self):
        ledger = s.preflight(self.plan, self.args.root, self.runs, self.plan_sha)
        s.write_once(self.args.proof, ledger)
        self.args.proof_sha256 = s.file_sha(self.args.proof)
        return ledger

    def blocked(self):
        with patch.object(s.audit, "main", side_effect=forbidden) as api, self.assertRaises(
                (FileNotFoundError, ValueError)):
            s.release(self.args, self.plan)
        api.assert_not_called()
        self.assertFalse(self.args.out.exists())
        self.assertFalse(self.args.proof.with_name("proof.json.pending").exists())

    def test_focused_reader_and_observer(self):
        plan = s.protocol(["user_a"], {"toy":s.file_sha(self.model)}, s.file_sha(self.server), [91],
                          list(obs.ORDERS), 1536,[dict(model="toy",budget="native",arms=["facts","last"])],
                          "anchored", "menu")
        j, = s.jobs(plan)
        self.assertEqual(j.ident["read_limit"],160)
        runs = self.folder/"v2"
        replay(runs/j.key,j,self.server,self.model,synthetic(None,j.actor))
        ledger = s.preflight(plan,None,runs,s.digest(plan))
        self.assertEqual(ledger["jobs"][j.key]["arms"]["last"]["failed_extractions"],1)
        doc = runs/j.key/"signals/000.json"
        rewrite(doc,lambda d:d["http"][0].update(output_limit=128))
        with self.assertRaisesRegex(ValueError,"limit"):
            s.preflight(plan,None,runs,s.digest(plan))
        rewrite(doc,lambda d:d["http"][0].update(output_limit=256,schema_digest="3"*64))
        with self.assertRaisesRegex(ValueError,"schema"):
            s.preflight(plan,None,runs,s.digest(plan))

    def test_schedule_powershell_and_disjoint_budgets(self):
        self.assertEqual(len(set(j.key for j in self.jobs)), 4)
        script = s.commands(self.plan, self.args)
        self.assertEqual(script.count("--release"), 2)
        self.assertEqual(script.count("--freeze"), 4)
        self.assertIn("model ''one''.bin", script)
        self.assertNotIn("score.py", script)
        self.args.jobs, self.args.select, self.args.resume = [1], "fact*,none", True
        subset = s.commands(self.plan, self.args)
        self.assertIn("'--arms' 'facts' 'none' '--resume'", subset)
        self.args.jobs = [2]
        with self.assertRaises(ValueError):
            s.commands(self.plan, self.args)

    def test_multi_seed_model_and_prefix(self):
        arms = s.methods("signal_*")
        profiles = [dict(model=m, budget="cap", arms=arms) for m in ("a", "b")]
        plan = s.protocol(self.actors, {"a":"a"*64, "b":"b"*64}, "c"*64, [17,42],
                          ["reverse", "forward"], 256, profiles)
        self.assertEqual(len(arms), 4)
        self.assertEqual(len({j.key for j in s.jobs(plan)}), 8)
        self.assertEqual(len(plan["allowed"]), 4)
        for pattern in ("not_registered*", "signal_*,signal_plain7", "none,none"):
            with self.assertRaises(ValueError):
                s.methods(pattern)

    def test_plan_and_binary_attestation(self):
        self.args.model = ["toy="+str(self.server)]
        with self.assertRaises(ValueError):
            s.commands(self.plan, self.args)
        altered = self.folder/"changed.json"
        altered.write_bytes(self.plan_file.read_bytes())
        rewrite(altered, lambda x:x["allowed"][0].update(seed=44))
        for value in (self.plan_sha, s.file_sha(altered)):
            with self.assertRaises(ValueError):
                s.verified_plan(altered, value)

    def test_reserved_commands_require_authorization_before_path_use(self):
        argv = ["suite.py", "commands", "--model", "toy="+str(self.model), "--server", str(self.server),
                "--plan", str(self.plan_file), "--sha256", self.plan_sha, "--root", "unused", "--runs", "unused"]
        with patch.object(sys, "argv", argv), self.assertRaisesRegex(ValueError, "allow-reserved"):
            s.main()

    def test_official_optimizer_first_message_in_preflight(self):
        from langchain_openai import ChatOpenAI
        plan = s.protocol(["user_a"], self.plan["models"], self.plan["server"], [1729],
                          ["forward"], 512, [dict(model="toy", budget="cap", arms=["prompt_memory7"])])
        job, = s.jobs(plan)
        runs = self.folder/"other"
        folder = runs/job.key
        raw, probes = synthetic(None, job.actor)
        rp.write_once(folder/"config.json", dict(job.ident, **s.feature_identity(raw, probes)))
        meter = Meter()
        def exchange(req):
            body = json.loads(req.content)
            schema = body["response_format"]["json_schema"]
            if schema["name"] == "GeneralResponse":
                payload = dict(logic="stub", update_prompt=False, new_prompt=obs.BASE)
            else:
                payload = dict(domain="personal", choice="Terse")
            msg = dict(role="assistant", content=json.dumps(payload))
            return httpx.Response(200, json={"id":"stub", "object":"chat.completion", "created":1,
                 "model":"mock", "choices":[{"index":0, "message":msg, "finish_reason":"stop"}],
                 "usage":{"prompt_tokens":2,"completion_tokens":1,"total_tokens":3}})
        with httpx.Client(transport=httpx.MockTransport(exchange), trust_env=False,
                          event_hooks=dict(request=[meter.start], response=[meter.finish])) as client:
            model = ChatOpenAI(model="lab-local", api_key="mock", base_url="http://127.0.0.1:1/v1",
                               use_responses_api=False, http_client=client, max_retries=0,
                               temperature=0., seed=1729, max_tokens=512)
            chat = (model, meter, SimpleNamespace(poll=lambda: None))
            args = SimpleNamespace(out=folder, budget="cap", orders=["forward"], output=512)
            with redirect_stdout(StringIO()):
                rp.run_arm(args, chat, "prompt_memory7", raw, probes, (), [])
        result = s.preflight(plan, None, runs, s.digest(plan))
        self.assertEqual(result["physical"]["attempts"], 5)
        rewrite(folder/"prompt_memory7/edits/001.json", lambda x: x["http"][0].update(prompt_digest="0"*64))
        with self.assertRaisesRegex(ValueError, "initial LangMem"):
            s.preflight(plan, None, runs, s.digest(plan))

    def test_physical_logical_and_amortized_with_failures(self):
        with patch.object(mp, "score", side_effect=forbidden) as oracle:
            ledger = self.check()
        oracle.assert_not_called()
        self.assertEqual(ledger["physical"]["attempts"], 38)
        self.assertEqual(ledger["physical"]["unknown_usage"], 14)
        self.assertEqual(ledger["logical"]["attempts"], 92)
        self.assertNotIn("broken", json.dumps(ledger))
        for job in self.jobs:
            cost = ledger["jobs"][job.key]
            self.assertEqual(cost["slots_per_order"], 3)
            self.assertEqual(cost["physical"]["attempts"], 11 if job.ident["cap"] == "cap" else 8)
            self.assertEqual(cost["arms"]["none"]["logical"]["attempts"], 6)
            self.assertEqual(cost["arms"]["none"]["amortized"]["attempts"], 6 / len(job.arms))
            self.assertEqual(cost["arms"]["plain7"]["failed_edits"], 1)
            for arm in job.arms:
                row = cost["arms"][arm]
                self.assertEqual(row["failed_reads"], {"forward":1, "reverse":1})
                self.assertEqual(row["failed_extractions"], int(obs.needs_readings(arm)))
        with patch.object(mp, "score", side_effect=fake_score) as fake:
            s.release(self.args, self.plan)
        self.assertEqual(fake.call_count, 36)  # 12 arms x two orders and their intersection
        receipt = self.args.proof.with_name(self.args.proof_sha256 + ".released.json")
        self.assertEqual(s.read(receipt)["report_sha256"], s.file_sha(self.args.out))
        self.assertEqual(set(s.read(self.args.out)["reports"]), set(ledger["jobs"]))
        self.args.out = self.folder / "renamed-after-success.json"
        with patch.object(mp, "score", side_effect=forbidden) as fake, self.assertRaises(FileExistsError):
            s.release(self.args, self.plan)
        fake.assert_not_called()

    def test_joint_pairs_not_average_or_changed_denominator(self):
        self.assertEqual(s.audit.common_choices(["A", "B", None], ["B", "B", None]), [None, "B", None])
        with self.assertRaises(ValueError):
            s.audit.common_choices(["A"], [])
        def trial(ids):
            return dict(metrics=fake_score(None, ids, None), choices=ids)
        a, b = trial([1, 2, 0]), trial([2, 1, 0])
        row = dict(outcomes=dict(forward=a, reverse=b), both_orders=fake_score(None,[0]*3,None)["counts"])
        s.validate_joint(row)
        row["both_orders"]["psa"][0] = 1
        with self.assertRaisesRegex(ValueError, "joint"):
            s.validate_joint(row)
        for rec in (a, b):
            rec["metrics"]["counts"]["psa"][0] = 2
        row["both_orders"]["psa"][0] = 2
        with self.assertRaisesRegex(ValueError, "agreements"):
            s.validate_joint(row)


    def test_final_job_missing_or_extra_stops_all_scoring(self):
        self.check()
        path = self.last/"plain7/predictions.json"
        saved = path.read_bytes()
        path.unlink()
        self.blocked()
        path.write_bytes(saved)
        for name in ("left.pending", "left.writing", "left.interrupted", "orphan.json"):
            extra = self.last/name
            extra.write_text("{}", encoding="utf8")
            self.blocked()
            extra.unlink()

    def test_config_archive_and_order_fingerprints(self):
        self.check()
        path = self.last/"config.json"
        saved = path.read_bytes()
        for k, v in dict(archive=mp.HASHES["user_a"], seed=99, output=1024, server="0"*64,
                         model="2"*64, cap="cap", orders=["reverse", "forward"], probe_sha="f"*64,
                         visible="f"*64, code={}, langmem_sources="0"*64, packages={}).items():
            with self.subTest(key=k):
                rewrite(path, lambda x: x.update({k:v}))
                with self.assertRaisesRegex(ValueError, "configuration"):
                    s.preflight(self.plan, self.args.root, self.runs, self.plan_sha)
                path.write_bytes(saved)

    def test_missing_reordered_and_failed_reads(self):
        self.check()
        path = self.last/"none/predictions.json"
        saved = path.read_bytes()
        for change in (lambda x: x["outcomes"].pop("reverse"),
                       lambda x: x["outcomes"]["forward"]["choices"].pop(),
                       lambda x: x["outcomes"]["forward"]["choices"].reverse(),
                       lambda x: x["outcomes"]["forward"]["failures"].clear(),
                       lambda x: x["outcomes"]["forward"]["choices"][1].update(choice="Terse")):
            rewrite(path, change)
            self.blocked()
            path.write_bytes(saved)

    def test_cost_tamper_and_stale_proof(self):
        self.check()
        path = self.first/"plain7/edits/001.json"
        saved = path.read_bytes()
        for change in (lambda x: x.update(cap=None), lambda x: x["http"][0].update(output=513),
                       lambda x: x["http"][0].update(stage="read"), lambda x: x["http"][0].update(input=100),
                       lambda x: x["http"][0].update(prompt_digest="f"*64)):
            rewrite(path, change)
            with self.assertRaises(ValueError):
                s.preflight(self.plan, self.args.root, self.runs, self.plan_sha)
            path.write_bytes(saved)
        path.write_bytes(saved + b"\n")  # Semantically identical but no longer the reviewed file.
        self.blocked()
        path.write_bytes(saved)
        self.args.proof_sha256 = "0"*64
        self.blocked()

    def test_explicit_release_and_mid_score_failure(self):
        self.check()
        self.args.release = False
        self.blocked()
        self.args.release = True
        seen = []
        def fail_late(root, predictions, actor):
            if actor == "synthetic":
                raise RuntimeError("simulated scoring interruption")
            seen.append(actor)
            return fake_score(root, predictions, actor)
        with patch.object(mp, "score", side_effect=fail_late), self.assertRaises(RuntimeError):
            s.release(self.args, self.plan)
        self.assertEqual(len(seen), 18)
        self.assertFalse(self.args.out.exists())
        self.assertTrue(self.args.proof.with_name("proof.json.pending").exists())
        self.args.out = self.folder/"renamed.json"
        with patch.object(s.audit, "main", side_effect=forbidden) as api, self.assertRaises(FileExistsError):
            s.release(self.args, self.plan)
        api.assert_not_called()

    def test_corrupted_denominator_not_exported(self):
        self.check()
        def corrupt(*args, **kwargs):
            score = fake_score(*args, **kwargs)
            score["counts"]["psa"][1] -= 1
            return score
        with patch.object(mp, "score", side_effect=corrupt), self.assertRaisesRegex(ValueError, "denominator"):
            s.release(self.args, self.plan)
        self.assertFalse(self.args.out.exists())


@unittest.skipUnless(DEV, "Supply --dev-root for user_a visible features only")
class VisibleOnly(unittest.TestCase):
    def test_local_user_a_features_without_labels(self):
        with TemporaryDirectory(dir=HERE) as tmp:
            base = Path(tmp)
            server, model = fixtures(base)
            plan = s.protocol(["user_a"], {"toy":s.file_sha(model)}, s.file_sha(server), [1729],
                              list(obs.ORDERS), 512, [dict(model="toy", budget="cap", arms=["none","fewshot"])])
            j, = s.jobs(plan)
            records = mp._records
            reads = []
            def guarded(root, actor, pattern):
                self.assertEqual(actor, "user_a")
                self.assertIs(pattern, mp._FEATURES)
                reads.append(pattern)
                return records(root, actor, pattern)
            with patch.object(mp, "score", side_effect=forbidden) as labels, \
                    patch.object(mp, "_answer_index", side_effect=forbidden), \
                    patch.object(mp, "_records", guarded):
                features = s.feature_only(DEV, "user_a")
                replay(base/"runs"/j.key, j, server, model, features)
                result = s.preflight(plan, DEV, base/"runs", s.digest(plan))
            self.assertEqual(len(reads), 2)
            labels.assert_not_called()
            self.assertEqual(result["jobs"][j.key]["slots_per_order"], 33)
            self.assertEqual(result["jobs"][j.key]["sessions"], 99)


if __name__ == "__main__":
    unittest.main()
