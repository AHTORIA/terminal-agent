"""Synthetic, offline whole-matrix checks. No held-out artifact or server access."""
from __future__ import annotations

import ast
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from contextlib import redirect_stdout
from io import StringIO


sys.path.insert(0, str(Path(__file__).resolve().parent))
import rebuild as r


def fixtures():
    """Exercise the original matrix generator with synthetic binaries and paths."""
    root = r.REPO / "experiments/procedure_suite"
    plan = r.read(root / "registered.json", r.PLAN)
    path = root / "suite.py"
    text = path.read_text(encoding="utf8")
    r.require(sha256(text.encode()).hexdigest() == plan["controls"]["procedure_suite/suite.py"],
              "Unexpected command source")
    functions = {"distinct", "jobs", "powershell", "commands"}
    selected = [n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name in functions]
    rp = SimpleNamespace(__file__=str(root.parent / "procedure_replay/replay.py"))
    env = dict(sys=sys, Path=Path, SimpleNamespace=SimpleNamespace, require=r.require, rp=rp,
               binaries=lambda pairs, server: (dict(q4="fake-big", smp="fake-small"),
                                               plan["models"], plan["server"]))
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), env)
    return plan, SimpleNamespace(commands=env["commands"], rp=rp), list(env["jobs"](plan))


def blocked(event, args):
    if event in ("subprocess.Popen", "socket.connect", "socket.getaddrinfo", "socket.bind"):
        raise AssertionError("Forbidden during tests " + event)


def make_job(folder, job, incomplete=False, value=b"synthetic"):
    folder.mkdir()
    (folder / "config.json").write_bytes(value)
    (folder / "empty").mkdir()
    for name in job.arms[:31] if incomplete else job.arms:
        (folder / name).mkdir()
        (folder / name / "predictions.json").write_bytes(value)
    if incomplete:
        marker = folder / r.PENDING
        marker.parent.mkdir(parents=True)
        (marker.parent / "035.json").write_bytes(b"lost attempt")
        marker.write_bytes(b"f" * 64)


class Reconstruction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan, cls.suite, cls.jobs = fixtures()

    def setUp(self):
        self.enterContext(redirect_stdout(StringIO()))
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        here = Path(tmp.name).resolve()
        old, new = here / "study 'before'", here / "fresh run"
        old.mkdir()
        self.logs = old / "logs"
        self.logs.mkdir()
        (old / "data").mkdir()
        (old / "runs").mkdir()
        self.old, self.new = old, new
        self.args = a = SimpleNamespace(
            plan=r.REPO / "experiments/procedure_suite/registered.json",
            suite=r.REPO / "experiments/procedure_suite/suite.py", server=here / "no-model",
            commands=here / "commands.txt", study=old, new_study=new,
            model=["q4=fake-big", "smp=fake-small"], source_sha256=None, proof=None,
            manifest_sha256=None, finish_sha256=None, proof_sha256=None)
        spec = SimpleNamespace(plan=a.plan, root=old / "data", runs=old / "runs", server=a.server,
                               model=a.model, jobs=None, select=None, resume=False)
        original = self.suite.commands(self.plan, spec)
        a.commands.write_bytes(("\ufeff" + original.replace("\n", "\r\n") + "\r\n").encode())
        r.path_checks(a)
        self.pair = r.command_pair(self.suite, a, self.plan, self.jobs)
        self.assertEqual(self.pair.original_sha, sha256(original.encode()).hexdigest())
        clock = lambda i: f"2026-01-01T00:00:{i:02d}+00:00"
        (self.logs / "matrix.started").write_bytes(r.encode(dict(
            start=clock(0), launcher=r.LAUNCHER, plan=r.PLAN, jobs=[j.key for j in self.jobs],
            commands=self.pair.original_sha)))
        for i, job in enumerate(self.jobs[:11]):
            key = job.key
            make_job(old / "runs" / key, job, incomplete=i == 10)
            (self.logs / (key + ".started")).write_bytes(r.encode(dict(plan=r.PLAN, start=clock(1 + 2*i))))
            log = self.logs / (key + ".log")
            log.write_bytes(b"\xff\xfeopaque log")
            if i < 10:
                (self.logs / (key + ".exit")).write_bytes(r.encode(dict(
                    code=0, log=r.fingerprint(log), end=clock(2 + 2*i))))
        self.marker = old / "runs" / self.jobs[10].key / r.PENDING
        self.called = []

    def make_context(self):
        return r.context(self.args, self.jobs, self.pair)

    def prepare(self):
        ctx = self.make_context()
        self.args.source_sha256 = ctx.manifest["source_sha256"]
        self.args.manifest_sha256 = r.prepare(ctx)
        return self.make_context()

    def synthetic(self, cmd, log):
        folder = Path(cmd[cmd.index("--out")+1])
        j = self.jobs[10+len(self.called)]
        self.assertEqual(folder, self.new / "runs" / j.key)
        self.assertFalse(folder.exists())
        self.assertEqual(cmd[cmd.index("--root")+1], str(self.old / "data"))
        self.assertEqual(cmd[cmd.index("--arms")+1:-1], j.arms)
        self.assertNotIn("--resume", cmd)
        make_job(folder, j, value=b"new run")
        log.write(b"fresh synthetic")
        self.called.append(j.key)
        return 0

    def test_success_copy_two_fresh_jobs_then_bind_proof(self):
        ctx = self.prepare()
        self.assertFalse((self.new / "data").exists())
        self.assertFalse((self.new / "runs" / self.jobs[10].key).exists())
        self.assertIsNone(ctx.manifest["source"]["unresolved"]["http_attempts"])
        self.assertIsNone(ctx.manifest["source"]["timeline"][-1]["exit"])
        self.args.finish_sha256 = r.execute(ctx, self.synthetic)
        result = r.verify(self.make_context())
        self.assertEqual(self.called, [j.key for j in self.jobs[10:]])
        self.assertFalse(result["original_complete"])
        self.assertEqual(len(result["runs"]), 12)
        self.assertEqual(self.marker.read_bytes(), b"f" * 64)
        self.assertFalse((self.new / "logs/matrix.finished").exists())
        self.assertEqual((self.new / "runs" / self.jobs[10].key / "none/predictions.json").read_bytes(),
                         b"new run")
        records = {k: dict(files_sha256=v["files_sha256"]) for k, v in result["runs"].items()}
        self.args.proof = self.new / "check.json"
        self.args.proof_sha256 = r.note(self.args.proof, plan_sha256=r.PLAN, jobs=records)
        self.assertEqual(r.verify(self.make_context()), result)
        records[self.jobs[10].key]["files_sha256"] = "0"*64
        self.args.proof = self.new / "wrong.json"
        self.args.proof_sha256 = r.note(self.args.proof, plan_sha256=r.PLAN, jobs=records)
        with self.assertRaisesRegex(ValueError, "Proof does not bind"):
            r.verify(ctx)
        with self.assertRaisesRegex(ValueError, "already started"):
            r.execute(ctx, self.fail)

    def test_changed_log_or_exit_rejected(self):
        key = self.jobs[4].key
        path = self.logs / (key + ".exit")
        old = path.read_bytes()
        path.write_bytes(r.encode(dict(r.read(path), code=9)))
        with self.assertRaisesRegex(ValueError, "Source exit"):
            self.make_context()
        path.write_bytes(old)
        (self.logs / (key + ".log")).write_bytes(b"new bytes")
        with self.assertRaisesRegex(ValueError, "Source exit"):
            self.make_context()

    def test_existing_job12_or_marker_mismatch(self):
        key = self.jobs[11].key
        log = self.logs / (key + ".started")
        log.write_bytes(b"unplanned")
        with self.assertRaisesRegex(ValueError, "job 12"):
            self.make_context()
        log.unlink()
        self.marker.write_bytes(b"0" * 63)
        with self.assertRaisesRegex(ValueError, "Wrong interruption"):
            self.make_context()
        self.marker.write_bytes(b"a" * 64)
        self.marker.with_suffix(".json").write_bytes(b"not expected")
        with self.assertRaisesRegex(ValueError, "Unreported gradient"):
            self.make_context()

    def test_preserve_real_nonzero_exit_for_interrupted_job(self):
        key = self.jobs[10].key
        data = dict(code=-7, end="2026-01-01T00:00:24+00:00",
                    log=r.fingerprint(self.logs / (key + ".log")))
        path = self.logs / (key + ".exit")
        path.write_bytes(r.encode(data))
        ctx = self.make_context()
        self.assertEqual(ctx.manifest["source"]["timeline"][-1]["exit"], data)
        path.write_bytes(r.encode(dict(data, code=0)))
        with self.assertRaisesRegex(ValueError, "Source exit"):
            self.make_context()

    def test_source_drift_and_reused_destination_fail(self):
        ctx = self.prepare()
        with self.assertRaises(FileExistsError):
            r.prepare(ctx)
        self.marker.write_bytes(b"1" * 64)
        with self.assertRaisesRegex(ValueError, "snapshot changed"):
            self.make_context()

    def test_copy_tamper_and_added_old_cache_fail(self):
        ctx = self.prepare()
        path = self.new / "runs" / self.jobs[2].key / "config.json"
        old = path.read_bytes()
        path.write_bytes(b"tamper")
        with self.assertRaisesRegex(ValueError, "Copied job changed"):
            r.execute(ctx, self.fail)
        path.write_bytes(old)
        (self.new / "runs" / self.jobs[10].key / "reads").mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, "Unexpected run set"):
            r.execute(ctx, self.fail)

    def test_unexpected_parameter_changes_rejected(self):
        def modified(plan, params):
            output = self.suite.commands(plan, params)
            return output.replace("'1729'", "'1730'") if params.jobs else output
        malicious = SimpleNamespace(commands=modified, rp=self.suite.rp)
        with self.assertRaisesRegex(ValueError, "beyond --out"):
            r.command_pair(malicious, self.args, self.plan, self.jobs)
        self.args.commands.write_bytes(b"altered")
        with self.assertRaisesRegex(ValueError, "command archive changed"):
            r.command_pair(self.suite, self.args, self.plan, self.jobs)

    def test_failure_preserved_and_no_next_job_or_retry(self):
        ctx = self.prepare()
        with self.assertRaisesRegex(ValueError, "Replay failed"):
            r.execute(ctx, lambda command, log: 3)
        self.assertEqual(r.read(ctx.logs / (self.jobs[10].key + ".exit"))["code"], 3)
        self.assertFalse((ctx.logs / (self.jobs[11].key + ".started")).exists())
        self.assertFalse((ctx.dst / r.FINISH).exists())
        with self.assertRaisesRegex(ValueError, "already started"):
            r.execute(ctx, self.fail)

    def test_manifest_pin_and_nested_destination(self):
        ctx = self.prepare()
        self.args.manifest_sha256 = "f"*64
        with self.assertRaisesRegex(ValueError, "Receipt hash mismatch"):
            r.execute(ctx, self.fail)
        self.args.new_study = self.old / "child"
        with self.assertRaisesRegex(ValueError, "independent external"):
            r.path_checks(self.args)

    def test_fresh_log_and_checkpoint_tamper_after_finish(self):
        ctx = self.prepare()
        self.args.finish_sha256 = r.execute(ctx, self.synthetic)
        path = ctx.logs / (self.jobs[11].key + ".log")
        old = path.read_bytes()
        path.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "timeline"):
            r.verify(ctx)
        path.write_bytes(old)
        (ctx.dst / "runs" / self.jobs[10].key / "config.json").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Completion receipt mismatch"):
            r.verify(ctx)


if __name__ == "__main__":
    sys.addaudithook(blocked)
    unittest.main()
