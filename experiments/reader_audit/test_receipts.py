"""Run with python -I -B experiments/reader_audit/test_receipts.py. No sockets, GGUF or data."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from receipts import Journal, writer
import locomo_reader as reader


class Tests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        self.plan = dict(protocol="fake")
        self.tasks = [(reader.digest(p), p) for p in [f"示例 {i}" for i in range(29)]]
        model = self.path / "dummy"
        model.write_bytes(b"not a model")
        self.config = dict(self.plan, model=reader.file_sha(model), server=reader.file_sha(model),
                           batch=reader.PART, smoke=False)
        self.args = SimpleNamespace(model=model, server=model)
        self.calls = []
        self.fail_after = None
        self.output = 4
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        self.stack.enter_context(patch.object(reader, "serve", self.fake_server))
        self.stack.enter_context(patch.object(reader.RequestMeter, "client",
                                              lambda meter: self.fake_client(meter)))

    @contextlib.contextmanager
    def fake_server(self, server, model, seed):
        self.assertEqual(seed, 1729)
        yield "fake", "", SimpleNamespace(poll=lambda: None)

    @contextlib.contextmanager
    def fake_client(self, meter):
        self.meter = meter
        yield self

    def post(self, url, headers, **kw):
        body = kw["json"]
        self.assertEqual(set(body["messages"][0]), {"role", "content"})
        self.assertEqual(body["messages"][0]["role"], "user")
        self.assertEqual([body[k] for k in ("n", "temperature", "seed", "max_tokens")], [1, 0, 1729, 32])
        envelope = SimpleNamespace(url=SimpleNamespace(host="127.0.0.1"), content=json.dumps(body).encode())
        self.meter.start(envelope)
        self.calls.append(body["messages"][0]["content"])
        if len(self.calls) == self.fail_after:
            raise TimeoutError("simulated loss")
        choice = dict(message=dict(content="fake"), finish_reason="length")
        reply = dict(usage=dict(prompt_tokens=13, completion_tokens=self.output), choices=[choice])
        response = SimpleNamespace(status_code=200, json=lambda: reply, read=lambda: None)
        self.meter.finish(response)
        return response

    def load(self, **overrides):
        return Journal(reader, self.path, dict(self.config, **overrides), self.tasks)

    def test_no_duplicate_after_missing_part(self):
        save = reader.save

        def crash(path, data):
            if path.name == "part-00025.json":
                path.with_suffix(".writing").write_bytes(b"[")
                raise OSError("simulated crash")
            save(path, data)

        with patch.object(reader, "save", crash), self.assertRaises(OSError):
            self.load().run(self.plan, self.args)
        before = self.load().status()
        self.assertEqual([before["sealed_parts"], before["valid"]], [1, 29])
        self.assertFalse(before["complete"])
        self.load().run(self.plan, self.args)
        self.assertTrue(self.load().status()["complete"])
        with patch.object(reader, "serve", side_effect=AssertionError("must not start")):
            self.load().run(self.plan, self.args)
        self.assertEqual(self.calls, [p for _, p in self.tasks])

    def test_explicit_retry_records_uncertainty(self):
        self.fail_after = 4
        with self.assertRaises(TimeoutError):
            self.load().run(self.plan, self.args)
        digest = self.tasks[3][0]
        self.assertEqual(self.load().status()["uncertain"], digest)
        for key in [None, self.tasks[0][0]]:
            with self.assertRaisesRegex(ValueError, "Uncertain"):
                self.load().run(self.plan, self.args, key)
        self.assertEqual(len(self.calls), 4)
        self.load().run(self.plan, self.args, digest)
        state = self.load().status()
        self.assertEqual((len(self.calls), state["earlier_unresolved"], state["valid"],
                          state["request_ceiling_if_finished"]), (30, 1, 29, 30))
        self.assertEqual(self.calls[:4] + self.calls[5:], [p for _, p in self.tasks])

    def test_drift_in_plan_or_part(self):
        self.load().run(self.plan, self.args)
        with self.assertRaisesRegex(ValueError, "mismatch"):
            self.load(model="other")
        path = self.load().source / "part-00000.json"
        path.write_bytes(path.read_bytes().replace(b"fake", b"edit", 1))
        with self.assertRaisesRegex(ValueError, "disagree"):
            self.load().status()

    def test_journal_corruption(self):
        self.load().run(self.plan, self.args)
        file = self.load().file
        original = file.read_bytes()
        for data in (original[:-2], original.replace(b"fake", b"edit", 1)):
            file.write_bytes(data)
            with self.assertRaises(ValueError):
                self.load()

    def test_invalid_usage_stops(self):
        self.output = True
        with self.assertRaisesRegex(ValueError, "integer usage"):
            self.load().run(self.plan, self.args)
        self.assertEqual(self.load().status()["valid"], 0)
        self.assertEqual(self.load().status()["uncertain"], self.tasks[0][0])

    def test_exclusive_lock(self):
        with writer(self.path):
            with self.assertRaises(OSError), writer(self.path):
                self.fail("Concurrent writers")
        with writer(self.path):
            pass


if __name__ == "__main__":
    unittest.main()
