"""Offline R1 transport and evidence tests. No server, model or formal inputs."""
from __future__ import annotations

from argparse import Namespace
from contextlib import contextmanager, redirect_stdout
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import study_r1 as r1
from study_r1 import api, base, q, transport


URL = "http://127.0.0.1:8793/v1"


@contextmanager
def sockets(*outcomes):
    """Use real HTTPConnection.request and HTTPResponse with memory-only streams."""
    sent = []

    class Socket:
        def __init__(self, conn):
            self.conn = conn
            self.data = bytearray()

        def sendall(self, raw):
            self.data.extend(raw)

        def makefile(self, mode):
            header, body = bytes(self.data).split(b"\r\n\r\n", 1)
            index = len(sent)
            sent.append((self.conn.host, self.conn.port, self.conn.timeout, header, body))
            action = outcomes[index % len(outcomes)]
            status = action if type(action) is int else 200
            fields = json.loads(body)["response_format"]["json_schema"]["schema"]["required"]
            proposed = dict.fromkeys(fields, [])
            proposed["need"] = [1]
            content = "{" if action == "invalid" else json.dumps(proposed)
            finish = "length" if action == "truncated" else "stop"
            tokens = 193 if action == "over" else 7
            choice = dict(finish_reason=finish, message=dict(content=content))
            reply = api.encode(dict(choices=[choice], usage=dict(prompt_tokens=71, completion_tokens=tokens)))
            if status != 200:
                reply = b'{"error":"busy"}'
            if action == "malformed":
                reply = b"("
            head = f"HTTP/1.1 {status} Test\r\nContent-Length: {len(reply)}\r\n\r\n".encode()
            return BytesIO(head+reply)

        def close(self):
            pass

    def connect(conn):
        conn.sock = Socket(conn)

    with patch.object(q.http.client.HTTPConnection, "connect", connect):
        yield sent


def row(obs, panel):
    outputs, trace = panel(obs)
    n = len(obs["history"])
    return dict(obs=obs, trace=trace, n=n, predictions=base.wrap_predictions(outputs, n, q.ARMS))


class TransportTests(unittest.TestCase):
    def setUp(self):
        self.obs = api.dev()[0]["obs"]
        self.reader = transport.Panel(URL, "fake")

    def test_frozen_delta_and_budgets(self):
        transport.check_repair()
        self.assertEqual(r1.registration(), base.read(r1.LOCK))
        lock = base.read(base.LOCK)
        self.assertEqual(base.registration(), lock)
        self.assertEqual(api.digest(lock), r1.ORIGINAL["pin"])
        for name in ("compare.py", "proposals.py", "selection.py", "study.py", "rankings.py"):
            source = base.HERE/name
            actual = sha256(source.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            self.assertEqual(actual, lock["code"][source.relative_to(base.ROOT).as_posix()])
        self.assertEqual((q.CONTEXT, q.LIMIT, q.TIMEOUT, q.SEED), (12288, 192, 240, 1729))
        self.assertEqual(q.NAMES, ("single", "direct", "temporal", "challenge"))

    def test_original_fails_before_socket(self):
        with patch.object(q.http.client.HTTPConnection, "request") as request:
            with self.assertRaises(UnboundLocalError):
                q.Panel(URL, "fake")(self.obs)
            request.assert_not_called()

    def test_real_http_framing_and_non_200(self):
        with sockets(200, 200, 503, 200) as sent:
            record = row(self.obs, self.reader)
        self.assertEqual(len(sent), 4)
        for k, (host, port, timeout, header, body) in enumerate(sent):
            self.assertEqual((host, port, timeout), ("127.0.0.1", 8793, 240))
            self.assertTrue(header.startswith(b"POST /v1/chat/completions HTTP/1.1\r\n"))
            self.assertIn(b"Content-Type: application/json", header)
            self.assertEqual(body, q.wire(q.request_body(self.obs, k)))
        calls = record["trace"]["calls"]
        self.assertEqual(calls[2]["reply_sha256"], sha256(b'{"error":"busy"}').hexdigest())
        self.assertEqual(calls[2]["reason"], "http")
        self.assertTrue(calls[2]["failed"])
        self.assertTrue(record["predictions"]["temporal"]["failed"])
        self.assertTrue(record["predictions"]["robust"]["failed"])
        self.assertEqual(record["predictions"]["direct"]["indices"], [1])
        usage = transport.audit([record])
        self.assertEqual(usage["status"], {"200":3, "503":1})
        self.assertEqual(usage["http_errors"], 1)
        self.assertEqual(usage["metered"], 3)

    def test_failed_calls_stay_in_the_denominator(self):
        with sockets("invalid", "malformed", "over", "truncated"):
            record = row(self.obs, self.reader)
        usage = transport.audit([record])
        self.assertEqual(usage["invalid_proposals"], 1)
        self.assertEqual(usage["response_failures"], 3)
        self.assertEqual(usage["valid_proposals"], 0)
        self.assertTrue(all(value["failed"] for value in record["predictions"].values()))
        with patch.object(q.http.client.HTTPConnection, "connect", side_effect=TimeoutError) as attempt:
            record = row(self.obs, self.reader)
        self.assertEqual(attempt.call_count, 4)
        usage = transport.audit([record])
        self.assertEqual((usage["no_response"], usage["metered"], usage["responses"]), (4, 0, 0))

    def test_missing_records_are_not_inference(self):
        with sockets(200):
            record = row(self.obs, self.reader)
        self.assertEqual(record["predictions"]["robust"]["indices"], [1])
        self.assertEqual(transport.audit([record])["valid_proposals"], 4)
        for key, value in (("request_sha256", "0"*64), ("status", None), ("reply_sha256", "z"*64),
                           ("usage", {"prompt_tokens":1, "completion_tokens":193})):
            with self.subTest(key=key), patch.dict(record["trace"]["calls"][0], {key:value}):
                with self.assertRaises(ValueError):
                    transport.audit([record])
        record["trace"]["calls"].pop()
        with self.assertRaises(ValueError):
            transport.audit([record])
        record["trace"] = {"error":"UnboundLocalError"}
        with self.assertRaises(ValueError):
            transport.audit([record])


def cpu_fixture(obs, saved=None):
    # Only check ledger reuse here. No encoder, ranking model or actual saved features.
    n = len(obs["history"])
    trace = dict(cross=[0]*n, sparse=[0]*n, cosine=[0]*n, filtered_cross=[],
                 filtered_cosine=[], allowed=[])
    return {name:[] for name in base.PANEL["cpu"]}, dict(trace=trace)


def legacy_dev(folder):
    for name, panel in (("cpu", cpu_fixture), ("q4", q.Panel(URL, "fake"))):
        path = folder/name
        path.mkdir(parents=True)
        base.capture_panel(path, "dev", name, panel, plan="development-only", receipt="dev")
    predictions, proof = base.merged(folder, "dev", "development-only")
    base.write_new(folder/"predictions.json", predictions)
    base.write_new(folder/"proof.json", proof)
    return proof


@contextmanager
def local_stub(server, model, **kwargs):
    if kwargs != dict(seed=1729, ctx=12288, threads=6):
        raise ValueError("Changed launch budget")
    yield URL, "fake", None


def hashes(folder):
    return {p.relative_to(folder):base.file_sha(p) for p in folder.rglob("*") if p.is_file()}


class ReceiptTests(unittest.TestCase):
    def test_two_source_roots(self):
        self.assertNotEqual(r1.FROZEN, r1.ROOT)
        self.assertEqual(base.ROOT, r1.FROZEN)
        self.assertEqual(r1.original_tree(str(base.ROOT)), base.ROOT)
        self.assertEqual(Path(r1.compare.__file__).resolve(), base.HERE/"compare.py")
        self.assertEqual(Path(transport.__file__).resolve(), r1.HERE/"transport.py")
        self.assertEqual(Path(base.rank.book.__file__).resolve(), base.CORE/"core/episode_book.py")
        for wrong in (None, "", str(r1.ROOT)):
            with self.assertRaises(ValueError):
                r1.original_tree(wrong)
        with patch.object(base, "ROOT", r1.ROOT), self.assertRaises(ValueError):
            r1.check_origins()
        with patch.object(r1.compare, "__file__", str(r1.HERE/"compare.py")), self.assertRaises(ValueError):
            r1.check_origins()

    def test_dirty_or_wrong_tree_fails_before_capture(self):
        for path in (r1.FROZEN, r1.ROOT):
            for head, status in (("b"*40, ""), ("a"*40, " M modified")):
                with patch.object(r1, "git", side_effect=[str(path), head, status]) as git:
                    with self.assertRaises(ValueError):
                        r1.clean_tree(path, "a"*40)
                    self.assertTrue(all(c.args[0] == path for c in git.call_args_list))
        with patch.object(r1, "clean_tree", side_effect=ValueError("dirty")) as clean, \
             patch.object(base, "serve") as serve, self.assertRaisesRegex(ValueError, "dirty"):
            r1.main(["capture", "--split", "dev", "--receipt", "a"*40])
        clean.assert_called_once_with(r1.ROOT, "a"*40)
        serve.assert_not_called()

    def test_formal_authorization_precedes_use(self):
        args = Namespace(split="test", pin=api.digest(r1.registration()), receipt="a"*40,
                         preregistered=True, command="preflight")
        with patch.object(base, "registration", return_value=base.read(base.LOCK)), \
             patch.object(base, "clean_tree") as old, patch.object(r1, "clean_tree") as clean:
            self.assertEqual(r1.authorize(args), args.pin)
            old.assert_called_once_with(r1.ORIGINAL["head"])
            clean.assert_called_once_with(r1.ROOT, args.receipt)
            for key, value in (("pin", "b"*64), ("receipt", r1.ORIGINAL["head"]), ("preregistered", False)):
                with patch.object(args, key, value), self.assertRaises(ValueError):
                    r1.authorize(args)
            clean.side_effect = ValueError("Dirty tree")
            with self.assertRaises(ValueError):
                r1.authorize(args)
            clean.side_effect = None
            old.side_effect = ValueError("Dirty original tree")
            with self.assertRaises(ValueError):
                r1.authorize(args)
            old.side_effect = None
            with patch.object(base, "registration", return_value={}), self.assertRaises(ValueError):
                r1.authorize(args)

    def test_full_dev_journals_one_opening_and_checked_replay(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()), \
             patch.object(base.rank, "replay", side_effect=cpu_fixture), \
             patch.object(r1, "clean_tree") as new_tree, \
             patch.object(base, "serve", local_stub), patch.object(base, "check_assets") as assets, \
             patch.object(base, "registration", return_value=base.read(base.LOCK)), \
             patch.object(api, "grade", wraps=api.grade) as grade, sockets(200) as sent:
            old, fresh = Path(tmp)/"v1", Path(tmp)/"R1"
            first = legacy_dev(old)
            self.assertFalse(sent)
            before = hashes(old)
            with patch.object(base, "merged", side_effect=AssertionError) as replay:
                with self.assertRaisesRegex(ValueError, "Wrong original proof"):
                    r1.original(old, "test")
                replay.assert_not_called()
            common = ["--original", str(old), "--root", str(fresh), "--receipt", "b"*40]
            bins = ["--server", "mock", "--q4", "mock"]
            r1.main(["preflight", *common, *bins])
            r1.main(["capture", *common, *bins])
            self.assertEqual(len(sent), 60)
            self.assertEqual([c.args[1] for c in assets.call_args_list], ["q4", "q4"])
            for i, item in enumerate(api.dev()):
                for k in range(4):
                    self.assertEqual(sent[4*i+k][-1], q.wire(q.request_body(item["obs"], k)))
            with self.assertRaises(ValueError):
                r1.main(["capture", *common, *bins])
            r1.main(["verify", *common])
            proof = base.read(fresh/"proof.json")
            self.assertEqual(proof["q4"]["head"], "b"*40)
            new_tree.assert_called_with(r1.ROOT, "b"*40)
            self.assertEqual(proof["cpu"], first["cpu"])
            self.assertEqual(proof["original"]["q4"], first["q4"])
            self.assertEqual(proof["original"]["proof"], api.digest(first))
            self.assertEqual(proof["original"]["requests"], 0)
            self.assertEqual(proof["transport"]["records"], 60)
            self.assertEqual(proof["transport"]["prompt_tokens"], 60*71)
            self.assertEqual(proof["transport"]["completion_tokens"], 60*7)
            self.assertEqual(len(proof["verification"]["failures"]), 35)
            self.assertEqual(hashes(old), before)
            with self.assertRaises(ValueError):
                r1.main(["release", *common, "--proof", api.digest(first)])
            self.assertFalse((fresh/"opened.json").exists())
            cmd = [*common, "--proof", api.digest(proof)]
            sealed = hashes(fresh)
            r1.main(["attest", *cmd])
            self.assertEqual(hashes(fresh), sealed)
            grade.assert_not_called()
            with (fresh/"predictions.json").open("ab") as changed:
                changed.write(b" ")
            with self.assertRaises(ValueError):
                r1.main(["release", *cmd])
            path = fresh/"predictions.json"
            path.write_bytes(path.read_bytes()[:-1])
            grade.assert_not_called()
            r1.main(["release", *cmd])
            self.assertEqual(grade.call_count, 1)
            self.assertEqual(len(base.read(fresh/"contrasts.json")["contrasts"]), 30)
            with self.assertRaises(ValueError):
                r1.main(["attest", *cmd])
            with self.assertRaises(ValueError):
                r1.main(["release", *cmd])
            self.assertEqual(grade.call_count, 1)
            opened = hashes(fresh)
            r1.main(["check", *cmd])
            self.assertEqual(grade.call_count, 2)
            self.assertEqual(hashes(fresh), opened)
            self.assertEqual(hashes(old), before)
            self.assertEqual(len(sent), 60)
            base.write_new(old/"opened.json", {})
            with self.assertRaises(ValueError):
                r1.main(["check", *cmd])
            self.assertEqual(grade.call_count, 2)

    def test_panel_wide_error_cannot_pass_the_new_gate(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()), sockets(200) as sent:
            root = Path(tmp)
            (root/"q4").mkdir()
            base.capture_panel(root/"q4", "dev", "q4", q.Panel(URL, "fake"), plan="x", receipt="dev")
            base.validate_panel(root/"q4", "dev", "q4", "x")
            with self.assertRaises(ValueError):
                r1.q4(root, "dev", "x", "dev")
            self.assertFalse(sent)


if __name__ == "__main__":
    unittest.main()
