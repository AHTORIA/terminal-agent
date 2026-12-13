"""No network or inference. Optional --dev-root reads only SHA256SUMS and user_a."""
from __future__ import annotations

from contextlib import ExitStack, redirect_stderr
from copy import deepcopy
from dataclasses import asdict
import gzip
from hashlib import sha256
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import sys
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.request import Request

HERE = Path(__file__).resolve().parent
DEV = None

if __name__ == "__main__":
    def offline(event, args):
        if event in {"socket.connect", "socket.getaddrinfo", "socket.bind", "subprocess.Popen"}:
            raise RuntimeError("Offline tests only")

    sys.addaudithook(offline)
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    if "--dev-root" in sys.argv:
        i = sys.argv.index("--dev-root")
        DEV = Path(sys.argv[i + 1])
        del sys.argv[i:i + 2]

sys.path.insert(0, str(HERE.parent))
from procedure_release import approved, cache, fetch, guard
from procedure_release.guard import suite

mp = suite.mp
transport = cache.download
SECRET = "hidden-sentinel-never-input"


def digest(data):
    return sha256(data).hexdigest()


def packed(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def plan(actors, limit=6144):
    # No binaries are loaded. This plan must not be used for actual replay.
    return suite.protocol(actors, {"toy": "1" * 64}, "2" * 64, [1729], ["forward", "reverse"],
                          512, [dict(model="toy", budget="cap", arms=["none", "facts"])],
                          observer="anchored", reader="menu", guide_limit=limit)


def options(folder, root, registration, offline=False):
    path = folder / "plan.json"
    raw = packed(registration) + b"\n"
    path.write_bytes(raw)
    args = ["--plan", str(path), "--sha256", digest(raw), "--release", "--root", str(root)]
    return fetch.parse(args + (["--offline"] if offline else []))


def fixture(actor):
    prefix = actor + "/" + guard.CONDITION + "/"
    rows, files = ["steps:"], []

    def step(uid, kind, payload, test=False):
        rows.extend(["- step_id: " + uid, "  kind: " + kind, "  placeholder: false",
                     "  stage_policy: " + ("discard" if test else "commit")])
        name = ("round_1" if test else "session") + "/steps/" + uid + "/transcript.jsonl"
        files.append((prefix + name, b"\n".join(map(packed, payload)), tarfile.REGTYPE))

    future = [dict(kind="beat_enter", active_ix_tools=["IX_verbosity"], private=SECRET),
              dict(kind="simulator_turn", message="request", hidden=SECRET),
              dict(kind="pa_turn", outbound=SECRET)]
    for i in range(1, 95):
        step(f"acc_{i:03d}", "accumulation", [
            dict(kind="simulator_turn", message="visible", hidden=SECRET),
            dict(kind="pa_turn", outbound="ok", rationale=SECRET)])
        if i % 16 == 0:
            step(f"pre_{i//16:02d}", "pre_event_probe", future, True)
            step(f"evolv_{i//16:02d}", "forced_event", [
                dict(kind="message", source="user", visibility="internal", content=SECRET),
                dict(kind="message", source="user", visibility="both", content="changed")])
    for uid in mp.FINAL:
        step(uid, "final_probe", future, True)
    # Non-UTF8 scoring files make any unintended text decoding fail.
    files.append((prefix + "round_1/judge_input/pre_01/ground_truth.json", b"\xff", tarfile.REGTYPE))
    files.append((prefix + "round_2/steps/fin_06/transcript.jsonl", b"\xff", tarfile.REGTYPE))
    files.append((prefix + approved.SCHEDULE, "\n".join(rows).encode(), tarfile.REGTYPE))
    return files


def archive(files):
    buf = BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for name, data, kind in files:
            info = tarfile.TarInfo(name)
            info.type = kind
            if kind in (tarfile.LNKTYPE, tarfile.SYMTYPE):
                info.linkname = files[0][0]
            info.size = len(data)
            tar.addfile(info, BytesIO(data))
    return gzip.compress(buf.getvalue(), mtime=0)


class Synthetic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.people = ["fixture_1", "fixture_2", "not_planned"]
        cls.files = fixture(cls.people[0])
        cls.blobs = {a: archive(fixture(a)) for a in cls.people}

    def setUp(self):
        ctx = ExitStack()
        self.addCleanup(ctx.close)
        self.home = Path(ctx.enter_context(TemporaryDirectory(dir=HERE)))
        self.root = self.home / "cache"
        self.hashes = {a: digest(blob) for a, blob in self.blobs.items()}
        ctx.enter_context(patch.object(mp, "HASHES", self.hashes))
        ctx.enter_context(patch.object(guard, "REGISTRY", digest(packed(self.hashes))))
        self.names = [guard.archive_name(a) for a in self.people]
        self.sums = "".join(h + "  " + guard.archive_name(a) + "\n"
                            for a, h in self.hashes.items()).encode()
        ctx.enter_context(patch.object(guard, "MANIFEST", digest(self.sums)))
        # Explicit synthetic exception only inside this test's private temporary folder.
        ctx.enter_context(patch.object(cache, "PROJECT", self.home / "project"))
        self.data = {fetch.SUMS: self.sums} | {guard.archive_name(a): b for a, b in self.blobs.items()}
        self.remote = ctx.enter_context(patch.object(cache, "download",
                                        side_effect=lambda name, *_: self.data[name]))
        self.registration = plan(self.people[:2])
        self.opts = options(self.home, self.root, self.registration)
        self.sums_path = self.root / fetch.SUMS
        self.first = self.root / (self.people[0] + ".tar.gz")
        self.second = self.root / (self.people[1] + ".tar.gz")

    def test_explicit_flags(self):
        args = ["--plan=plan.json", "--sha256=" + "0" * 64, "--release", "--root=cache"]
        for i in range(len(args)):
            with self.subTest(i=i), self.assertRaises(SystemExit), redirect_stderr(StringIO()):
                fetch.parse(args[:i] + args[i + 1:])
        for bad in [args + ["--release"], args + ["--actor", "any"], args + ["--plan=other"],
                    args + ["--offline", "--sums-from=SHA256SUMS"],
                    [x if x != "--release" else "--rel" for x in args]]:
            with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
                fetch.parse(bad)
        self.opts.release = False
        with self.assertRaises(fetch.Rejected):
            fetch.release(self.opts)
        self.remote.assert_not_called()

    def test_bad_plan_or_registration_cannot_reach_cache(self):
        mutations = [
            lambda p: p["actors"].append("unregistered"),
            lambda p: p["actors"].append(p["actors"][0]),
            lambda p: p["archives"].update(not_planned="0" * 64),
            lambda p: p["archives"].pop(p["actors"][0]),
            lambda p: p.update(format="R14P-2"),
            lambda p: p.update(guide_limit=8192),
            lambda p: p["profiles"][0]["arms"].append("not_registered"),
            lambda p: p["controls"].clear(),
            lambda p: p["allowed"][0].update(guide_limit=2400),
            lambda p: p.update(extra_key=True),
        ]
        with patch.object(cache, "external") as access:
            for mutate in mutations:
                data = deepcopy(self.registration)
                mutate(data)
                opts = options(self.home, self.root, data)
                with self.assertRaises(fetch.Rejected):
                    fetch.release(opts)
            opts = options(self.home, self.root, self.registration)
            opts.sha256 = "0" * 64
            with self.assertRaises(fetch.Rejected):
                fetch.release(opts)
            duplicate = b'{"actors": [],' + packed(self.registration)[1:]
            opts.plan.write_bytes(duplicate)
            opts.sha256 = digest(duplicate)
            with self.assertRaises(fetch.Rejected):
                fetch.release(opts)
            access.assert_not_called()
        self.remote.assert_not_called()

    def test_old_capacity_and_single_actor(self):
        opts = options(self.home, self.root, plan(self.people[:1], limit=2400))
        result = fetch.release(opts)
        self.assertEqual([r["actor"] for r in result["archives"]], self.people[:1])
        self.assertEqual([c.args[0] for c in self.remote.call_args_list], [fetch.SUMS, self.names[0]])
        self.assertFalse(self.second.exists())

    def test_pins(self):
        with patch.object(guard, "REGISTRY", "0" * 64), self.assertRaises(fetch.Rejected):
            fetch.release(self.opts)
        with patch.object(mp, "REVISION", "0" * 40), self.assertRaises(fetch.Rejected):
            fetch.release(self.opts)
        with patch.dict(guard.PINS, {"selection.json": "1" * 64}), self.assertRaises(fetch.Rejected):
            fetch.release(self.opts)
        self.remote.assert_not_called()

    def test_registry_requires_unrequested_pins_too(self):
        rows = self.sums.splitlines(keepends=True)
        for raw in [b"".join(rows[:-1]), self.sums + rows[-1], self.sums.replace(
                self.hashes[self.people[-1]].encode(), b"0" * 64), self.sums + b"malformed\n"]:
            with patch.object(guard, "MANIFEST", digest(raw)), self.assertRaises(ValueError):
                guard.check_sums(raw)
        self.data[fetch.SUMS] += b" "
        with self.assertRaises(fetch.Rejected):
            fetch.release(self.opts)
        self.assertEqual(self.remote.call_count, 1)
        self.assertFalse(self.sums_path.exists())

    def test_only_registered_reads_no_labels_no_private_fields(self):
        calls = []
        original = tarfile.TarFile.extractfile
        identity = suite.feature_identity

        def track(tar, item):
            calls.append(item.name)
            return original(tar, item)

        def checked(sessions, probes):
            self.assertNotIn(SECRET, str([asdict(x) for x in sessions + probes]))
            return identity(sessions, probes)

        with patch.object(tarfile.TarFile, "extractfile", track), \
                patch.object(suite, "feature_identity", checked), \
                patch.object(mp, "_answer_index", side_effect=AssertionError) as labels, \
                patch.object(mp, "score", side_effect=AssertionError) as score:
            result = fetch.release(self.opts)
        labels.assert_not_called()
        score.assert_not_called()
        self.assertEqual(len(calls), 2 * 133)
        self.assertEqual(len(set(calls)), len(calls))
        self.assertTrue(all(mp._FEATURES.fullmatch(p.split(guard.CONDITION + "/")[1]) for p in calls))
        self.assertNotIn(SECRET, str(result))
        self.assertNotIn("request", str(result))
        self.assertEqual([c.args[0] for c in self.remote.call_args_list], [fetch.SUMS, *self.names[:2]])
        self.assertEqual(set(self.root.iterdir()), {self.sums_path, self.first, self.second})
        self.assertEqual([r["sessions"] for r in result["archives"]], [99, 99])

    def test_archive_digest_precedes_parsing(self):
        self.data[self.names[0]] += b"anything"
        with patch.object(approved, "_scan") as scan, self.assertRaises(fetch.Rejected):
            fetch.release(self.opts)
        scan.assert_not_called()
        self.assertFalse(self.first.exists())
        self.assertTrue(self.sums_path.exists())

    def test_inconsistent_archive(self):
        actor = self.people[0]
        prefix = actor + "/" + guard.CONDITION + "/"
        bad = [self.files[1:], self.files + self.files[:1], self.files[:-1],
               self.files + [(prefix + "session/steps/acc_999/transcript.jsonl", b"\xff", tarfile.REGTYPE)]]
        for suffix in ("../x", "/x", "bad\\x", "./bad", "data:stream"):
            bad.append(self.files + [(prefix + suffix, b"", tarfile.REGTYPE)])
        for kind in (tarfile.LNKTYPE, tarfile.SYMTYPE, tarfile.FIFOTYPE):
            bad.append(self.files + [(prefix + "linked", b"", kind)])
        bad.append(self.files + [("other/" + guard.CONDITION + "/x", b"", tarfile.REGTYPE)])
        for i, members in enumerate(bad):
            blob = archive(members)
            with self.subTest(case=i), patch.dict(mp.HASHES, {actor: digest(blob)}), \
                    self.assertRaises(ValueError):
                approved.audit(blob, actor, suite)

    def test_expansion_limits_and_trailer(self):
        actor = self.people[0]
        blob = self.blobs[actor]
        for name, value in (("MAX_MEMBER", 8), ("MAX_TAR", 800), ("MAX_ENTRIES", 4)):
            with patch.object(approved, name, value), self.assertRaises(ValueError):
                approved.audit(blob, actor, suite)
        appended = blob + gzip.compress(b"unlisted", mtime=0)
        with patch.dict(mp.HASHES, {actor: digest(appended)}), self.assertRaises(ValueError):
            approved.audit(appended, actor, suite)

    def test_local_seed_then_resume_interrupted_request(self):
        seed = self.home / fetch.SUMS
        seed.write_bytes(self.sums)
        self.opts.sums_from = seed
        self.remote.side_effect = [self.blobs[self.people[0]], TimeoutError(SECRET)]
        with self.assertRaises(fetch.Rejected) as error:
            fetch.release(self.opts)
        self.assertFalse(fetch.TRANSFERRING.get())
        self.assertNotIn(SECRET, str(error.exception))
        self.assertEqual(self.sums_path.read_bytes(), self.sums)
        before = self.first.stat()
        self.assertFalse(self.second.exists())
        self.remote.reset_mock()
        self.remote.side_effect = [self.blobs[self.people[1]]]
        self.opts.sums_from = None
        result = fetch.release(self.opts)
        self.assertEqual([r["source"] for r in result["archives"]], ["cache", "public"])
        self.assertEqual(self.remote.call_count, 1)
        self.assertEqual(self.remote.call_args.args[0], self.names[1])
        self.assertEqual(before.st_mtime_ns, self.first.stat().st_mtime_ns)
        self.assertEqual(before.st_ino, self.first.stat().st_ino)

    def test_offline_never_writes_even_when_missing(self):
        self.opts.offline = True
        with self.assertRaises(fetch.Rejected):
            fetch.release(self.opts)
        self.assertFalse(self.root.exists())
        self.remote.assert_not_called()
        self.opts.offline = False
        fetch.release(self.opts)
        self.opts.offline = True
        before = {p: p.stat().st_mtime_ns for p in self.root.iterdir()}
        self.remote.reset_mock()
        with patch.object(cache, "publish", side_effect=AssertionError):
            result = fetch.release(self.opts)
        self.assertEqual(before, {p: p.stat().st_mtime_ns for p in self.root.iterdir()})
        self.assertTrue(result["offline"])
        self.remote.assert_not_called()

    def test_refuse_poisoned_cache_before_network(self):
        self.root.mkdir()
        self.second.write_bytes(b"bad")
        with self.assertRaises(fetch.Rejected):
            fetch.release(self.opts)
        self.assertEqual(self.second.read_bytes(), b"bad")
        self.sums_path.write_bytes(b"bad")
        with self.assertRaises(fetch.Rejected):
            fetch.release(self.opts)
        self.assertEqual(self.sums_path.read_bytes(), b"bad")
        self.remote.assert_not_called()

    def test_no_overwrite_when_destination_appears(self):
        self.root.mkdir()
        self.sums_path.write_bytes(b"other writer")
        with self.assertRaises(ValueError):
            cache.publish(self.sums_path, self.sums, guard.MANIFEST, cache.SUMS_CAP)
        self.assertEqual(self.sums_path.read_bytes(), b"other writer")
        self.assertEqual(list(self.root.iterdir()), [self.sums_path])

    def test_unfinished_staging_is_not_a_cache(self):
        self.root.mkdir()
        old = self.root / ".r14p-crash.partial"
        old.write_bytes(b"incomplete")
        with patch.object(os, "fsync", side_effect=OSError), self.assertRaises(fetch.Rejected):
            fetch.release(self.opts)
        self.assertEqual(list(self.root.iterdir()), [old])
        fetch.release(self.opts)
        self.assertEqual(old.read_bytes(), b"incomplete")
        self.assertEqual(self.sums_path.read_bytes(), self.sums)

    def test_no_changed_registration_or_deleted_object(self):
        def mutate(name, *_):
            self.opts.plan.write_bytes(b"{}")
            return self.data[name]

        self.remote.side_effect = mutate
        with self.assertRaises(fetch.Rejected):
            fetch.release(self.opts)
        self.assertFalse(self.sums_path.exists())
        self.opts = options(self.home, self.root, self.registration)

        def remove(name, *_):
            if name == self.names[1]:
                self.first.unlink()
            return self.data[name]

        self.remote.side_effect = remove
        with self.assertRaises(fetch.Rejected):
            fetch.release(self.opts)

    def test_external_only_and_no_hardlink(self):
        with self.assertRaises(ValueError):
            cache.external(cache.PROJECT / "nested")
        self.root.mkdir()
        self.sums_path.write_bytes(self.sums)
        os.link(self.sums_path, self.home / "other")
        with self.assertRaises(fetch.Rejected):
            fetch.release(self.opts)
        self.remote.assert_not_called()

    def test_decline_bad_redirects(self):
        redirect = cache.PublicRedirect(fetch.SUMS)
        req = Request(cache.BASE + fetch.SUMS)
        for url in ("http://huggingface.co", "https://not-hf.co", "https://hf.co.invalid",
                    "https://token@us.aws.cdn.hf.co/file", "https://us.gcp.cdn.hf.co:81/file",
                    cache.BASE + "traces/unregistered", "https://us.aws.cdn.hf.co/traces/other",
                    "https://us.aws.cdn.hf.co/%74races/other", "https://unknown.hf.co/file"):
            with self.assertRaises(ValueError):
                redirect.redirect_request(req, None, 302, "", {}, url)
        cdn = "https://cas-bridge.xethub.hf.co/opaque?sig=abc"
        self.assertEqual(redirect.redirect_request(req, None, 302, "", {}, cdn).full_url, cdn)
        resolved = "https://huggingface.co/api/resolve-cache/datasets/mempabench/" + \
                   "mempabench-traces/" + guard.REVISION + "/" + fetch.SUMS
        self.assertEqual(redirect.redirect_request(req, None, 302, "", {}, resolved).full_url, resolved)

    def test_transport_scope_and_body(self):
        actor = self.people[0]
        url, h, blob = self.names[0], self.hashes[actor], self.blobs[actor]
        with patch.object(cache, "build_opener") as build:
            for remote, expected, cap, actors in (
                    (url, h, cache.ARCHIVE_CAP, ()), (url, h, cache.ARCHIVE_CAP, self.people[1:]),
                    (url, h, 123, (actor,)), (url, "1" * 64, cache.ARCHIVE_CAP, (actor,)),
                    ("../other", h, cache.ARCHIVE_CAP, (actor,))):
                with self.assertRaises(ValueError):
                    transport(remote, expected, cap, actors)
            build.assert_not_called()
            for status, payload in ((429, blob), (200, blob[:-1])):
                response = BytesIO(payload)
                response.status = status
                build.return_value.open.return_value = response
                with self.assertRaises(ValueError):
                    transport(url, h, cache.ARCHIVE_CAP, (actor,))
            response = BytesIO(blob)
            response.status = 200
            build.return_value.open.return_value = response
            self.assertEqual(transport(url, h, cache.ARCHIVE_CAP, (actor,)), blob)
            self.assertEqual(build.call_args.args[0].proxies, {})
            self.assertEqual(build.return_value.open.call_args.args, (cache.BASE + url,))

    def test_transport_scope_resets_on_success(self):
        def serve(name, expected, limit, actors):
            self.assertTrue(fetch.TRANSFERRING.get())
            self.assertEqual(actors, tuple(self.people[:2]))
            return self.data[name]

        self.remote.side_effect = serve
        fetch.release(self.opts)
        self.assertFalse(fetch.TRANSFERRING.get())


@unittest.skipUnless(DEV is not None, "Supply --dev-root for local user_a verification")
class ExistingDevelopment(unittest.TestCase):
    def test_only_user_a_and_original_feature_identity(self):
        with TemporaryDirectory(dir=HERE) as td:
            opts = options(Path(td), DEV, plan(["user_a"]), offline=True)
            with patch.object(cache, "download", side_effect=AssertionError), \
                    patch.object(cache, "publish", side_effect=AssertionError), \
                    patch.object(mp, "_answer_index", side_effect=AssertionError), \
                    patch.object(mp, "score", side_effect=AssertionError):
                receipt = fetch.release(opts)
                self.assertEqual(len(receipt["archives"]), 1)
                got = receipt["archives"][0]
                self.assertEqual((got["actor"], got["features"], got["probes"]), ("user_a", 133, 33))
                reference = suite.feature_identity(*suite.feature_only(DEV, "user_a"))
                self.assertEqual({k: got[k] for k in reference}, reference)
            print("Development-only receipt", json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    unittest.main()
