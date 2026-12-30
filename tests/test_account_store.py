"""Real SQLite statements and authenticated encryption. No credentials or network."""
from base64 import b64encode
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from importlib.util import find_spec
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

import httpx

from account_memory import store
from account_memory.identity import AccessError, SignedOut, Stale, authorize

ISSUER = "https://accounts.example.invalid"
CLIENT = "example-client"
# Public deterministic test vector only. Production has no built-in key.
TEST_VECTOR = b64encode(bytes(range(32))).decode("ascii")


def claims(subject="fixture-a"):
    now = int(time.time())
    return dict(is_logged_in=True, iss=ISSUER, sub=subject, aud=CLIENT, iat=now - 60, exp=now + 3600)


def install(path):
    with closing(sqlite3.connect(path)) as db:
        db.executescript(Path(store.__file__).with_name("schema.sql").read_text(encoding="utf-8"))


class IdentityTests(unittest.TestCase):
    def test_identity_is_issuer_and_subject_not_display_fields(self):
        for_user = claims()
        a = authorize(for_user, ISSUER, CLIENT)
        self.assertEqual(a, authorize(dict(for_user, email="changed", name="test"), ISSUER, CLIENT))
        self.assertNotEqual(a.owner, authorize(dict(for_user, sub="different"), ISSUER, CLIENT).owner)
        other = "https://other.example.invalid"
        self.assertNotEqual(a.owner, authorize(dict(for_user, iss=other), other, CLIENT).owner)
        self.assertIsNone(authorize({"is_logged_in": False, "sub": "fixture-a"}, ISSUER, CLIENT))
        session = authorize(dict(for_user, nonce="next-login"), ISSUER, CLIENT)
        self.assertEqual(a.owner, session.owner)
        self.assertNotEqual(a.ticket, session.ticket)
        self.assertNotIn(for_user["sub"], repr(a))

    def test_reject_ambiguous_expired_or_wrong_recipient(self):
        now = int(time.time())
        for changes in (dict(is_logged_in="true"), dict(iss=ISSUER + "/"), dict(sub=""),
                        dict(sub=" subject "), dict(sub="👤"), dict(aud=["other"]),
                        dict(aud=[CLIENT, "other"]), dict(azp="other"), dict(exp=now),
                        dict(iat=now+100), dict(iat=False), dict(nbf=now+50), dict(exp=str(now+50))):
            with self.subTest(changes=changes), self.assertRaises(SignedOut):
                authorize(dict(claims(), **changes), ISSUER, CLIENT)
        self.assertTrue(authorize(dict(claims(), aud=["other", CLIENT], azp=CLIENT), ISSUER, CLIENT))


@unittest.skipUnless(find_spec("cryptography"), "account encryption dependency")
class StorageTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "account.db"
        install(self.path)
        self.sql = store.SQLite(str(self.path))
        self.login = claims()
        self.a, self.b = self.open(), self.open(sub="fixture-b")

    def open(self, **kwargs):
        return store.Store(authorize(dict(self.login, **kwargs), ISSUER, CLIENT), self.sql, TEST_VECTOR)

    def test_erase_then_recreate_and_late_saves_cannot_revive_previous_profile(self):
        old = self.a.save(None, b"old text")
        current = self.open().save(old, b"corrected")
        for version in (None, old):
            with self.assertRaises(Stale):
                self.a.save(version, b"late")
        with self.assertRaises(Stale):
            self.a.erase(old)
        self.assertEqual(self.a.load(), store.Snapshot(current, b"corrected"))
        self.a.erase(current)
        with self.assertRaises(Stale):
            self.a.save(current, b"late")
        self.assertIsNone(self.a.load())
        fresh = self.a.save(None, b"new")
        with self.assertRaises(Stale):
            self.a.erase(current)
        self.assertEqual(self.open().load(), store.Snapshot(fresh, b"new"))

    def test_concurrent_clients_have_one_winner(self):
        old = self.a.save(None, b"early")

        def save(data):
            try:
                return self.open().save(old, data)
            except Stale:
                return None

        with ThreadPoolExecutor(2) as pool:
            versions = list(pool.map(save, (b"first", b"second")))
        self.assertEqual(versions.count(None), 1)
        self.assertIn(self.open().load().revision, versions)

    def test_wrong_owner_modified_ciphertext_and_wrong_key_fail_closed(self):
        original = self.a.save(None, b"account exclusive")
        self.assertNotIn(b"account exclusive", self.path.read_bytes())
        self.assertNotIn(b"fixture-a", self.path.read_bytes())
        self.assertIsNone(self.b.load())
        with self.assertRaises(Stale):
            self.b.save(original, b"cannot overwrite another account")
        with self.assertRaises(Stale):
            self.b.erase(original)
        with self.assertRaises(AccessError):
            store.Store(self.a.identity, self.sql, b64encode(bytes(range(1, 33)))).load()
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("INSERT INTO echo_profiles SELECT ?,revision,sealed FROM echo_profiles",
                       (self.b.identity.owner,))
            db.execute("UPDATE echo_profiles SET revision=? WHERE owner=?", ("0"*32, self.a.identity.owner))
        for client in (self.a, self.b):
            with self.assertRaises(AccessError):
                client.load()

    def test_same_cookie_logout_interrupts_old_tabs_and_inflight_writers(self):
        version = self.a.save(None, b"saved")
        old, other = self.open(), self.open(nonce="different-login")
        self.a.revoke()
        with self.assertRaises(SignedOut):
            old.load()
        with self.assertRaises(Stale):
            old.save(version, b"late")
        with self.assertRaises(Stale):
            old.erase(version)
        self.assertEqual(other.load().data, b"saved")
        other.erase(version)
        with self.assertRaises(Stale):
            old.save(None, b"late opt-in")
        with patch("account_memory.identity.time.time", return_value=other.identity.expires):
            with self.assertRaises(SignedOut):
                other.check(None)

    def test_d1_transport_contract_against_same_sql(self):
        config = dict(account_id="a"*32, database_id="12345678-1234-1234-1234-123456789abc",
                      api_token="fixture")
        def respond(request):
            self.assertEqual(request.url.host, "api.cloudflare.com")
            self.assertEqual(request.headers["Authorization"], "Bearer fixture")
            self.assertNotIn(b"confidential", request.content)
            post = json.loads(request.content)
            self.assertTrue(all(isinstance(arg, str) for arg in post["params"]))
            rows, changed = self.sql.query(post["sql"], tuple(post["params"]))
            item = dict(success=True, results=rows, meta=dict(served_by_primary=True, changes=changed))
            return httpx.Response(200, json=dict(success=True, errors=[], result=[item]))

        factory = httpx.Client
        def client(**kwargs):
            self.assertIs(kwargs["trust_env"], False)
            self.assertIs(kwargs["follow_redirects"], False)
            return factory(transport=httpx.MockTransport(respond), **kwargs)

        remote = store.Store(self.a.identity, store.D1(config), TEST_VECTOR)
        self.addCleanup(remote.db.close)
        with patch.object(httpx, "Client", client):
            old = remote.save(None, b"confidential")
            self.assertEqual(self.a.load().data, b"confidential")
            new = remote.save(old, b"revised")
            remote.check(new)
            remote.erase(new)
            self.assertIsNone(remote.load())
            remote.revoke()

    def test_d1_indeterminate_or_replica_results_are_not_accepted(self):
        config = dict(account_id="0"*32, database_id="00000000-0000-0000-0000-000000000000",
                      api_token="private-fixture")
        with self.assertRaises(AccessError):
            store.D1(dict(config, account_id="host.invalid/x"))
        db = store.D1(config)
        self.addCleanup(db.close)
        for status, body in ((301, {}), (401, {}), (200, dict(success=False)), (200, {}),
                             (200, dict(success=True, result=[dict(success=True, results=[],
                                                                   meta=dict(served_by_primary=False, changes=0))]))):
            with patch.object(httpx.Client, "send", lambda _, r, **kw: httpx.Response(status, json=body, request=r)):
                with self.assertRaises(AccessError) as ctx:
                    db.query("SELECT 1", ())
            self.assertNotIn("private-fixture", str(ctx.exception))

    def test_committed_write_with_unknown_outcome_must_be_reloaded(self):
        version = self.a.save(None, b"before")
        with patch.object(self.a, "load", side_effect=AccessError):
            with self.assertRaises(AccessError):
                self.a.save(version, b"after")
        self.assertEqual(self.open().load().data, b"after")
        with self.assertRaises(Stale):
            self.a.save(version, b"late")

    def test_login_and_revision_checked_on_every_model_request_including_retry(self):
        from types import SimpleNamespace
        from account_memory import session

        revision = self.a.save(None, b"sample")
        access = session.Session(enabled=True, store=self.a, revision=revision)
        sent = []
        factory = httpx.Client

        def transport(request):
            sent.append(request.content)
            self.open().erase(revision)
            return httpx.Response(200)

        def client(**kwargs):
            return factory(transport=httpx.MockTransport(transport), **kwargs)

        prepared = SimpleNamespace(backend=lambda http_client: http_client, options={})
        class State(dict):
            __getattr__ = dict.__getitem__

        state = State(resume_record=session.profile.Record())
        with patch.object(session.st, "session_state", state), patch.object(httpx, "Client", client):
            with self.assertRaises(Stale):
                with access.model(prepared) as http:
                    http.post("https://model.invalid/", content=b"first")
                    # Even if the SDK swallows the exception, publication is blocked.
                    for _ in range(2):
                        with self.assertRaises(Stale):
                            http.post("https://model.invalid/", content=b"must-not-leave")
        self.assertEqual(sent, [b"first"])
