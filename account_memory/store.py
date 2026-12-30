"""An account has at most one encrypted continuity record. No login or HTTP state is cached."""
from __future__ import annotations

from base64 import b64decode, b64encode
from contextlib import closing
from dataclasses import dataclass
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import sqlite3
from uuid import uuid4

import httpx

from .identity import AccessError, Identity, SignedOut, Stale

# D1 REST accepts positional string parameters. Bind all values, including
# deadlines. The login check and the version comparison belong to the same SQL
# statement as the change, including the first opt-in and irreversible erase.
_ALLOWED = """
    CAST(? AS INTEGER) > CAST(strftime('%s','now') AS INTEGER)
    AND NOT EXISTS (SELECT 1 FROM echo_signed_out WHERE ticket=?)
"""
_READ = """
    SELECT p.revision, p.sealed FROM (SELECT 1) AS authorized
    LEFT JOIN echo_profiles AS p ON p.owner=? WHERE
""" + _ALLOWED
_CHECK = _READ.replace("p.revision, p.sealed", "p.revision")
_CREATE = """
    INSERT INTO echo_profiles (owner, revision, sealed)
    SELECT ?, ?, ? WHERE
""" + _ALLOWED + " ON CONFLICT(owner) DO NOTHING"
_SAVE = """
    UPDATE echo_profiles SET revision=?, sealed=? WHERE owner=? AND revision=? AND
""" + _ALLOWED
_ERASE = "DELETE FROM echo_profiles WHERE owner=? AND revision=? AND " + _ALLOWED
_REVOKE = "INSERT INTO echo_signed_out(ticket,expires) VALUES(?,?) ON CONFLICT(ticket) DO NOTHING"


class SQLite:
    """Single-host service on a persistent private volume, never an automatic fallback."""

    def __init__(self, path: str):
        file = Path(path)
        if (not file.is_absolute() or not file.is_file() or file.is_symlink()
                or file.resolve().is_relative_to(Path(__file__).resolve().parents[1])):
            raise AccessError()
        self._url = file.resolve().as_uri() + "?mode=rw"

    def query(self, sql: str, params: tuple[str, ...]) -> tuple[list[dict], int]:
        try:
            with closing(sqlite3.connect(self._url, uri=True, timeout=4)) as db, db:
                db.row_factory = sqlite3.Row
                db.execute("PRAGMA secure_delete=ON")
                cursor = db.execute(sql, params)
                return [dict(row) for row in cursor], max(0, cursor.rowcount)
        except sqlite3.Error:
            raise AccessError() from None


@lru_cache(maxsize=1)
def tls_context():
    # Only the process's public trust roots are shared. HTTP clients, tokens,
    # cookies, authorization and query results never enter this cache.
    return httpx.create_ssl_context(trust_env=False)


class D1:
    """Server-side only. No endpoint from the browser, HTTP proxy, cookies or redirects."""

    def __init__(self, config):
        account, database = config["account_id"], config["database_id"]
        if (not re.fullmatch("[0-9a-f]{32}", account)
                or not re.fullmatch(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", database)):
            raise AccessError()
        self._url = f"https://api.cloudflare.com/client/v4/accounts/{account}/d1/database/{database}/query"
        self._token = config["api_token"]
        if not isinstance(self._token, str) or not self._token.strip():
            raise AccessError()
        self._client = None

    def close(self):
        if self._client is not None:
            self._client.close()
            self._client = None

    def query(self, sql: str, params: tuple[str, ...]) -> tuple[list[dict], int]:
        try:
            if self._client is None:
                self._client = httpx.Client(timeout=8, trust_env=False, follow_redirects=False, verify=tls_context())
            r = self._client.post(self._url, headers={"Authorization": "Bearer " + self._token},
                                  json={"sql": sql, "params": list(params)})
            r.raise_for_status()
            data = r.json()
            if data["success"] is not True or data.get("errors"):
                raise AccessError()
            result, = data["result"]
            meta, rows = result["meta"], result["results"]
            changes = meta["changes"]
            if (result["success"] is not True or meta.get("served_by_primary", True) is not True
                    or not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows)
                    or type(changes) is not int or changes not in (0, 1)):
                raise AccessError()
            return rows, changes
        except (httpx.HTTPError, OSError, KeyError, TypeError, ValueError, AttributeError):
            # A timeout on a write is indeterminate. Never replay or log the body.
            raise AccessError() from None


@dataclass(frozen=True, repr=False)
class Snapshot:
    revision: str
    data: bytes


def _aad(owner: str, revision: str) -> bytes:
    return json.dumps(["echo-profile-v1", owner, revision], separators=(",", ":")).encode("ascii")


class Store:
    def __init__(self, identity: Identity, db: D1 | SQLite, key: str):
        # Optional for guest-only installations. Never substitute plaintext.
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        raw = b64decode(key, validate=True)
        if len(raw) != 32 or len(set(raw)) == 1:
            raise AccessError()
        self._cipher = AESGCM(raw)
        self.identity, self.db = identity, db

    def _query(self, sql, *params):
        self.identity.check()
        response = self.db.query(sql, (*params, str(self.identity.expires), self.identity.ticket))
        self.identity.check()
        return response

    def _row(self, sql):
        rows, _ = self._query(sql, self.identity.owner)
        if not rows:
            raise SignedOut()
        if len(rows) != 1 or "revision" not in rows[0]:
            raise AccessError()
        return rows[0]

    def check(self, revision: str | None) -> None:
        if self._row(_CHECK)["revision"] != revision:
            raise Stale()

    def load(self) -> Snapshot | None:
        from cryptography.exceptions import InvalidTag

        row = self._row(_READ)
        try:
            revision, sealed = row["revision"], row["sealed"]
            if revision is None and sealed is None:
                return None
            if not re.fullmatch("[a-f0-9]{32}", revision) or len(sealed) > 1_000_000:
                raise AccessError()
            raw = b64decode(sealed, validate=True)
            data = self._cipher.decrypt(raw[:12], raw[12:], _aad(self.identity.owner, revision))
        except (KeyError, TypeError, ValueError, InvalidTag):
            raise AccessError() from None
        return Snapshot(revision, data)

    def save(self, expected: str | None, data: bytes) -> str:
        """None is exclusively for an explicit opt-in. An interrupted update cannot create."""
        revision, nonce = uuid4().hex, os.urandom(12)
        owner = self.identity.owner
        encrypted = self._cipher.encrypt(nonce, data, _aad(owner, revision))
        sealed = b64encode(nonce + encrypted).decode("ascii")
        if len(sealed) > 1_000_000:
            raise AccessError()
        if expected is None:
            _, changes = self._query(_CREATE, owner, revision, sealed)
        else:
            _, changes = self._query(_SAVE, revision, sealed, owner, expected)
        if changes != 1 or self.load() != Snapshot(revision, data):
            raise Stale()
        return revision

    def erase(self, revision: str) -> None:
        _, changes = self._query(_ERASE, self.identity.owner, revision)
        if changes != 1 or self.load() is not None:
            raise Stale()

    def revoke(self) -> None:
        # Streamlit reads its signed cookie when the websocket opens. Other
        # already open tabs with this same login must also lose access.
        self.db.query(_REVOKE, (self.identity.ticket, str(self.identity.expires)))
        try:
            self._row(_CHECK)
        except SignedOut:
            return
        raise AccessError()
