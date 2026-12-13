"""Storage capabilities for Echo Studio, independent of LangGraph and Streamlit.

Transient sessions share a uniquely named SQLite RAM database across graph
nodes. Encrypted databases are never coerced to filenames by the graph.
"""
from __future__ import annotations

import os
import secrets
import sqlite3
import tempfile
from contextlib import closing, contextmanager
from pathlib import Path

try:
    from sqlcipher3 import dbapi2 as cipher
except (ImportError, OSError):
    cipher = None  # Temporary RAM-only conversations still work.


class VaultError(OSError):
    """Show a generic error to the UI. No key, path or source text belongs there."""


class ProfileBusy(VaultError):
    """Another operation owns this profile's session-level lock."""


STORAGE_ERRORS = (OSError, sqlite3.Error) + ((cipher.Error,) if cipher else ())
INTEGRITY_ERRORS = (sqlite3.IntegrityError,) + ((cipher.IntegrityError,) if cipher else ())


class TransientDatabase:
    """Keep one connection alive while nodes open independent connections."""

    def __init__(self, parent: Path):
        self.parent = parent
        self._uri = f"file:echo-{secrets.token_hex(24)}?mode=memory&cache=shared"
        self._anchor = sqlite3.connect(self._uri, uri=True, check_same_thread=False)
        self._anchor.execute("PRAGMA temp_store=MEMORY")
        self._anchor.execute("CREATE TABLE echo_transient (session INTEGER)")

    def connect(self, **options):
        if not self.is_file():
            raise VaultError("Transient storage has expired")
        db = sqlite3.connect(self._uri, uri=True, **options)
        try:
            db.execute("PRAGMA temp_store=MEMORY")
            db.execute("SELECT 1 FROM echo_transient")
        except BaseException:
            db.close()
            raise
        return db

    def is_file(self) -> bool:
        return self._anchor is not None

    def close(self) -> None:
        if self._anchor is not None:
            self._anchor.close()
            self._anchor = None


def _single_file(path: Path) -> bool:
    return (not path.parent.is_symlink() and not path.is_symlink()
            and path.is_file() and path.stat().st_nlink == 1)


def _open(path: Path, key: bytes, **options):
    """Open an existing file only. Fail closed if the driver lacks encryption."""
    if cipher is None:
        raise VaultError("SQLCipher is unavailable")
    if not _single_file(path) or len(key) != 32:
        raise VaultError("Missing or unsafe vault file")
    db = cipher.connect(path.absolute().as_uri() + "?mode=rw", uri=True, **options)
    try:
        # SQLCipher's raw key notation, sent to sqlite3_key rather than SQL logs.
        if not hasattr(db, "set_key"):
            raise VaultError("Encrypted storage requires SQLCipher")
        db.set_key(b"x'" + key.hex().encode("ascii") + b"'")
        for setting, expected in (("cipher_status", "1"), ("cipher_use_hmac", "1"),
                                  ("cipher_plaintext_header_size", "0")):
            row = db.execute("PRAGMA " + setting).fetchone()
            if not row or str(row[0]) != expected:
                raise VaultError("SQLCipher settings unavailable")
        db.execute("PRAGMA temp_store=MEMORY")
        if (db.execute("PRAGMA temp_store").fetchone() != (2,)
                or ("TEMP_STORE=0",) in db.execute("PRAGMA compile_options").fetchall()):
            raise VaultError("In-memory temporary storage unavailable")
        db.execute("PRAGMA secure_delete=ON")
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA foreign_keys=ON")
        return db
    except BaseException:
        db.close()
        raise


def _verify(db, user_id: str, *, full: bool = False) -> None:
    if db.execute("SELECT version,user_id FROM echo_vault").fetchall() != [(2, user_id)]:
        raise VaultError("Unexpected vault identity")
    if full and (db.execute("PRAGMA cipher_integrity_check").fetchone()
                 or db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]
                 or db.execute("PRAGMA foreign_key_check").fetchone()):
        raise VaultError("Vault failed integrity verification")


_LEGACY_TABLES = {
    "memory_facts": "user_id key value source_turn_id",
    "memory_title_facts": "user_id title key value source_turn_id",
    "memory_turns": "user_id turn_id input_hash result",
    "memory_events": "id user_id key owner value source_turn_id recorded_on event_on kind status",
    "memory_topics": "user_id token event_id",
    "companion_controls": "user_id revision care",
    "companion_tasks": "user_id key due_on delivered_turn cancelled",
    "companion_tools": "user_id turn_id name receipt",
    "companion_care_days": "user_id day key turn_id",
    "retired_turns": "user_id turn_id",
    "companion_pending": "user_id turn_id input_hash",
    "memory_schema": "version",
}


def _legacy_layout(db, tables: list[str], user_id: str) -> None:
    """Physical SQLite integrity does not establish application-level compatibility."""
    for table in tables:
        columns = db.execute(f"PRAGMA legacy.table_xinfo({table})").fetchall()
        if ([c[1] for c in columns] != _LEGACY_TABLES[table].split() or any(c[6] for c in columns)):
            raise VaultError("Unsupported legacy columns")
        if table != "memory_schema" and db.execute(
            f"SELECT 1 FROM legacy.{table} WHERE user_id IS NOT ? LIMIT 1", (user_id,)
        ).fetchone():
            raise VaultError("Legacy profile contains a different user")
    if "companion_pending" in tables:
        if "retired_turns" not in tables or db.execute("SELECT 1 FROM legacy.companion_pending LIMIT 1").fetchone():
            raise VaultError("Cannot migrate unfinished attempts")
    if "companion_controls" in tables and db.execute(
        "SELECT 1 FROM legacy.companion_controls WHERE care NOT IN (0,1) OR care IS NULL LIMIT 1"
    ).fetchone():
        raise VaultError("Unknown legacy preferences")
    versions = db.execute("SELECT version FROM legacy.memory_schema").fetchall() if "memory_schema" in tables else []
    if versions and versions != [(1,)]:
        raise VaultError("Unsupported legacy version")
    if versions:
        if not {"memory_events", "memory_facts", "memory_title_facts", "memory_topics"} <= set(tables):
            raise VaultError("Incomplete legacy schema")
        current = "SELECT user_id,key,value,source_turn_id FROM legacy.memory_events WHERE status='current'"
        projected = ("SELECT user_id,key,value,source_turn_id FROM legacy.memory_facts UNION ALL "
                     "SELECT user_id,key,value,source_turn_id FROM legacy.memory_title_facts")
        for left, right in ((current, projected), (projected, current)):
            if db.execute(f"SELECT * FROM ({left}) EXCEPT SELECT * FROM ({right}) LIMIT 1").fetchone():
                raise VaultError("Legacy current projection disagrees with events")


def _copy_legacy(db, source: Path, user_id: str) -> None:
    """Read an inactive, trusted d6cd697 profile. Leave the source untouched."""
    if not _single_file(source) or any(os.path.lexists(str(source) + suffix)
                                       for suffix in ("-journal", "-shm", "-wal")):
        raise VaultError("Legacy profile must be offline")
    if not source.stat().st_size:
        return  # Old unused profiles were zero-byte files.
    # Even a read-only SQLite WAL open can create plaintext -wal / -shm files.
    # d6cd697 used rollback journaling. Reject altered files before ATTACH.
    with source.open("rb") as stream:
        header = stream.read(20)
    if header[:16] != b"SQLite format 3\0" or header[18:20] != b"\x01\x01":
        raise VaultError("Legacy profile must be an offline rollback-journal database")
    db.execute("ATTACH DATABASE ? AS legacy KEY ''", (source.absolute().as_uri() + "?mode=ro",))
    try:
        db.execute("BEGIN")
        tables = []
        for kind, name in db.execute("SELECT type,name FROM legacy.sqlite_master"):
            if kind == "index" or (kind == "view" and name == "companion_all_facts"):
                continue
            if kind != "table" or name not in _LEGACY_TABLES:
                raise VaultError("Unsupported legacy schema")
            tables.append(name)
        if db.execute("PRAGMA legacy.integrity_check").fetchall() != [("ok",)]:
            raise VaultError("Legacy integrity check failed")
        _legacy_layout(db, tables, user_id)
        db.execute("SELECT sqlcipher_export('main','legacy')").fetchall()
        for table in tables:
            if db.execute(f"SELECT (SELECT count(*) FROM legacy.{table}) <> "
                          f"(SELECT count(*) FROM main.{table})").fetchone()[0]:
                raise VaultError("Legacy copy incomplete")
            if db.execute(f"SELECT * FROM legacy.{table} EXCEPT SELECT * FROM main.{table} LIMIT 1").fetchone():
                raise VaultError("Legacy rows changed during export")
        db.commit()
    finally:
        if db.in_transaction:
            db.rollback()
        db.execute("DETACH DATABASE legacy")


class VaultDatabase:
    """Only a live, authorized web session holds this key. Never serialize it."""

    __slots__ = ("path", "_key", "_user")

    def __init__(self, path: Path, user_id: str, key: bytes):
        self.path, self._key, self._user = path, key, user_id

    def __eq__(self, other):
        return isinstance(other, VaultDatabase) and (self.path, self._user) == (other.path, other._user)

    def __reduce__(self):
        raise TypeError("Profile keys cannot be serialized")

    @property
    def parent(self) -> Path:
        return self.path.parent

    @property
    def stem(self) -> str:
        return self.path.stem

    def is_file(self) -> bool:
        return _single_file(self.path)

    def read_bytes(self) -> bytes:
        """Only ciphertext, useful for offline diagnostics."""
        return self.path.read_bytes()

    @contextmanager
    def lease(self, timeout: float = 1.0):
        """Serialize a whole chat turn with edits across local processes.

        A dedicated SQLite lock file carries no data or credentials. It is
        separate because the graph opens several short-lived SQLCipher handles.
        """
        lock = self.path.with_suffix(".mutex")
        if self.parent.is_symlink() or (os.path.lexists(lock) and not _single_file(lock)):
            raise VaultError("Unsafe profile lock")
        with closing(sqlite3.connect(lock, timeout=timeout)) as db, db:
            try:
                db.execute("BEGIN IMMEDIATE")
            except sqlite3.OperationalError as exc:
                raise ProfileBusy("Profile in use") from exc
            yield

    def initialize(self, legacy: Path | None = None) -> None:
        """Publish only a fully verified ciphertext. Never overwrite a target."""
        with self.lease():
            if os.path.lexists(self.path):
                raise FileExistsError("Profile already exists")
            fd, filename = tempfile.mkstemp(dir=self.parent, prefix=".vault-", suffix=".sqlite3")
            os.close(fd)
            staged = Path(filename)
            try:
                with closing(_open(staged, self._key)) as db, db:
                    if legacy is not None:
                        _copy_legacy(db, legacy, self._user)
                    db.execute("CREATE TABLE echo_vault (version INTEGER, user_id TEXT PRIMARY KEY)")
                    db.execute("INSERT INTO echo_vault VALUES (2, ?)", (self._user,))
                with closing(_open(staged, self._key)) as db:
                    _verify(db, self._user, full=True)
                # Atomic, no-clobber publication on supported local filesystems.
                os.link(staged, self.path)
            finally:
                staged.unlink(missing_ok=True)

    def connect(self, *, full: bool = False, **options):
        db = _open(self.path, self._key, **options)
        try:
            _verify(db, self._user, full=full)
        except BaseException:
            db.close()
            raise
        return db
