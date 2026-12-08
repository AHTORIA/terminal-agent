import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path

from .schema import Preference


class MemoryStore:
    def __init__(self, path: Path):
        self.path = path

    @contextmanager
    def connection(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=3)) as db, db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS preferences (
                    key TEXT PRIMARY KEY, quote TEXT NOT NULL, revision INTEGER NOT NULL
                )
            """)
            yield db

    @staticmethod
    def _read(db, limit: int) -> list[Preference]:
        rows = db.execute(
            "SELECT key, quote FROM preferences ORDER BY revision DESC, key LIMIT ?", (limit,)
        )
        return [Preference(key=key, quote=quote) for key, quote in rows]

    def read(self, limit: int = 24) -> list[Preference]:
        with self.connection() as db:
            return self._read(db, limit)

    def update(self, items: list[Preference]) -> tuple[int, list[Preference]]:
        with self.connection() as db:
            # Serialize read-modify-write even when two terminals share this database.
            db.execute("BEGIN IMMEDIATE")
            before = db.total_changes
            for item in items:
                db.execute("""
                    INSERT INTO preferences(key, quote, revision)
                    VALUES (?, ?, (SELECT COALESCE(MAX(revision), 0) + 1 FROM preferences))
                    ON CONFLICT(key) DO UPDATE SET quote=excluded.quote, revision=excluded.revision
                    WHERE preferences.quote <> excluded.quote
                """, (item.key, item.quote))
            return db.total_changes - before, self._read(db, 24)
