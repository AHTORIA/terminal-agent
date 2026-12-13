"""Open the caller's storage explicitly. The CLI needs only standard SQLite."""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Protocol


class ManagedDatabase(Protocol):
    """Session-scoped database capability. Deliberately not os.PathLike."""

    @property
    def parent(self) -> Path: ...

    def is_file(self) -> bool: ...

    def connect(self, **options: Any) -> Any: ...


Database = Path | ManagedDatabase


def connect(database: Database, **options: Any):
    # Do not cast a capability to a bare filename, even after a failed unlock.
    if isinstance(database, (Path, str)):
        return sqlite3.connect(database, **options)
    return database.connect(**options)
