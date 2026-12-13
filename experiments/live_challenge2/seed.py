"""Reconstruct old synthetic SQLite rows from the archived product, not a live profile."""

from __future__ import annotations

import argparse
from contextlib import closing
from datetime import date, timedelta
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import UUID

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run import BASE, PRIOR, code, offline, snapshot


def docs(db):
    """Trusted product schema, synthetic values, canonical ordering, no raw database."""
    with closing(sqlite3.connect(db)) as connection:
        schema, tables = [], {}
        for kind, name, sql in connection.execute(
                "SELECT type,name,sql FROM sqlite_master WHERE sql IS NOT NULL "
                "ORDER BY type='table' DESC,type,name").fetchall():
            if not name.isidentifier() or kind not in ("table", "view", "index"):
                raise AssertionError(name)
            schema.append(sql)
            if kind != "table":
                continue
            rows = []
            for row in connection.execute(f'SELECT * FROM "{name}"'):
                rows.append([{"bytes": x.hex()} if isinstance(x, bytes) else x for x in row])
            if rows:
                tables[name] = sorted(rows, key=repr)
        return schema, tables


def build(path):
    tmp, data = path / "product", {}
    snapshot(tmp)
    sys.path[:0] = [str(tmp / PRIOR), str(tmp / "examples/emotional-companion"), str(tmp)]
    sys.addaudithook(offline)
    for key in ("LANGCHAIN_TRACING_V2", "LANGSMITH_TRACING", "LANGSMITH_TRACING_V2",
                "STREAMLIT_BROWSER_GATHER_USAGE_STATS"):
        os.environ[key] = "false"
    from fixtures import WORLD, management, memory_turn
    if Path(management.__file__).resolve() != (tmp / "examples/emotional-companion/core/management.py").resolve():
        raise ValueError("Not operating on the archived product")
    schema = None
    a = "我住在陶溪镇。"
    b = "2026年2月30日我住在银沙镇。"
    c = "我现在搬到云谷镇。"
    for key, first, quotes, erase in (
        ("invalid", "2026-03-10", [a,b], None),
        ("shadow", "2026-03-10", [a,b,c], None),
        ("removed", "2026-03-10", [a,c], "old2"),
        ("task", "2025-12-30", ["我明天和后天参加面试。"], None),
    ):
        db = path / f"{key}.sqlite3"
        turns = []
        for i, quote in enumerate(quotes):
            day = date.fromisoformat(first) + timedelta(days=i)
            tid = "old"+str(i+1)
            proposals = [] if key == "task" else [("home", quote)]
            memory_turn(db, tid, quote, proposals, today=day)
            turns.append(dict(date=day.isoformat(), id=tid, text=quote, facts=proposals))
        if erase:
            # Only a control revision nonce would vary. Pin it in the simulated fixture.
            with patch.object(management, "uuid4", return_value=UUID(int=1)):
                if management.forget(db, WORLD, erase) != 1:
                    raise AssertionError("Unexpected removal count")
        ddl, rows = docs(db)
        if schema is None:
            schema = ddl
        if ddl != schema:
            raise AssertionError("Different database layouts")
        data[key] = dict(turns=turns, revoked=erase, records=rows)
    return dict(source=BASE, code=code(tmp), schema=schema, fixtures=data)


def main():
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("--out", type=Path)
    args = cmd.parse_args()
    with TemporaryDirectory(prefix="r26-seed-") as tmp:
        bundle = build(Path(tmp))
    payload = (json.dumps(bundle, ensure_ascii=False, sort_keys=True, indent=2)+"\n").encode("utf8")
    if args.out:
        with args.out.open("xb") as handle:
            handle.write(payload)
    else:
        if payload != (HERE / "legacy.json").read_bytes().replace(b"\r\n", b"\n"):
            raise ValueError("Checked-in legacy fixture differs from the archived replay")
    for name, row in bundle["fixtures"].items():
        print(name, [(x[5],x[6],x[7],x[9]) for x in row["records"]["memory_events"]])
    print(sha256(payload).hexdigest(), "LF bytes", len(payload))


if __name__ == "__main__":
    main()
