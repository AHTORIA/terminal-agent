"""Destructive checks run only on closed, disposable copies of synthetic data."""
from __future__ import annotations

from contextlib import closing
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from shutil import copyfile
from time import perf_counter_ns

from engine import elapsed, require
from workload import PROTOCOL, marker, sample, turn_id

TABLES = ("memory_facts", "memory_title_facts", "memory_turns", "memory_events",
          "memory_topics", "companion_controls", "companion_tasks", "companion_tools",
          "companion_care_days", "retired_turns")


def footprint(h):
    with closing(h.connect()) as db:
        def scalar(sql):
            return db.execute(sql).fetchone()[0]
        require(scalar("PRAGMA integrity_check") == "ok" and
                not db.execute("PRAGMA foreign_key_check").fetchone(), "damaged working copy")
        names = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        rows = {}
        for table in TABLES:
            if table in names:
                rows[table] = scalar(f"SELECT count(*) FROM {table}")
                require(not db.execute(f"SELECT 1 FROM {table} WHERE user_id IS NOT ? LIMIT 1",
                                       (h.uid,)).fetchone(), "isolation failure")
        if "memory_events" in names:
            require(scalar("SELECT count(*) FROM memory_events WHERE status='current'") ==
                    rows["memory_facts"] + rows["memory_title_facts"], "projection count mismatch")
        info = {"sqlite": scalar("SELECT sqlite_version()"),
                "cipher": scalar("PRAGMA cipher_version") if h.mode == "vault" else None,
                "rows": rows, "page_size": scalar("PRAGMA page_size"), "pages": scalar("PRAGMA page_count"),
                "free_pages": scalar("PRAGMA freelist_count"), "journal_mode": scalar("PRAGMA journal_mode")}
    extra = sum(p.stat().st_size for p in h.file.parent.glob(h.file.name + "-*"))
    lock = h.file.with_suffix(".mutex")
    return dict(info, db_bytes=h.file.stat().st_size, sidecar_bytes=extra,
                mutex_bytes=lock.stat().st_size if lock.exists() else 0)


def inspect_restart(engine, root, slot, code, n):
    start = perf_counter_ns()
    h = engine.handle(root, slot, code=code)
    restored = elapsed(start)
    canary = marker(slot, n // 10)
    with closing(h.connect()) as db:
        row = db.execute("SELECT value FROM memory_facts WHERE user_id=? AND key='preferred_name'",
                         (h.uid,)).fetchone()
    cost = elapsed(start)
    require(row == (canary,), "lost current alias on restart")
    stats = dict(first_open_and_point_read_us=cost,
                 first_restore_us=restored if engine.profiles else None, before=footprint(h))
    rows = stats["before"]["rows"]
    require(rows["memory_turns"] == n and rows["memory_title_facts"] == n // 10, "restart count")
    if engine.manage:
        require(rows["memory_events"] == n // 2, "event count")
    raw = h.file.read_bytes()
    stats["visible_marker"] = canary.encode() in raw
    stats["sqlite_header"] = raw.startswith(b"SQLite format 3\x00")
    require(stats["visible_marker"] == stats["sqlite_header"] == (engine.mode != "vault"),
            "unexpected storage format")
    return h, stats


def warm(engine, h, n):
    state, rt, stub = engine.prepare(h, sample(h.slot, n - 4))
    replay, verify, lists, auth = [], [], [], []
    for _ in range(PROTOCOL["warm_repeats_per_profile"]):
        start = perf_counter_ns()
        result = engine.graph.memory_node(state, rt)
        replay.append(elapsed(start))
        hits = result["retrieved_memories"]
        require(stub.payload is None and hits[0].source_turn_id == turn_id(n - 9), "receipt replay")
        start = perf_counter_ns()
        engine.memory.verify_snapshot(h.database, state, hits)
        verify.append(elapsed(start))
        if engine.manage:
            start = perf_counter_ns()
            items = engine.manage.list_memories(h.database, h.uid)
            lists.append(elapsed(start))
            require(len(items) == n // 2, "management list")
        if engine.profiles:
            start = perf_counter_ns()
            restored = engine.profiles.restore_profile(h.file.parent, h.code)
            auth.append(elapsed(start))
            require(restored is not None, "reopen failed")
    return dict(replay_us=replay, verify_us=verify, manage_list_us=lists, restore_us=auth)


def work_proxy(engine, h, n):
    """Read-only diagnostics, separate from timings. One callback per ~100 SQLite VM steps."""
    work = {}
    with closing(h.connect()) as db:
        if not hasattr(db, "set_progress_handler"):
            return None
        ticks = 0

        def tick():
            nonlocal ticks
            ticks += 1
            return 0

        sql = next(s for s in engine.memory._extract.__code__.co_consts if isinstance(s, str)
                   and s.lstrip().startswith("SELECT") and "ORDER BY" in s)
        db.set_progress_handler(tick, 100)
        keys = list(db.execute(sql, (h.uid,)))
        work["known_keys"] = ticks
        work["returned_keys"] = len(keys)
        for offset in (4, 3, 2):
            turn = sample(h.slot, n - offset)
            state, _, _ = engine.prepare(h, turn)
            terms = turn.proposal["lookup_terms"]
            ticks = 0
            initial = engine.memory._recall(db, h.uid, state.turn_id, terms, turn.text)
            work[turn.kind + "_initial"] = ticks
            if engine.manage:
                ticks = 0
                engine.memory.timeline.enrich(db, state, terms, engine.memory.mentioned_titles(turn.text)[:5],
                                              initial, turn.day, "")
                work[turn.kind + "_enrich"] = ticks
        db.set_progress_handler(None, 0)
    return work


def journal(h, n):
    # A standalone rollback probe on a closed replica, never part of the timed workload.
    with closing(h.connect()) as db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("UPDATE memory_facts SET value='dummy' WHERE key='preferred_name'")
        file = Path(str(h.file) + "-journal")
        data = file.read_bytes() if file.exists() else b""
        db.rollback()
        old = marker(h.slot, n // 10)
        require(db.execute("SELECT value FROM memory_facts WHERE key='preferred_name'").fetchone()
                == (old,), "failed rollback")
    visible = old.encode() in data
    require(not visible or h.mode != "vault", "plaintext rollback marker")
    return dict(bytes=len(data), visible_marker=visible, rollback=True)


def try_replay(engine, h, n):
    state, rt, _ = engine.prepare(h, sample(h.slot, n - 4))
    try:
        engine.graph.memory_node(state, rt)
    except engine.graph.DataConflict:
        return True
    return False


def mutate(engine, h, n, edit):
    src = turn_id(n - 9)
    old = marker(h.slot, n // 10)
    old_token = old[2:].lower()
    state, rt, _ = engine.prepare(h, sample(h.slot, n - 4))
    old_hits = engine.graph.memory_node(state, rt)["retrieved_memories"]
    with closing(h.connect()) as db:
        old_id, event_on = db.execute(
            "SELECT id,event_on FROM memory_events WHERE user_id=? AND source_turn_id=?", (h.uid, src)
        ).fetchone()
        require(db.execute("SELECT count(*) FROM memory_topics WHERE event_id=? AND token=?",
                           (old_id, old_token)).fetchone() == (1,), "missing original posting")
    with h.lease():
        start = perf_counter_ns()
        if edit:
            revised = engine.manage.correct_memory(h.database, h.uid, src, "晴梧修订",
                                                   today=sample(h.slot, n + 1).day)
        else:
            removed = engine.manage.forget(h.database, h.uid, src)
            require(removed == 1, "expected one source deletion")
        wall = elapsed(start)
    after = footprint(h)
    expected = n // 2 if edit else n // 2 - 1
    require(after["rows"]["memory_events"] == expected and after["rows"]["memory_turns"] == 0
            and after["rows"]["retired_turns"] == n, "deletion propagation")
    with closing(h.connect()) as db:
        require(not db.execute("SELECT 1 FROM memory_topics WHERE event_id=?", (old_id,)).fetchone()
                or edit, "deleted event still has postings")
        require(not db.execute("SELECT 1 FROM memory_topics WHERE token=?",
                               (old_token,)).fetchone(), "old token retained")
        require(not db.execute("SELECT 1 FROM memory_events WHERE source_turn_id=?", (src,)).fetchone()
                and not db.execute("SELECT 1 FROM companion_all_facts WHERE source_turn_id=?",
                                   (src,)).fetchone(), "old source retained")
        if edit:
            row = db.execute("SELECT event_on,value FROM memory_events WHERE source_turn_id=?",
                             (revised,)).fetchone()
            require(row == (event_on, "晴梧修订"), "edit lost provenance")
    try:
        engine.memory.verify_snapshot(h.database, state, old_hits)
    except engine.graph.DataConflict:
        pass
    else:
        raise RuntimeError("stale snapshot accepted")
    require(try_replay(engine, h, n), "stale receipt accepted")
    h = engine.handle(h.file.parent, h.slot, code=h.code)
    fresh, ctx, _ = engine.prepare(h, sample(h.slot, n + 6))
    answers = engine.graph.memory_node(fresh, ctx)["retrieved_memories"]
    aliases = [f.value for f in answers if f.key == "preferred_name"]
    require(aliases == (["晴梧修订"] if edit else []), "stale alias after change")
    report = dict(change_us=wall, post_change=after, rejected_stale_snapshot=True,
                  rejected_stale_replay=True, fresh_recall_ok=True, old_token_absent=True,
                  visible_marker_after_change=old.encode() in h.file.read_bytes())
    if not edit:
        with h.lease():
            start = perf_counter_ns()
            count = engine.manage.forget(h.database, h.uid)
            report["clear_us"] = elapsed(start)
        require(count == expected, "bulk deletion count")
        h = engine.handle(h.file.parent, h.slot, code=h.code)
        report["post_clear"] = footprint(h)
        report["visible_marker_after_clear"] = old.encode() in h.file.read_bytes()
        rows = report["post_clear"]["rows"]
        require(rows["retired_turns"] == n + 1 and all(value == 0 for name, value in rows.items()
                if name not in ("retired_turns", "companion_controls")), "clear left records")
        require(not engine.manage.list_memories(h.database, h.uid), "cleared memories visible")
    return report


def corrupt_copy(h, directory):
    directory.mkdir()
    bad = directory / h.file.name
    copyfile(h.file, bad)
    with bad.open("r+b") as f:
        f.seek(4096 + 127)
        old = f.read(1)
        f.seek(-1, 1)
        f.write(bytes([old[0] ^ 1]))
    return bad


def failure_cases(engine, a, b):
    result = {}
    root = a.file.parent
    with closing(a.connect()) as db:
        require(not db.execute("SELECT 1 FROM memory_turns WHERE user_id=?", (b.uid,)).fetchone(),
                "foreign receipt")
    result["distinct_files_and_user_ids"] = a.uid != b.uid and a.file != b.file
    require(result["distinct_files_and_user_ids"], "profile overlap")
    if engine.manage:
        require(not engine.manage.list_memories(a.database, b.uid), "foreign list")
        result["foreign_list_empty"] = True
    if engine.profiles:
        wrong = a.code[:-1] + ("X" if a.code[-1] != "X" else "Y")
        require(engine.profiles.restore_profile(root, wrong) is None, "wrong code accepted")
        result["rejected_unknown_code"] = True
    if a.mode == "vault":
        vault = import_module("profile_vault")
        with a.lease(), b.lease():
            try:
                with a.database.lease(timeout=0):
                    raise RuntimeError("same vault concurrent lease")
            except vault.ProfileBusy:
                result["same_blocked_other_allowed"] = True
        with a.lease():
            result["lease_released"] = True
        swapped = root / "swap"
        swapped.mkdir()
        copyfile(b.file, swapped / a.file.name)
        require(engine.profiles.restore_profile(swapped, a.code) is None, "swapped file accepted")
        result["rejected_swapped_file"] = True
        bad = corrupt_copy(a, root / "damage")
        digest = sha256(bad.read_bytes()).digest()
        require(engine.profiles.restore_profile(bad.parent, a.code) is None and
                sha256(bad.read_bytes()).digest() == digest, "corruption handling failed")
        result["corrupt_file_rejected_unchanged"] = True
    return result


def inspect(engine, base, n, codes):
    root = base / str(n)
    handles, reports = {}, {}
    for slot in PROTOCOL["profiles"]:
        handles[slot], reports[slot] = inspect_restart(engine, root, slot, codes[slot], n)
    for slot, h in handles.items():
        reports[slot].update(warm=warm(engine, h, n), vm_ticks=work_proxy(engine, h, n),
                             journal=journal(h, n))
    a, b = handles["a"], handles["b"]
    controls = failure_cases(engine, a, b)
    if engine.manage:
        old_digest = sha256(b.file.read_bytes()).digest()
        reports["a"]["delete"] = mutate(engine, a, n, False)
        require(sha256(b.file.read_bytes()).digest() == old_digest, "peer changed")
        controls["peer_unchanged_after_clear"] = True
        if hasattr(engine.manage, "correct_memory"):
            reports["b"]["edit"] = mutate(engine, b, n, True)
    return dict(files=reports, controls=controls)


def migrate(engine, base, n, codes):
    root = base / str(n)
    tests = []
    for slot in PROTOCOL["profiles"]:
        code = codes[slot]
        require(engine.profiles.restore_profile(root, code) is None, "silent legacy migration")
        staged = engine.profiles._profile(root, code)
        source = staged.legacy
        old = sha256(source.read_bytes()).digest()
        start = perf_counter_ns()
        h = engine.handle(root, slot, code=code, migrate=True)
        cost = elapsed(start)
        after = footprint(h)
        require(after["rows"]["memory_events"] == n // 2 and after["rows"]["memory_turns"] == n,
                "migration missing rows")
        require(marker(slot, n // 10).encode() not in h.file.read_bytes(), "plaintext migration")
        with closing(h.connect()) as db:
            require(db.execute("SELECT value FROM memory_facts WHERE key='preferred_name'").fetchone()
                    == (marker(slot, n // 10),), "incorrect migrated content")
        bad = corrupt_copy(h, root / ("legacy-damage-" + slot))
        copyfile(source, bad.parent / source.name)
        require(engine.profiles.restore_profile(bad.parent, code, migrate_plaintext=True) is None,
                "fallback to plaintext after damage")
        require(sha256(source.read_bytes()).digest() == old, "legacy source changed")
        tests.append(dict(migration_us=cost, ciphertext_bytes=after["db_bytes"], source_bytes=source.stat().st_size,
                          intact_source=True, valid_content=True, no_fallback=True, explicit_consent=True))
    return tests
