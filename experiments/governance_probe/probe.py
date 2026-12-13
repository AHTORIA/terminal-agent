"""R22 synthetic lifecycle probe. Run as a fresh process with -I -B -X utf8.

This script installs irreversible process-local test doubles and audit hooks.
No environment configuration, existing database, or model service is needed.
The only output on success is a deterministic JSON observation report.
"""
from __future__ import annotations

import hashlib
import argparse
import json
import os
import re
import sys
import tempfile
from contextlib import closing, contextmanager
from datetime import date
from importlib import import_module
from pathlib import Path
from types import ModuleType, SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
DAY = date(2026, 6, 13)
FIRST = "我住在青萝巷"
NEXT = "我住在白舟里"
UID = "synthetic-user"
PLAN = dict(intent="交流", tone="自然", steps=["回应"],
            personal_fact_query=False, care_scope="skip")
ROWS = []


def source_hashes():
    paths = ["app.py", "profile_vault.py", "web_profiles.py"]
    paths += ["examples/emotional-companion/core/" + name + ".py" for name in (
        "management", "memory", "storage", "timeline", "graph", "support", "purpose")]
    return {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in paths}


def check(condition, name):
    if not condition:
        raise AssertionError(name)


def observe(name, status, **data):
    check(status in ("control", "gap", "extension", "resolved"), "status")
    check(name not in {r["case"] for r in ROWS}, name)
    check(all(type(v) in (int, bool) for v in data.values()), "only aggregate observations")
    ROWS.append(dict(case=name, status=status, **data))


class State(dict):
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(key) from None

    __setattr__ = dict.__setitem__


class Rerun(BaseException):
    pass


def rerun():
    raise Rerun()


@contextmanager
def isolated(*, fake_streamlit=True):
    check(sys.flags.isolated and sys.dont_write_bytecode, "run with -I -B")
    # Keep OS DLL lookup operational, drop model, tracing and app configuration.
    keep = {k: os.environ[k] for k in ("SystemRoot", "WINDIR") if k in os.environ}
    os.environ.clear()
    os.environ.update(keep)
    old = Path.cwd()
    # Use a test-owned directory so all database paths are local and disposable.
    with tempfile.TemporaryDirectory(prefix="r22-", dir=Path(__file__).resolve().parent) as folder:
        base = Path(folder).resolve()
        tempfile.tempdir = str(base)
        os.chdir(base)
        for k in ("HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "TEMP", "TMP"):
            os.environ[k] = str(base)

        def audit(event, args):
            if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto",
                         "subprocess.Popen", "os.system"}:
                raise RuntimeError("external I/O disabled")
            if event in ("sqlite3.connect", "sqlcipher3.connect"):
                target = os.fsdecode(args[0])
                if target == ":memory:" or re.fullmatch(
                    r"file:echo-[a-f0-9]{48}\?mode=memory&cache=shared", target
                ):
                    return
                check(Path(target).resolve().is_relative_to(base), "non-fixture DB")
            if event == "open" and isinstance(args[0], (str, bytes)):
                opened = Path(os.fsdecode(args[0]))
                if opened.name.casefold() in {".env", "secrets.toml"}:
                    check(opened.resolve().is_relative_to(base), "non-fixture configuration")

        sys.addaudithook(audit)
        sys.path.insert(0, str(ROOT))
        fake = ModuleType("streamlit")
        fake.cache_resource = fake.cache_data = lambda **kwargs: lambda f: f
        fake.rerun = rerun
        errors = ModuleType("streamlit.errors")
        errors.StreamlitSecretNotFoundError = type("SecretError", (Exception,), {})
        if fake_streamlit:
            sys.modules.update({"streamlit": fake, "streamlit.errors": errors})
        try:
            yield base
        finally:
            os.chdir(old)
            tempfile.tempdir = None


class Offline:
    """Supply only declared synthetic facts. Record content in memory, never print it."""

    def __init__(self, text=None, key="home", *, interleave=None, interrupt=False, draft="我在听。"):
        self.facts = [] if text is None else [dict(key=key, value=text)]
        self.interleave = interleave
        self.interrupt = interrupt
        self.draft = draft
        self.log = []

    def with_structured_output(self, schema):
        def invoke(messages):
            name = schema.__name__
            self.log.append((name, messages[-1].content))
            if name == "ResponsePlan":
                return PLAN
            if name == "MemoryProposal":
                if self.interleave:
                    callback, self.interleave = self.interleave, None
                    callback()
                return dict(facts=self.facts, lookup_terms=["住在"])
            if name == "TaskScope":
                return dict(standalone=False)
            if name == "DraftAssessment":
                return dict(Fact_Accuracy=10, base_score=100, fact_claims=[],
                            comments="通过", max_characters=None)
            raise AssertionError("unplanned schema " + name)
        return SimpleNamespace(invoke=invoke)

    def invoke(self, messages):
        self.log.append(("writer", messages[-1].content))
        if self.interrupt:
            raise ConnectionError("synthetic interruption at draft stage")
        return AIMessage(content=self.draft)


def turn(tid, text, uid=UID):
    return schema.AgentState(user_id=uid, turn_id=tid, user_input=text,
                             plan=schema.ResponsePlan(**PLAN))


def process(db, tid, text, model=None, uid=UID, day=DAY):
    return memory.process_memory_turn(turn(tid, text, uid), model or Offline(text), db, day)


def current(db, uid=UID):
    return {r["value"] for r in manage.list_memories(db, uid) if r["status"] == "current"}


def conflict(callback):
    try:
        callback()
    except schema.DataConflict:
        return True
    return False


def core_cases(base):
    db = base / "history.db"
    first = process(db, "a", FIRST)
    rev = manage.get_revision(db, UID)
    check(process(db, "a", FIRST) == first, "stable replay")
    process(db, "b", NEXT)
    check(current(db) == {NEXT}, "sequential same-day update")
    unchanged = rev == manage.get_revision(db, UID)
    try:
        replay = process(db, "a", FIRST)
    except schema.DataConflict:
        stale = False
        rejected = True
    else:
        rows = replay["extracted_memories"]
        stale = any(r.value == FIRST and not r.historical for r in rows)
        rejected = conflict(lambda: memory.verify_snapshot(db, turn("a", FIRST), rows))
    check(not stale or rejected, "stale snapshot must be rejected by review")
    observe("same_day_receipt", "gap" if stale else "resolved",
            revision_unchanged=unchanged, stale_current_accepted_by_memory=stale,
            conflict_before_or_during_review=rejected)

    db = base / "overlap.db"
    serial = []

    def later():
        serial.append("first-started")
        process(db, "later", NEXT)
        check(current(db) == {NEXT}, "interleaved write")
        serial.append("later-committed")

    failed = conflict(lambda: process(db, "earlier", FIRST, Offline(FIRST, interleave=later)))
    check(serial == ["first-started", "later-committed"], "forced schedule")
    old_won = current(db) == {FIRST}
    check(old_won or current(db) == {NEXT}, "single active row")
    observe("overlap_same_day_core", "gap" if old_won else "resolved",
            earlier_proposal_rejected=failed, earlier_replaced_later=old_won)


def lifecycle_cases(base):
    db = base / "consent.db"
    check(manage.care_enabled(db, UID) and not db.exists(), "implicit care default")
    wording = "以后我难过时请先听我说"
    process(db, "preference", wording, Offline(wording, "support_preference"))
    shown = manage.list_memories(db, UID)
    check(len(shown) == 1 and shown[0]["kind"] == "support"
          and shown[0]["source_turn_id"] == "preference", "inspect explicit preference")
    manage.set_care_enabled(db, UID, False)

    def response(tid, text="我今天有点难过。"):
        update = process(db, tid, text, Offline())
        state = turn(tid, text)
        state.retrieved_memories = update["retrieved_memories"]
        return support.mode(state)

    active = response("mood") == "listen"
    direct = response("pause", "我想暂停一下。") == "pause"
    check(active and direct and not manage.care_enabled(db, UID), "scope of care")
    manage.forget(db, UID, "preference")
    gone = response("after") == "reflect"
    check(gone and not manage.care_enabled(db, UID), "forget preference")
    observe("explicit_support", "control", care_default_on=True, visible_source=True,
            listen_with_care_off=active, direct_pause_wins=direct, forget_removes_listen=gone)

    for label, target in (("identical", "support_preference"), ("distinct", "support")):
        db = base / (label + ".db")
        new = "以后我难过时请先问我需不需要陪伴"
        process(db, "older", wording, Offline(wording, "support_preference"))
        process(db, "later", new, Offline(new, target))
        check(response("mood") == "ask", "newer directive")
        n_live = len(current(db))
        check(manage.forget(db, UID, "later") == 1, "delete newer directive")
        old_active = response("after") == "listen"
        check(not any(r["source_turn_id"] == "later" for r in manage.list_memories(db, UID)),
              "deleted directive physically absent")
        observe("support_keys_" + label, "gap" if old_active else (
            "control" if label == "identical" else "resolved"),
            live_before=n_live, older_behavior_resumed=old_active, deleted_source_present=False)


    db = base / "retire.db"
    process(db, "a", FIRST)
    process(db, "b", NEXT)
    process(db, "a", FIRST, uid="other")
    check(manage.forget(db, UID, "b") == 1, "delete latest")
    remaining = manage.list_memories(db, UID)
    check(not current(db) and len(remaining) == 1 and remaining[0]["status"] == "history",
          "do not promote old fact")
    denied = sum(conflict(lambda: process(db, tid, text))
                 for tid, text in (("a", FIRST), ("b", NEXT)))
    check(denied == 2, "stale id rejected on source deletion")
    manage.forget(db, UID)
    with closing(storage.connect(db)) as con:
        lingering = sum(con.execute(f"SELECT count(*) FROM {table} WHERE user_id=?",
                                    (UID,)).fetchone()[0]
                        for table in ("memory_events", "memory_topics", "memory_facts",
                                      "memory_title_facts", "memory_turns", "companion_tasks",
                                      "companion_care_days", "companion_tools"))
    check(lingering == 0 and current(db, "other") == {FIRST}, "full erase isolated")
    observe("delete_source_and_clear", "control", history_promoted=False, denied_retries=denied,
            content_rows_after_clear=lingering, other_user_preserved=True)

    db = base / "edit.db"
    process(db, "initial", FIRST)
    dep = process(db, "dep", "再聊聊我住的地方。", Offline())
    check(any(r.value == FIRST for r in dep["retrieved_memories"]), "dependent receipt")
    new_id = manage.correct_memory(db, UID, "initial", NEXT, today=DAY)
    check(current(db) == {NEXT} and new_id != "initial", "edited provenance")
    illegal = sum((conflict(lambda: process(db, "initial", FIRST)),
                   conflict(lambda: process(db, "dep", "再聊聊我住的地方。", Offline()))))
    check(illegal == 2, "dependent retired")
    observe("edit_changes_source_and_retires_receipts", "control",
            source_changed=True, denied_retries=illegal)

    for action in ("delete", "edit", "toggle"):
        db = base / (action + ".db")
        process(db, "seed", FIRST)

        def mutation():
            if action == "delete":
                manage.forget(db, UID)
            elif action == "edit":
                manage.correct_memory(db, UID, "seed", NEXT, today=DAY)
            else:
                manage.set_care_enabled(db, UID, False)

        old = "我住在浮云街"
        failed = conflict(lambda: process(db, "flight", old, Offline(old, interleave=mutation)))
        expected = {"delete": set(), "edit": {NEXT}, "toggle": {FIRST}}[action]
        check(failed and current(db) == expected, "revision guard " + action)
        observe("mid_extraction_" + action, "control", stale_commit_rejected=True)
        if action == "delete":
            rejected = conflict(lambda: process(db, "flight", old))
            returned = current(db) == {old}
            observe("retry_uncommitted_id_after_clear_core", "gap" if returned else "resolved",
                    retry_rejected=rejected, older_text_reinserted=returned)

    db = base / "extension.db"
    process(db, "basis", FIRST)
    before = app.source_snapshot(manage.list_memories(db, UID))
    with closing(storage.connect(db)) as con, con:
        # Counterfactual. This is deliberately a new fixture table with no lifecycle hooks.
        con.execute("CREATE TABLE probe_advice(user_id TEXT,source_turn_id TEXT,action INTEGER)")
        con.execute("INSERT INTO probe_advice VALUES (?,?,?)", (UID, "basis", 0))
    hidden = app.source_snapshot(manage.list_memories(db, UID)) == before
    survivors = []
    for source in ("basis", None):
        manage.forget(db, UID, source)
        with closing(storage.connect(db)) as con:
            survivors.append(con.execute("SELECT count(*) FROM probe_advice").fetchone()[0])
    observe("unregistered_table_demo", "extension", hidden_from_snapshot=hidden,
            after_source_delete=survivors[0], after_clear=survivors[1])



def skip_rerun(callback):
    try:
        callback()
    except Rerun:
        return
    raise AssertionError("expected UI rerun")


def switch(session, profile):
    app.st.session_state = session
    skip_rerun(lambda: app.switch_profile(profile))


@contextmanager
def session(profile=None):
    state = app.st.session_state = State()
    app.initialize()
    if profile:
        switch(state, profile)
    try:
        yield state
    finally:
        if t := state.get("transient"):
            t.close()
        if state.storage:
            state.storage.cleanup()


def send(state, text, model, paused=False):
    # Mirror the lease and revision order of main() for an ordinary submit/retry.
    app.st.session_state = state
    app.web_model = lambda config: model
    response = SimpleNamespace(caption=lambda text: None)

    def submit():
        with app.profile_lease():
            app.check_revision()
            app.answer_turn(text, not text, paused, False, {}, None, None, response, False)
    skip_rerun(submit)


def paired_profiles(root):
    # Credential never leaves this function. Restoration opens a separate handle.
    a, temporary = profiles.create_profile(root)
    b = profiles.restore_profile(root, temporary)
    check(b is not None and a.user_id == b.user_id, "restore fixture")
    return a, b


def interrupt_before_commit():
    raise ConnectionError("synthetic interruption during extraction")


def web_cases(base):
    config = {"ECHO_PROFILES": "1", "ECHO_PROFILE_DIR": str(base)}
    root = profiles.profile_root(config)
    check(root.parent == base and profiles.profile_root({"ECHO_PROFILES": "0"}) is None,
          "only synthetic profile roots")
    app.settings = lambda keys: config
    app.bubble = app.terminal = app.publish = lambda *args, **kwargs: None
    app.player_reply = lambda *args, **kwargs: None
    check(app.cipher is not None, "web probes require SQLCipher")

    a, b = paired_profiles(root)
    with a.database.lease():
        try:
            with b.database.lease(timeout=0):
                raise AssertionError("overlap accepted")
        except app.ProfileBusy:
            pass
    with b.database.lease(timeout=0):
        pass
    observe("vault_lease", "control", busy_while_held=True, reacquired_after_release=True)
    with session(a) as left, session(b) as right:
        failing = Offline(FIRST, interrupt=True)
        send(left, FIRST, failing)
        check(left.pending and left.failure and current(a.database, a.user_id) == {FIRST},
              "receipt survives interrupted draft")
        send(right, NEXT, Offline(NEXT))
        check(not right.failure and current(a.database, a.user_id) == {NEXT}, "ordinary change")
        replay = Offline(FIRST)
        send(left, "", replay)
        stale = any(r["value"] == FIRST and not r["historical"]
                    for stage, payload in replay.log if stage == "writer"
                    for r in json.loads(payload)["extracted_memories"])
        fallback = bool(left.history and left.history[-1].content == app.SAFE_REPLY)
        check(current(a.database, a.user_id) == {NEXT}, "receipt cannot overwrite")
        check(not stale or fallback, "stale evidence must not pass reviewer")
        observe("retry_after_draft_failure_two_tabs", "gap" if stale else "resolved",
                stale_at_writer=stale, safe_reply=fallback, newer_preserved=True)

    a, b = paired_profiles(root)
    with session(a) as left, session(b) as right:
        failing = Offline(FIRST, interleave=interrupt_before_commit)
        send(left, FIRST, failing)
        check(left.failure and left.pending and not current(a.database, a.user_id),
              "failed proposal has not written")
        check(any(t == "MemoryProposal" for t, _ in failing.log), "extraction reached")
        send(right, NEXT, Offline(NEXT))
        check(not right.failure and current(a.database, a.user_id) == {NEXT}, "newer write")
        retry = Offline(FIRST)
        send(left, "", retry)
        stale = current(a.database, a.user_id) == {FIRST}
        approved = bool(left.history and left.history[-1].content == "我在听。")
        observe("retry_after_proposal_failure_two_tabs", "gap" if stale else "resolved",
                stale_replaced_newer=stale, draft_published=approved,
                writer_ran=any(t == "writer" for t, _ in retry.log))


    a, b = paired_profiles(root)
    with session(a) as left, session(b) as right:
        old = "以后我难过时请先听我说"
        new = "以后我难过时请先问我需不需要陪伴"
        with a.database.lease():
            process(a.database, "old", old, Offline(old, "support_preference"), a.user_id,
                    day=date.today())
        failing = Offline(interrupt=True)
        send(left, "我今天有点难过。", failing)
        check(left.pending and any(t == "writer" for t, _ in failing.log), "staged mood retry")
        send(right, new, Offline(new, "support_preference", draft="你现在需要我陪着你吗？"))
        check(not right.failure and current(a.database, a.user_id) == {new}, "new preference")
        replay = Offline()
        send(left, "", replay)
        old_style = any(support.GUIDE["listen"] in payload or old in payload
                        for tag, payload in replay.log if tag == "writer")
        fallback = bool(left.history and left.history[-1].content == app.SAFE_REPLY)
        check(not old_style or fallback, "stale support review")
        observe("retry_after_support_change", "gap" if old_style else "resolved",
                stale_support_in_writer_payload=old_style, safe_reply=fallback)



def web_controls(base):
    root = profiles.profile_root({"ECHO_PROFILE_DIR": str(base)})
    a, b = paired_profiles(root)
    with session(a) as left, session(b) as right:
        send(left, FIRST, Offline(FIRST))
        snapshot = app.source_snapshot(manage.list_memories(a.database, a.user_id))
        epoch = left.scope_epoch
        send(right, NEXT, Offline(NEXT))
        app.st.session_state = left
        app.change_memory(epoch, snapshot)
        check(current(a.database, a.user_id) == {NEXT}
              and left.scope_epoch != epoch, "changed snapshot blocks old clear")
        observe("changed_snapshot_blocks_clear", "control", newer_preserved=True)
        send(left, "我住在雨巷", Offline("我住在雨巷", interleave=interrupt_before_commit))
        check(left.failure and left.pending, "uncommitted pending")
        app.st.session_state = right
        app.change_memory(right.scope_epoch, app.source_snapshot(
            manage.list_memories(b.database, b.user_id)))
        check(not manage.list_memories(a.database, a.user_id), "live callback cleared")
        denied = Offline("我住在雨巷")
        send(left, "", denied)
        check(not denied.log and not left.history and not left.pending
              and not manage.list_memories(a.database, a.user_id), "UI cancels stale retry")
        observe("cross_tab_clear_drops_pending", "control", pending_discarded=True,
                subsequent_model_calls=len(denied.log), source_rows=0)

    a, b = paired_profiles(root)
    with session(a) as state:
        send(state, FIRST, Offline(FIRST))
        check(current(a.database, a.user_id) == {FIRST}, "baseline profile write")

        def tables():
            with closing(storage.connect(b.database)) as con:
                names = [r[0] for r in con.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
                # Compare logical rows locally. No raw values are emitted.
                return {t: con.execute(f'SELECT * FROM "{t}"').fetchall() for t in names}

        before = tables()
        private = "我住在月牙岛"
        fail = Offline(private, interrupt=True)
        send(state, private, fail, paused=True)
        check(state.pending and state.pending_private and state.failure
              and state.pending.user_id != state.visitor and not state.pending.chat_history
              and tables() == before, "private failed attempt")
        retry = Offline(private)
        send(state, "", retry)
        check(not state.pending and state.private_messages == {2, 3}
              and state.history[2].content == private and tables() == before, "private retry")
        explicit = Offline("我住在杉木里")
        send(state, "这次不要记，我住在杉木里。", explicit)
        check(state.private_messages == {2, 3, 4, 5} and tables() == before,
              "natural language private turn")
        check(not any(FIRST in payload for m in (fail, retry, explicit) for _, payload in m.log),
              "profile text excluded from isolated calls")
        public = Offline()
        send(state, "再聊一会儿吧。", public)
        check(not state.failure and not any(
            private in s or "杉木里" in s for _, s in public.log), "private history excluded")
        observe("pause_private_retry", "control", profile_tables_identical=True,
                private_messages_in_session=len(state.private_messages),
                private_text_in_later_payload=False, public_text_in_private_payload=False)

    a, b = paired_profiles(root)
    other, _ = paired_profiles(root)
    with session() as guest:
        send(guest, FIRST, Offline(FIRST))
        transient = app.memory_path()
        check(current(transient, guest.visitor) == {FIRST}, "guest learns in memory")
        app.new_chat()
        check(not guest.history and current(app.memory_path(), guest.visitor) == {FIRST},
              "guest new_chat keeps same connection")
        switch(guest, a)
        check(not transient.is_file() and not manage.list_memories(a.database, a.user_id),
              "guest not promoted")
        send(guest, NEXT, Offline(NEXT))
        epoch = guest.scope_epoch
        guest.reference_lines = ("fixture",)
        send(guest, FIRST, Offline(FIRST, interrupt=True), paused=True)
        check(guest.pending and guest.pending_private, "pending private before switch")
        switch(guest, other)
        check(not any((guest.pending, guest.pending_private, guest.history, guest.private_messages,
                       guest.reference_lines, guest.failure, guest.events)), "switch clears")
        second = Offline(FIRST)
        send(guest, FIRST, second)
        check(not any(NEXT in payload for _, payload in second.log), "account isolation")
        # Even a newly matching empty-context selection cannot cross an old epoch.
        app.change_memory(epoch, app.source_snapshot(
            manage.list_memories(other.database, other.user_id)))
        check(current(other.database, other.user_id) == {FIRST}
              and current(b.database, b.user_id) == {NEXT}, "old epoch cannot clear other user")
        switch(guest, None)
        check(not manage.list_memories(app.memory_path(), guest.visitor), "fresh guest")
        observe("guest_two_accounts_and_logout", "control", guest_same_session_survives=True,
                guest_promoted=False, pending_crosses_user=False,
                previous_account_in_writer=False, stale_epoch_mutated=False,
                fresh_guest_empty=True)



def main():
    global app, schema, memory, support, manage, storage, profiles, AIMessage
    args = argparse.ArgumentParser(description=__doc__)
    group = args.add_mutually_exclusive_group()
    group.add_argument("--verify-baseline", action="store_true",
                       help="Check observed aggregate outcomes against baseline.json.")
    group.add_argument("--require-fixed", action="store_true",
                       help="Fail if any gap is still observable. Excludes the fixture-only extension.")
    opts = args.parse_args()
    initial = source_hashes()
    with isolated() as base:
        app = import_module("app")
        schema = app.schema
        manage = app.management
        memory = import_module(app.PACKAGE + ".memory")
        storage = import_module(app.PACKAGE + ".storage")
        support = import_module(app.PACKAGE + ".support")
        profiles = import_module("web_profiles")
        AIMessage = import_module("langchain_core.messages").AIMessage
        core_cases(base)
        lifecycle_cases(base)
        web_cases(base)
        web_controls(base)
    check(initial == source_hashes(), "source changed during probe, repeat on a stable tree")
    report = dict(source_sha256=initial, python=sys.version.split()[0], cases=ROWS)
    print(json.dumps(report, indent=2, ensure_ascii=True))
    if opts.verify_baseline:
        baseline = json.loads(Path(__file__).with_name("baseline.json").read_text(encoding="utf-8"))
        if ROWS != baseline["cases"]:
            raise SystemExit("Aggregate observations changed. Inspect current JSON.")
    if opts.require_fixed:
        pending = [r["case"] for r in ROWS if r["status"] == "gap"]
        if pending:
            raise SystemExit("Unresolved probe cases: " + ", ".join(pending))


if __name__ == "__main__":
    main()
