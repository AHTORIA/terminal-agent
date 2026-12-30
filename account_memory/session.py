"""Bridge one verified login to one disposable graph workspace on each Streamlit rerun."""
from __future__ import annotations

from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
import sqlite3

import httpx
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from . import profile
from .identity import AccessError, SignedOut, Stale, authorize
from .store import D1, SQLite, Store, tls_context


class ReviewRequired(RuntimeError):
    """A model proposal cannot replace an explicitly retained fact."""


class UnsupportedProposal(ReviewRequired):
    """A proposed local memory would exceed the closed account schema."""


def active() -> bool:
    return "resume_record" in st.session_state


def _path() -> Path:
    return Path(st.session_state.storage.name) / "memory.sqlite3"


def reset() -> None:
    # Clear all retry, player, widget, reference, form and graph state together.
    # No partial list of private fields to maintain as the app evolves.
    s = st.session_state
    work = s.get("storage")
    s.clear()
    if work is not None:
        work.cleanup()


def mark(*, clear=False) -> None:
    # Widget callbacks execute before the script and may be from a stale tab.
    # They can edit only their private workspace. No remote I/O until enter().
    if active():
        if clear:
            st.session_state.clear_resume_recent = True
        st.session_state.resume_dirty = True


def _connect(exits: ExitStack):
    try:
        config = st.secrets.get("account_memory", {})
    except StreamlitSecretNotFoundError:
        config = {}
    if config.get("enabled") is not True:
        return Session(False)
    identity = authorize(st.user, config["issuer"], st.secrets["auth"]["client_id"])
    if identity is None:
        return Session(True)
    if config["backend"] == "d1":
        db = exits.enter_context(closing(D1(config)))
    elif config["backend"] == "sqlite":
        db = SQLite(config["database_path"])
    else:
        raise AccessError()
    return Session(True, Store(identity, db, config["encryption_key"]))


@contextmanager
def enter():
    # Bound the D1 connection pool to this script run, including reruns/stops.
    with ExitStack() as exits:
        try:
            session = _connect(exits)
            session.prepare()
        except AccessError:
            raise
        except (KeyError, ValueError, TypeError, AttributeError, ImportError, OSError, sqlite3.Error):
            raise AccessError() from None
        yield session


@dataclass(repr=False)
class Session:
    """Script-local only. Never put a client, cipher, provider token or claims in session state."""
    enabled: bool
    store: Store | None = None
    revision: str | None = None

    def prepare(self) -> None:
        s = st.session_state
        binding = (self.enabled, self.store.identity.ticket if self.store else None)
        if s.get("account_binding", binding) != binding:
            reset()
            st.rerun()
        s.account_binding = binding
        if self.store is None:
            return
        if "account_revision" in s:
            self.revision = s.account_revision
            self.check()
            if s.pop("resume_dirty", False):
                self.flush()
            return
        saved = self.store.load()
        if saved is None:
            s.account_revision = None
            return
        day = profile.today()
        record = profile.Record.model_validate_json(saved.data)
        if "format" not in record.model_fields_set:
            raise AccessError()
        live = record.pruned(day)
        self.revision = saved.revision
        if live != record:
            self.revision = self.store.save(self.revision, live.pack())
        live.restore(_path(), s.visitor)
        s.resume_record = live
        s.account_revision = self.revision
        s.history = live.transcript()
        s.sending_paused, s.current_only, s.address_wait = live.paused, live.single, live.waiting

    def check(self) -> None:
        if self.store:
            self.store.check(self.revision)
            if self.revision is not None:
                s = st.session_state
                if not active() or s.resume_record.pruned(profile.today()) != s.resume_record:
                    raise Stale()

    def flush(self, *, from_chat=False, recent: tuple[profile.Pair, ...] | None = None) -> None:
        if not self.store or not self.revision or not active():
            raise AccessError()
        s = st.session_state
        try:
            old = s.resume_record
            if s.pop("clear_resume_recent", False):
                recent = ()
            try:
                new = profile.capture(_path(), s.visitor, s, profile.today(), recent=recent)
            except ValueError:
                if from_chat:
                    raise UnsupportedProposal() from None
                raise
            s.pop("retention_choice", None)
            if from_chat:
                # A real quote may refer to a friend. Neither a misattributed
                # new value nor an omitted session-only one can retire a fact
                # the user confirmed. Explicit name changes have their own guard.
                retained = new.index()
                if any(f.confirmed and f.key != "preferred_name" and f.pair not in retained
                       for f in old.facts):
                    raise ReviewRequired()
            if profile.changed_facts(old, new):
                # An edit can leave indirect references in either side of the
                # exchange. The corrected fact, not that exchange, survives.
                new = new.model_copy(update={"recent": ()})
            if new == old:
                self.check()
                return
            self.revision = self.store.save(self.revision, new.pack())
            s.account_revision, s.resume_record = self.revision, new
        except (ValueError, OSError, sqlite3.Error):
            raise AccessError() from None

    def complete(self, turn, reply, *, ordinary: bool, used: set[tuple[str, str]]) -> None:
        s = st.session_state
        # Stage in a local variable. A denied turn must not linger in the
        # session and hitch a ride on the next approved sync.
        recent = None
        if ordinary and not s.resume_record.confirmed_only:
            oldest = min((f.day for f in s.resume_record.facts if not f.confirmed and f.pair in used), default=None)
            recent = profile.append_pair(s.resume_record.recent, profile.today(), turn.user_input, reply,
                                         supported_since=oldest)
        self.flush(from_chat=True, recent=recent)

    @contextmanager
    def model(self, prepared):
        """An OpenAI SDK retry must also recheck authorization at transport time."""
        if self.store is None:
            yield prepared.client
            return
        self.check()
        # No session_state in hooks. They may run on a LangGraph worker thread.
        store, revision = self.store, self.revision
        record = st.session_state.get("resume_record")
        blocked = []

        def guard(_request):
            try:
                if blocked or (record and record.pruned(profile.today()) != record):
                    raise Stale()
                store.check(revision)
            except AccessError as error:
                blocked.append(error)
                raise

        with httpx.Client(trust_env=False, follow_redirects=False, verify=tls_context(),
                          event_hooks={"request": [guard]}) as http:
            try:
                yield prepared.backend(**dict(prepared.options, http_client=http))
            finally:
                # SDKs often wrap transport errors in connection errors.
                if blocked:
                    raise blocked[0] from None
                self.check()


@contextmanager
def reviewed_turn():
    """Graph memory commits before the critic. A failed draft must not leak into a later save."""
    if not active() or st.session_state.get("current_only"):
        yield lambda: None
        return
    path = _path()
    # Observation.finish can advance unrelated pairs to a new history version.
    # A rejected account update must roll that back alongside the database.
    versions = [(m, m.name_version) for m in st.session_state.history]
    approved = False

    def accept():
        nonlocal approved
        approved = True

    if not path.is_file():
        raise AccessError()
    with closing(sqlite3.connect(":memory:")) as before:
        with closing(sqlite3.connect(path)) as db:
            db.backup(before)
        try:
            yield accept
        finally:
            if not approved:
                for message, version in versions:
                    message.name_version = version
                try:
                    with closing(sqlite3.connect(path)) as db:
                        before.backup(db)
                except (OSError, sqlite3.Error):
                    raise AccessError() from None
