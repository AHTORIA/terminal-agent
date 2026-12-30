"""Closed, versioned projection of a reviewed, personal workspace. No raw SQLite or session dumps."""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from importlib import import_module
import json
from pathlib import Path
import re
import sqlite3
import unicodedata
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

_PACKAGE = "examples.emotional-companion.core"
facts = import_module(f"{_PACKAGE}.fact_control")
names = import_module(f"{_PACKAGE}.name_control")
memory = import_module(f"{_PACKAGE}.memory")
schema = import_module(f"{_PACKAGE}.schema")

_RESERVED = {
    "play_music", "set_reminder", "memory_turns", "companion_tools", "companion_tasks",
    "foreground_reminders", "tool_receipts", "system", "developer", "assistant", "role",
    "user_id", "turn_id", "source_turn_id", "api_key", "password", "token", "secret", "access_token",
}


def today() -> date:
    # Use one product calendar across clients and machines, including UTC hosts.
    return datetime.now(timezone(timedelta(hours=8))).date()


def _title(key: str, value: str) -> str:
    if (key in _RESERVED or key.startswith("upcoming_task_") or value.strip() != value
            or not 1 <= len(value) <= 512 or len(value.splitlines()) != 1
            or any(unicodedata.category(ch).startswith("C") for ch in value)):
        raise ValueError("Unsupported record")
    memory.ExtractedFact(key=key, value=value)
    if key == "preferred_name":
        names.validate(value)
    title = memory._title_owner(key, value)
    if title and memory.mentioned_titles(value) != [title]:
        raise ValueError("Ambiguous title")
    return title


MAX_PAIRS = 4
DAYS = 14
PAIR_LIMIT = 3550
MAX_FACTS = 128


class Pair(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    day: date
    user: str = Field(min_length=1, max_length=4096)
    assistant: str = Field(min_length=1, max_length=4096)
    # A reply may paraphrase a retrieved, unconfirmed value. Do not retain
    # that pair past its oldest such source. Never persist source identifiers.
    supported_since: date | None = None

    def fits(self, today: date):
        return (0 <= (today - self.day).days < DAYS
                and (self.supported_since is None or 0 <= (today - self.supported_since).days < DAYS)
                and len(json.dumps([self.user, self.assistant], ensure_ascii=False).encode()) <= PAIR_LIMIT)

    def messages(self):
        link = uuid4().hex
        return [schema.ChatMessage(role=role, content=getattr(self, role), memory_id=link,
                                   prior_day=self.day.isoformat(), from_handoff=True) for role in ("user", "assistant")]


class SavedFact(BaseModel):
    """Automatic observations expire. Confirmation applies to this value, never to a whole key."""
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    key: str
    value: str
    day: date
    confirmed: bool

    def live(self, today):
        return self.confirmed or 0 <= (today - self.day).days < DAYS

    @property
    def pair(self):
        return self.key, self.value


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    format: str = Field(default="echo-account-v1", pattern="^echo-account-v1$")
    facts: tuple[SavedFact, ...] = Field(default=(), max_length=MAX_FACTS)
    recent: tuple[Pair, ...] = Field(default=(), max_length=MAX_PAIRS)
    confirmed_only: bool = False
    paused: bool = False
    waiting: bool = False
    single: bool = False

    @model_validator(mode="after")
    def valid(self):
        keys = {(f.key, _title(*f.pair)) for f in self.facts}
        if any(f.key in {"preferred_name", schema.MANUAL_SUPPORT} and not f.confirmed for f in self.facts):
            raise ValueError("Personal controls require explicit confirmation")
        if len(keys) != len(self.facts) or (self.single and self.recent):
            raise ValueError("Invalid personal records")
        if self.confirmed_only and (self.recent or any(not f.confirmed for f in self.facts)):
            raise ValueError("Unconfirmed material is not permitted in this space")
        if self.waiting and ("preferred_name", "") not in keys:
            raise ValueError("Missing address")
        return self

    def change_scope(self, *, confirmed_only: bool):
        # Switching in either direction discards the live workspace. A later
        # opt-in must never promote earlier session-only content.
        return Record(facts=tuple(f for f in self.facts if f.confirmed), confirmed_only=confirmed_only,
                      paused=self.paused, waiting=self.waiting, single=self.single)

    def add_preference(self, text: str):
        value = text.strip()
        if any(f.key == schema.MANUAL_SUPPORT or f.value == value for f in self.facts):
            raise ValueError("Already present")
        note = SavedFact(key=schema.MANUAL_SUPPORT, value=value, day=today(), confirmed=True)
        return Record.model_validate({**self.model_dump(), "facts": (*self.facts, note)})

    def pack(self) -> bytes:
        return self.model_dump_json().encode("utf8")

    def pruned(self, today: date):
        expired = [f.value.casefold() for f in self.facts if not f.live(today)]
        # Also drop literal echoes in turns that did not directly retrieve
        # that value. Unrelated later conversations retain their own lifetime.
        recent = tuple(
            p for p in self.recent if p.fits(today)
            and not any(value in p.user.casefold() or value in p.assistant.casefold() for value in expired)
        )
        return self.model_copy(update={
            "recent": recent, "facts": tuple(f for f in self.facts if f.live(today)),
        })

    def index(self):
        return {f.pair: f for f in self.facts}

    def restore(self, path: Path, owner: str):
        """Rebind facts to a fresh connection; never trust a wire user ID or old turn ID."""
        if path.exists() or path.is_symlink() or not owner.strip():
            raise ValueError("Need an empty workspace")
        with closing(sqlite3.connect(path)) as db:
            memory.ensure_schema(db)
            with db:
                for saved in self.facts:
                    key, value = saved.pair
                    fact = schema.MemoryEntity(key=key, value=value, source_turn_id="resume-"+uuid4().hex)
                    if memory._save_fact(db, owner, fact) is not None:
                        raise ValueError("Ambiguous record")
                rows = db.execute("SELECT key,value FROM companion_all_facts WHERE user_id=?", (owner,)).fetchall()
                if sorted(rows) != sorted(f.pair for f in self.facts):
                    raise ValueError("Could not restore all records")

    def transcript(self):
        return [message for pair in self.recent for message in pair.messages()]


def capture(path: Path, owner: str, state: Mapping, today: date, *,
            recent: tuple[Pair, ...] | None = None) -> Record:
    """Take one consistent snapshot. A failed read can never masquerade as a deletion."""
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=2)) as db:
        db.execute("BEGIN")
        address = names.snapshot(db, owner)
        rows = facts._records(db, owner)
    live = [(r.key, r.value, r.source, r.title) for r in rows]
    if address.value:
        live.append(("preferred_name", address.value, address.source, ""))
    confirmed_only = state["resume_record"].confirmed_only
    known = state["resume_record"].index()
    chosen = state.get("retention_choice")
    if chosen is not None and chosen not in rows:
        raise ValueError("Stale selection")
    items = []
    for key, value, source, title in live:
        saved = known.get((key, value))
        if saved is None:
            saved = SavedFact(key=key, value=value, day=today,
                              confirmed=key == "preferred_name" or source.startswith("manual-"))
        if chosen and (chosen.key, chosen.value, chosen.source) == (key, value, source):
            saved = saved.model_copy(update={"confirmed": True})
        if confirmed_only and not saved.confirmed:
            continue
        if _title(key, value) != title:
            raise ValueError("Record changed")
        items.append(saved)
    single = bool(state.get("current_only", False))
    if recent is None:
        recent = state["resume_record"].recent
    return Record(facts=tuple(sorted(items, key=lambda f: f.pair)), paused=bool(state.get("sending_paused", False)),
                  waiting=bool(state.get("address_wait", False)), single=single,
                  confirmed_only=confirmed_only,
                  recent=() if single or confirmed_only else recent).pruned(today)


def changed_facts(old: Record, new: Record) -> bool:
    """Any removal or correction invalidates conversational evidence, even without a receipt."""
    return not old.index().keys() <= new.index().keys()


# Storage vetoes are routed *before* graph entry. Treat ambiguous negative instructions
# conservatively. A false positive loses continuity for one message, never a prior fact.
_VETO = re.compile(
    r"(?:别|不要|不用|无需|不必|不能|不准|禁止|不要再|不许|请勿|不想让你|不希望你)"
    r"(?:再|帮我|给我|把这(?:一)?(?:条|段|句|次)(?:话|消息|内容)?|在(?:记忆|历史)里){0,3}"
    r"(?:保存|记(?!错)(?:住|下|录|入)?|留存|存档|存下|写入记忆|保留)"
    r"|(?:这条|这次|这段|这句话)(?:就|只)?(?:临时聊|不留痕|不存|不记)"
    r"|(?:do\s*not|don['’]?t|never)\s+(?:save|remember|store|log|record)\b", re.I)


def temporary_request(text: str) -> bool:
    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = re.sub(r"[\u200b\u2060\ufeff]", "", cleaned)
    return bool(_VETO.search(re.sub(r"[ \t]+(?=[\u3400-\u9fff])", "", cleaned)))


def append_pair(tail, day, user, reply, *, supported_since=None):
    if not user or not reply or len(user) > 4096 or len(reply) > 4096:
        return ()
    pair = Pair(day=day, user=user, assistant=reply, supported_since=supported_since)
    if not pair.fits(day):
        return ()
    return tuple((*tail, pair)[-MAX_PAIRS:])
