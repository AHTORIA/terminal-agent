"""Keep a copied private identifier out of a different source's field name.

Only keys are transformed. Quoted evidence, title owners, post ids and the
original chronology remain authoritative. No private-word dictionary persists.
"""
from __future__ import annotations

import json
import re
import unicodedata

_FACTS = ("memory_events", "memory_facts", "memory_title_facts")
_KEYED = _FACTS + ("companion_tasks", "companion_care_days")
_KEY = re.compile(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*")
_FIXED = re.compile(r"preferred_name|reply_length|support_preference(?:_[1-9][0-9]{0,3})?|upcoming_task_[0-9a-f]{16}")
_WORD = re.compile(r"[A-Za-z0-9]+")
_JOIN = re.compile(r"(?<![A-Za-z0-9])(?:[A-Za-z]+|[0-9]+)(?:[ \t·._/-]+[0-9]+)+(?![A-Za-z0-9])")
# Neutral field vocabulary, not an allow-list for model-defined keys. A new
# English field with no evidence of copying is accepted without translation.
_FIELDS = frozenset("""
address age alias answer anxiety appointment area birthday book care cat city
class color colour comfort commute company contact context country current date
day deadline detail diet dog drink due education email emotion employer entry
event exam family favorite favourite feeling film food friend goal habit health
history hobby home house job language length location meeting memory message
mood music name new nickname note number office old personal pet phone place
plan preference preferences preferred project reading relationship reminder
reply response role schedule school session setting sleep song sport station
status story stress study style subject support task team time title today
tone topic town travel type university user venue work workplace year
""".split())
_CONTEXT = re.compile(r"(?:(?:^|[^A-Za-z])(?:at|called|named|is|from|alias|employer|nickname|handle)\s+"
                      r"|(?:我在|就职于|公司|单位|学校|代号|网名|昵称|地址|我叫|叫我)(?:是|叫|为)?\s*)$", re.I)


def _clean(text):
    if text.isascii():
        return text
    return "".join(c for c in unicodedata.normalize("NFKD", text)
                   if unicodedata.category(c) not in {"Mn", "Cf"})


def _terms(text, *, metadata=False, literal=False):
    """Candidate tokens in context, or positive evidence in this exact quote."""
    text = _clean(text)
    single = text.strip(" \t.,!?\r\n")
    result = set()
    for hit in _WORD.finditer(text):
        word = hit[0]
        atom = word.lower()
        if literal:
            result.add(atom)
            result.update(re.findall("[a-z]+", atom))
        elif (not metadata and re.fullmatch("[a-z][0-9]", atom)
              and _CONTEXT.search(text[max(0, hit.start()-30):hit.start()])):
            result.add(atom)
        elif 3 <= len(atom) <= 96 and atom not in _FIELDS:
            if atom.isdecimal():
                if len(atom) >= 5:
                    result.add(atom)
            elif not atom.isalpha():
                # Numbered fields in known_keys are not evidence of an ID.
                # An actual mention in a quote or plan still takes precedence.
                numbered = re.fullmatch(r"([a-z]+)[0-9]{1,4}", atom)
                if not metadata or (len(atom) >= 5 and sum(c.isdigit() for c in atom) >= 2
                                    and not (numbered and numbered[1] in _FIELDS)):
                    result.add(atom)
                prefix = re.fullmatch(r"([a-z]{4,})[0-9]{2,}", atom)
                if not metadata and prefix and prefix[1] not in _FIELDS:
                    result.add(prefix[1])
            elif not metadata:
                left = text[max(0, hit.start()-6):hit.start()].rstrip()[-1:]
                right = text[hit.end():hit.end()+6].lstrip()[:1]
                # Avoid turning ordinary lowercase English conversation into a
                # ban on new English field names. Mixed-script names, handles
                # and explicit introductions provide extra lexical evidence.
                if (word != atom or any(ord(c) > 127 for c in left + right)
                        or left in ("@", "#", '"', "'") or right == "@"
                        or _CONTEXT.search(text[max(0, hit.start()-30):hit.start()])
                        or single == word):
                    result.add(atom)
    for hit in _JOIN.finditer(text):
        pieces = _WORD.findall(hit[0].lower())
        token = "".join(pieces)
        # A generic numbered field is weak evidence by itself. An expressly
        # introduced name can use the same words with a separator.
        identified = not metadata and _CONTEXT.search(text[max(0, hit.start()-30):hit.start()])
        if literal or (3 <= len(token) <= 96 and (pieces[0] not in _FIELDS or identified)
                       and (not token.isdecimal() or len(token) >= 5)
                       and (not metadata or sum(c.isdigit() for c in token) >= 2)):
            result.add(token)
    return result


def _matches(key, evidence):
    if not evidence or _FIXED.fullmatch(key):
        return set()
    pieces = _WORD.findall(_clean(key).lower())
    compact = "".join(pieces)
    # Match names by field component. 'ann' must not rewrite 'annual_goal'.
    # Codes can also be fused into a key or split at arbitrary underscores.
    hits = evidence.intersection(pieces)
    boundaries = {0}
    offset = 0
    for part in pieces:
        offset += len(part)
        boundaries.add(offset)
    for token in evidence - hits:
        start = compact.find(token)
        while start != -1:
            end = start + len(token)
            aligned = start in boundaries and end in boundaries
            # Do not mistake an unrelated longer number for the same code.
            if aligned or (len(token) >= 5 and not token.isalpha()
                           and not (start and compact[start-1].isdigit() and token[0].isdigit())
                           and not (compact[end:end+1].isdigit() and token[-1].isdigit())):
                hits.add(token)
                break
            start = compact.find(token, start + 1)
    return hits


def _tables(db):
    existing = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    return tuple(table for table in _KEYED if table in existing)


def _occupied(db, user_id, tables):
    return {row[0] for table in tables for row in db.execute(
        f"SELECT DISTINCT key FROM {table} WHERE user_id=?", (user_id,)) if isinstance(row[0], str)}


def _codes(key):
    if not isinstance(key, str) or len(key) > 96 or not _KEY.fullmatch(key):
        return None
    return set() if _FIXED.fullmatch(key) else _terms(key, metadata=True)


def _supported(codes, value):
    return codes is not None and (not codes or
                                  (isinstance(value, str) and codes <= _terms(value, literal=True)))


def for_model(row: dict) -> dict:
    """Mask an ungrounded legacy key on a copy of one wire record, never in storage."""
    copied = dict(row)
    if "key" in row and not _supported(_codes(row["key"]), row.get("value", row.get("quote"))):
        copied["key"] = "memory_entry"
    return copied


def prompt_keys(db, user_id: str, known_keys) -> list[str]:
    """Omit unsupported code-like legacy keys from the extractor prompt only.

    Some profiles already lost the original source before this guard existed.
    Neither re-key nor erase anything based solely on a conjectured identifier.
    """
    tables = None
    out = []
    for key in known_keys:
        codes = _codes(key)
        if codes is None:
            continue
        if codes:
            if tables is None:
                tables = _tables(db)
            if "memory_events" in tables:
                rows = db.execute("""SELECT value FROM memory_events
                    WHERE user_id=? AND key=? AND status='current'""", (user_id, key)).fetchall()
            else:
                rows = [row for table in tables if table in _FACTS for row in db.execute(
                    f"SELECT value FROM {table} WHERE user_id=? AND key=?", (user_id, key))]
            if not rows or any(not _supported(codes, value) for (value,) in rows):
                continue
        out.append(key)
    return out


def _fresh(key, taken, evidence):
    # No hash of the removed identifier, no inferred field such as preferred_name.
    # Use only neutral, independently defined vocabulary and a free local ordinal.
    stem = "_".join(dict.fromkeys(p for p in key.split("_") if p in _FIELDS and p != "entry")) or "context"
    stem = stem[:70].rstrip("_")
    prefix = f"{stem}_entry"
    if _matches(prefix, evidence):
        prefix = "note"
    # Even the neutral suffix can accidentally reconstruct a removed token,
    # e.g. Entry1 -> entry_1. With a digit-free prefix each distinct code
    # excludes at most one ordinal. Fail closed if that invariant changes.
    for i in range(1, len(taken) + len(evidence) + 2):
        new = f"{prefix}_{i}"
        if new not in taken and len(new) <= 96 and not _matches(new, evidence):
            taken.add(new)
            return new
    raise ValueError("No safe field name available")


class KeyGuard:
    """Ephemeral guard for one proposal. Supply the complete batch as reserved."""

    def __init__(self, state, known_keys=(), *, db=None, reserved=()):
        self._db = db
        self._user_id = state.user_id
        self._taken = set(known_keys)
        self._signals = set()
        self._aliases = {}
        self._loaded = False
        self._state = state
        for key in self._taken:
            if not _FIXED.fullmatch(key):
                self._signals.update(_terms(key, metadata=True))
        self._taken.update(reserved)

    def _read_context(self):
        state = self._state
        for message in state.chat_history:
            self._signals.update(_terms(message.content))
        if state.plan is not None:
            for text in (state.plan.intent, state.plan.tone, *state.plan.steps):
                self._signals.update(_terms(text))
        self._state = None

    def allows(self, key: str, value: str) -> bool:
        """Require the *stored quote* to support any identifier copied into its key."""
        if len(key) > 96 or not _KEY.fullmatch(key):
            return False
        if _FIXED.fullmatch(key):
            return True
        if self._state is not None:
            self._read_context()
        hits = _matches(key, self._signals)
        return not hits or hits <= _terms(value, literal=True)

    def protect(self, key: str, value: str) -> str | None:
        """Preserve a valid independent quote under a neutral key if possible."""
        if self.allows(key, value):
            return key
        if self._db is None or not _KEY.fullmatch(key) or len(key) > 96:
            return None
        if not self._loaded:
            self._taken.update(_occupied(self._db, self._user_id, _tables(self._db)))
            self._loaded = True
        if key not in self._aliases:
            self._aliases[key] = _fresh(key, self._taken, self._signals)
        return self._aliases[key]


def _extra_evidence(db, uid, source):
    """Old profiles may have a receipt but no surviving canonical projection."""
    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if "companion_tools" in tables:
        for (raw,) in db.execute("SELECT receipt FROM companion_tools WHERE user_id=? AND turn_id=?",
                                 (uid, source)):
            try:
                record = json.loads(raw)
            except (ValueError, TypeError, RecursionError):
                continue
            if isinstance(record, dict):
                arguments = record.get("arguments")
                if isinstance(arguments, dict):
                    yield from (v for v in arguments.values() if isinstance(v, str))
    if "memory_turns" in tables:
        for (raw,) in db.execute("SELECT result FROM memory_turns WHERE user_id=? AND turn_id=?",
                                 (uid, source)):
            try:
                record = json.loads(raw)
            except (ValueError, TypeError, RecursionError):
                continue
            if not isinstance(record, dict) or not isinstance(record.get("extracted_memories"), list):
                continue
            # A retrieval from the same turn is explicitly NOT that turn's evidence.
            for item in record["extracted_memories"]:
                if (isinstance(item, dict) and item.get("source_turn_id") == source
                        and isinstance(item.get("value"), str)):
                    yield item["value"]


def revoke(db, user_id: str, *, source_turn_id: str | None = None, event_id: int | None = None,
           replacement: str = "", reserved=()) -> dict[str, str]:
    """Re-key dependent metadata *before* deleting or replacing the selected source.

    Caller owns the write transaction and must also invalidate receipts and
    pending attempts. Only the original owner can select a source. An event
    correction need not withdraw other facts from the same original turn.
    """
    if (source_turn_id is None) == (event_id is None) or not db.in_transaction:
        raise ValueError("One target and a caller-owned transaction are required")
    tables = _tables(db)
    evidence = set()
    retiring = set()
    for table in tables:
        if table not in _FACTS or (event_id is not None and table != "memory_events"):
            continue
        where, target = ("id", event_id) if event_id is not None else ("source_turn_id", source_turn_id)
        owner = {"memory_events": "owner", "memory_title_facts": "title"}.get(table)
        cols = {r[1] for r in db.execute(f"PRAGMA table_info({table})")}
        extra = owner if owner in cols else "''"
        for key, value, source, title in db.execute(
                f"SELECT key,value,source_turn_id,{extra} FROM {table} WHERE user_id=? AND {where}=?",
                (user_id, target)):
            retiring.add((key, value, source))
            evidence.update(_terms(value))
            if title:
                evidence.update(_terms(title))
            if not _FIXED.fullmatch(key):
                evidence.update(_terms(key, metadata=True))
    if source_turn_id is not None:
        for value in _extra_evidence(db, user_id, source_turn_id):
            evidence.update(_terms(value))
    if replacement:
        evidence.difference_update(_terms(replacement, literal=True))
    if not evidence:
        return {}

    occupied = _occupied(db, user_id, tables)
    risks = {key: hits for key in occupied if (hits := _matches(key, evidence))}
    if not risks:
        return {}
    affected = set()
    for table in tables:
        if table not in _FACTS:
            # Real task keys are opaque and exempt. Handle stale custom keys too.
            affected.update(r[0] for r in db.execute(
                f"SELECT key FROM {table} WHERE user_id=?", (user_id,)) if r[0] in risks)
            continue
        for key, value, source in db.execute(
                f"SELECT key,value,source_turn_id FROM {table} WHERE user_id=?", (user_id,)):
            if key not in risks or key in affected:
                continue
            if (key, value, source) in retiring:
                if replacement:
                    affected.add(key)
            elif not risks[key] <= _terms(value, literal=True):
                affected.add(key)

    # Preserve the same identity through all versions and both projections.
    # Never merge with another key or promote a historical value to current.
    occupied.update(reserved)
    renamed = {key: _fresh(key, occupied, evidence) for key in sorted(affected)}
    for table in tables:
        for old, new in renamed.items():
            db.execute(f"UPDATE {table} SET key=? WHERE user_id=? AND key=?", (new, user_id, old))
    return renamed
