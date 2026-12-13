"""Scope explicit support instructions by their quoted condition, independently of model keys.

No hidden trait is inferred. Opaque database keys contain no copy of the condition.
Resolve only a narrow first-response choice, never all preferences about support.
"""
from __future__ import annotations

import re

from . import support
from .schema import MemoryEntity

_LEADING = re.compile(r"^(?:(?:以后|今后|平时|平常|每次|通常|下次也|默认|无论何时|每当|当|我|总是|每回|，|,)\s*)+")
_CONDITION = re.compile(r"^([^，,。；;！？?\n]{1,28}?)(?:的时候|时候|时|之后|以后|后)(?=，|,|请|希望|想|更|我|你|先|要|别|不|给|就|尽量|可以|让|听)")
_GENERIC = re.compile(r"^(?:请|希望|想让|更希望|喜欢|习惯|你|先|要|别|不|给|就|尽量|可以|让|听|多|少|只)")
_MODIFIER = re.compile(r"^(?:非常|特别|有点|有些|感觉|觉得|比较|很|好|挺|太|越发)")
_MOOD = re.compile(r"很?累|疲惫|委屈|难过|烦躁|焦虑|压力大|担心|低落|失落|失望|生气|难受|紧张|伤心|孤单|沮丧|不安|难熬")
_CONFLICT = re.compile(r"不(?:是|再|太|怎么|那么|那么地|觉得|感到)?$|没有?$|并非$")


def scope(quote: str) -> str | None:
    """An exact normalized condition, '' for a default, None when ambiguous."""
    if (support._request(quote)[0] not in ("ask", "listen", "action")
            and not (support._NO_PROBE.search(quote) and not support._STOP.search(quote))):
        return None
    text = _LEADING.sub("", quote.strip())
    match = _CONDITION.match(text)
    if match:
        cue = _MODIFIER.sub("", match[1])
        if cue.startswith("在") and len(cue) > 2:
            cue = cue[1:]
        if cue and not re.search(r"不|没|别|或|和|如果|这次|今天|刚才|现在", cue):
            return cue
        return None
    if _GENERIC.match(text) and not re.search(r"时|之后|以后|期间|只限|除了", text):
        return ""
    return None


def _active(db, uid: str):
    return db.execute("""SELECT id,key,value,source_turn_id FROM memory_events
        WHERE user_id=? AND status='current' AND kind='support' AND owner=''
        ORDER BY recorded_on DESC,id DESC""", (uid,))


def reconcile(db, uid: str) -> None:
    """Demote superseded aliases in an old profile before selection or deletion.

    Identical scopes replace each other. A later explicit blanket refusal also
    retires conflicting *earlier* offers, so removing the refusal later cannot
    reactivate those offers. A subsequent specific request can create a new
    exception. A softer default style has no such cross-scope effect.
    """
    seen = set()
    revoked = set()
    for row_id, key, value, source in _active(db, uid).fetchall():
        label = scope(value)
        if label is None:
            continue
        action = support._request(value)[0]
        if label in seen or action in revoked:
            db.execute("UPDATE memory_events SET status='history' WHERE id=? AND user_id=?", (row_id, uid))
            db.execute("""DELETE FROM memory_facts WHERE user_id=? AND key=?
                        AND value=? AND source_turn_id=?""", (uid, key, value, source))
        # Do not let an older, superseded global rule block a newer exception.
        elif label == "" and not re.search(r"忘|偶尔|有时|这次|今天|暂时|现在|这轮", value):
            if support._NO_ADVICE.search(value):
                revoked.add("action")
            if support._NO_PROBE.search(value):
                revoked.add("ask")
        seen.add(label)


class Keys:
    """Assign one stable key per explicit condition, including within a turn."""
    def __init__(self, db, uid: str):
        self.known = {}
        self.occupied = {r[0] for r in db.execute("""SELECT DISTINCT key FROM memory_events
            WHERE user_id=? AND owner='' AND key LIKE 'support_preference%'""", (uid,))}
        for _, key, value, _ in _active(db, uid):
            if (label := scope(value)) is not None:
                self.known.setdefault(label, key)

    def assign(self, value: str, proposed: str) -> str:
        label = scope(value)
        if label is None and proposed not in self.occupied and proposed not in self.known.values():
            self.occupied.add(proposed)
            return proposed
        if label is None or label not in self.known:
            key = "support_preference"
            i = 1
            while key in self.occupied:
                i += 1
                key = f"support_preference_{i}"
            self.occupied.add(key)
            if label is None:
                return key
            self.known[label] = key
        return self.known[label]


def for_current_turn(db, state, recalled: list[MemoryEntity]) -> list[MemoryEntity]:
    """Choose a current instruction only on the support path, never for a history query."""
    if not any(f.kind == "support" and not f.historical for f in recalled):
        return recalled
    from .purpose import personal_probe
    if (state.plan and state.plan.personal_fact_query) or personal_probe(state.user_input):
        return recalled
    # An explicit direction takes priority. No old instruction is needed.
    old = [f for f in recalled if f.kind != "support"]
    if support._request(state.user_input)[0]:
        return old
    clauses = [c for c in support._authored_clauses(state.user_input) if not support._past(c)]
    choices = {}
    instruction_count = 0
    permission = []
    for row in db.execute("""SELECT key,value,source_turn_id,recorded_on,event_on,kind
            FROM memory_events WHERE user_id=? AND kind='support' AND status='current'
            AND owner='' AND source_turn_id<>? ORDER BY event_on DESC,id DESC""",
            (state.user_id, state.turn_id)):
        label = scope(row[1])
        if label is None:
            continue
        instruction_count += 1
        hit = not label or any((pos := c.find(label)) >= 0 and not _CONFLICT.search(c[:pos])
                               for c in clauses)
        item = MemoryEntity(**dict(zip(("key","value","source_turn_id","recorded_on","event_on","kind"),
                                       row, strict=True)))
        if hit:
            choices.setdefault(label, item)
        # Asking what the user needs can be appropriate across moods. Never
        # transfer an instruction to give advice, or a place-specific rule.
        if (_MOOD.fullmatch(label) and support._request(row[1])[0] == "ask"
                and any(_MOOD.search(c) for c in clauses)):
            permission.append(item)
    if len(choices) > 1:
        choices.pop("", None)
    if len(choices) > 1:
        return old  # two current conditions, no inferred ordering
    selected = next(iter(choices.values()), None)
    if selected is None and instruction_count == 1 and len(permission) == 1:
        selected = permission[0]
    if selected is None:
        return old
    # Keep reply-length priority and the pre-existing five-row budget.
    return [*old[:1], selected, *old[1:]][:5] if old and old[0].key == "reply_length" else [selected, *old][:5]
