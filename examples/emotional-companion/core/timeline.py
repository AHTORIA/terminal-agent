"""Versioned, quoted evidence. Topic postings are derived; they are never facts."""
from __future__ import annotations

import re
import sqlite3
from datetime import date, timedelta

from .schema import AgentState, DataConflict, MemoryEntity
from . import purpose, time_scope
from .time_scope import DATE, number as _number, time_window  # also used by the profile editor


SCHEMA = """
CREATE TABLE IF NOT EXISTS memory_events (
    id INTEGER PRIMARY KEY, user_id TEXT NOT NULL, key TEXT NOT NULL, owner TEXT NOT NULL,
    value TEXT NOT NULL, source_turn_id TEXT NOT NULL, recorded_on TEXT NOT NULL,
    event_on TEXT NOT NULL, kind TEXT NOT NULL, status TEXT NOT NULL,
    UNIQUE(user_id,key,owner,source_turn_id)
);
CREATE UNIQUE INDEX IF NOT EXISTS current_event ON memory_events(user_id,key,owner) WHERE status='current';
CREATE INDEX IF NOT EXISTS by_date ON memory_events(user_id,event_on);
CREATE TABLE IF NOT EXISTS memory_topics (
    user_id TEXT NOT NULL, token TEXT NOT NULL, event_id INTEGER NOT NULL REFERENCES memory_events(id) ON DELETE CASCADE,
    PRIMARY KEY(user_id,token,event_id)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS by_event ON memory_topics(event_id);
CREATE TABLE IF NOT EXISTS retired_turns(user_id TEXT,turn_id TEXT,PRIMARY KEY(user_id,turn_id));
CREATE TABLE IF NOT EXISTS companion_care_days(
    user_id TEXT, day TEXT, key TEXT, turn_id TEXT, PRIMARY KEY(user_id,day));
CREATE TABLE IF NOT EXISTS memory_schema (version INTEGER PRIMARY KEY);
"""
CORRECTION = re.compile(r"更正|纠正|记错|说错|写错|搞错|弄错|勘误|口误|其实不是|不是.{1,30}而是")
SUPPORT = re.compile(r"先听|听我说|安静地听|倾听|别.{0,4}建议|不想.{0,4}建议|多.{0,6}安慰|"
                     r"先问|先陪|问问我|给我空间|陪我安静|让我静静|多鼓励|少鼓励|"
                     r"不要.{0,4}追问|给我.{0,5}建议|陪着我|陪我.{0,3}就好")
FEELING = re.compile(r"紧张|焦虑|开心|委屈|难过|烦[躁恼]|不安|安心|兴奋|低落|伤心|轻松|放松|"
                     r"压力|高兴|沮丧|期待|害怕|平静|生气|失落|心情|情绪|感受|感觉|担心|自豪|慌|疲惫|孤单|孤独|失望")
DURABLE = re.compile(r"以后|今后|一直|每次|希望你|喜欢|通常|平常|平时|默认|习惯|总是")
MOMENT = re.compile(r"此刻|今天|刚才|现在|这一?次|这轮|暂时|这会儿")
QUESTION = re.compile(r"什么|怎么|怎样|如何|谁|哪里|哪儿|哪个|多少|几[月日号点次]|记得|何时|为何|吗[？?]?$|[？?]")
NONFACT = re.compile(r"如果|假如|假设|要是|倘若|比如说|举例|也许|不确定|据说|听说|可能会|说不定|"
                      r"(?:她|他|对方|同学|同事|室友|朋友|老师)(?:曾|跟我|对我)?(?:说|问|写)|[“「].*?[”」].*?这句")
FIRST = re.compile(r"最早|最初|一开始|起初|最先|初次|第一次|头一回|原先|原来|最开始|初期|最初那")
TREND = re.compile(r"变化|变迁|历程|时间线|分别|前后|对比|依次|怎么变|如何变|一路|"
                   r"从.+到(?:现在|后来|今天)|几次.{0,12}(?:心情|感受)")
PAST = re.compile(r"那时|那天|当时|那阵|那次|上次|之前|以前|曾经|那会|过去|上回|先前")
# Relative events have no calendar timestamp in the query. An explicit transition
# needs a predecessor, while an episode cue can match a non-current report.
BEFORE = re.compile(r"(?:改|换|搬|变|离开|转|调整|更新|入职|毕业|结束)[^，。？！\n]{0,7}(?:之|以)?前")
EPISODE = re.compile(r"(?:时|后|那会|那回).{0,5}(?:说|提|我|心情|情绪|感受|在[哪何])|当初|曾经|记不记得|那段时间")
ORDINAL = re.compile(r"第([一二三四五六七八九十两\d]+)(?:次|回|个阶段)")
_NOISE = set("我你 我的 你的 我们 之前 以前 那个 时候 现在 最近 什么 哪里 多少 为什么 怎样 哪个 哪儿 当时 今天 昨天 明天 已经 记得 提过 说过 原来 一直 最初 一次 第一次 上次 最早 现在 后来 如何 这个 那天 喜欢 最喜欢 最近 希望 感觉 心情 感受 情绪 有点 那次 后来 过去 目前 能否 有些 记住 还是 我在 我想 我说 我最 的是 知道 事情 那时 什么样 怎么 哪些 最后".split())


def tokens(text: str) -> set[str]:
    """Bounded Chinese bigram and Latin word postings. No text beyond accepted evidence."""
    result = set()
    for span in re.findall(r"[一-龥]+|[a-z0-9]{2,}", text.lower()[:512]):
        if span.isascii():
            result.add(span)
        else:
            result.update(span[i:i + 2] for i in range(len(span) - 1))
    return result - _NOISE - {"我对", "我的", "我有", "有什", "么变", "的心", "的感", "的时", "的情", "的变",
                              "了什", "我去", "我以", "我现", "我第", "我最", "最喜", "在我", "我那"}


def _topic(text: str) -> set[str]:
    """Strip temporal and affective framing before associating a concrete episode."""
    text = re.sub(r"我对|(?:第|最)[一二三四五六七八九十\d]+次|初次|最近|现在|今天|昨天|"
                  r"之前|以前|当时|一开始|到现在|分别|有什么|有哪些|心情|感受|变化|如何|怎样|"
                  r"说过|提过|记得|那时|怎么样|时候|什么|最初|上次|经历", " ", text)
    return tokens(text)


def classify(key: str, text: str) -> str:
    if key.startswith("upcoming_task_"):
        return "task"
    if key == "support_preference" or (SUPPORT.search(text) and (
            DURABLE.search(text) or re.search("support|comfort", key) or re.search("我.{1,8}时(?:更|希望|喜欢)", text))):
        return "support"
    if FEELING.search(text) or re.search("mood|emotion|feeling|anxiety|stress", key):
        return "emotion"
    return "fact"


def insert_event(db, uid, owner, fact, status):
    if (status not in {"current", "history"}
            or (fact.recorded_on and not time_scope.valid(fact.recorded_on, month=False))
            or (fact.event_on and not time_scope.valid(fact.event_on))):
        raise DataConflict("事件或陈述日期无法核实，请按来源核对")
    cursor = db.execute("""INSERT INTO memory_events
        (user_id,key,owner,value,source_turn_id,recorded_on,event_on,kind,status)
        VALUES (?,?,?,?,?,?,?,?,?)""", (uid, fact.key, owner, fact.value, fact.source_turn_id,
                                       fact.recorded_on, fact.event_on, fact.kind, status))
    db.executemany("INSERT INTO memory_topics VALUES(?,?,?)",
                   ((uid, t, cursor.lastrowid) for t in sorted(tokens(fact.value))[:80]))


def migrate(db: sqlite3.Connection, title_owner) -> None:
    """Backfill pre-existing current values exactly once, without inventing timestamps."""
    if db.execute("SELECT 1 FROM memory_schema WHERE version=1").fetchone():
        return
    for uid, key, value, source in db.execute("SELECT * FROM companion_all_facts"):
        owner = title_owner(key, value)
        if db.execute("SELECT 1 FROM memory_events WHERE user_id=? AND key=? AND owner=?",
                      (uid, key, owner)).fetchone():
            continue
        insert_event(db, uid, owner, MemoryEntity(key=key, value=value, source_turn_id=source,
                                                 kind=classify(key, value)), "current")
    db.execute("INSERT INTO memory_schema VALUES(1)")


def _context(text, fact, batch):
    """Do not drop a correction marker when a model only extracts the value."""
    sentences = [s.strip() for s in re.split(r"[。！？!?；;\n]", text) if s.strip()]
    matches = [i for i, s in enumerate(sentences) if fact.value.rstrip("。！？!?；;") in s]
    if len(matches) != 1:
        if len(matches) > 1 and any(CORRECTION.search(sentences[i]) for i in matches):
            raise DataConflict("更正引文有多个可能的来源，请先核对")
        return fact.value
    i = matches[0]
    context = sentences[i]
    if i and not CORRECTION.search(context) and CORRECTION.search(sentences[i-1]):
        prior = sentences[i-1]
        if re.fullmatch(r"(?:我)?(?:更正|纠正|勘误)(?:一下)?", prior) and len(batch) <= 1:
            return prior + "。" + context
        # A separate, dated correction cannot silently become today's fact.
        if not any(other.value.rstrip("。！？!?；;") in prior for other in batch if other is not fact):
            raise DataConflict("前一句含有更正，请将日期与目标放在同一句中")
    return context


def append(db, state, owner, fact, today, *, batch=(), setting_correction=False) -> bool:
    """Replace only a uniquely identified target. A statement date is not an event date."""
    fact.recorded_on = today.isoformat()
    fact.kind = classify(fact.key, fact.value)
    # An explicit correction of today's named preference targets its
    # current value. Never use the old speech act to date that setting.
    context = "更正当前设置" if setting_correction else _context(state.user_input, fact, batch)
    # A single quote can name several appointments. Their individual keys
    # already identify a due date, regardless of which date was mentioned first.
    if fact.kind == "task":
        row = db.execute("SELECT due_on FROM companion_tasks WHERE user_id=? AND key=?",
                         (state.user_id, fact.key)).fetchone()
        if not row or not time_scope.valid(row[0], month=False):
            raise DataConflict("无法核实待办日期")
        window = row[0]
    else:
        window = time_window(context, today)
    if window == "invalid":
        raise DataConflict("时间范围不明确或日期无效，请按单个日期重述")
    fact.event_on = window or fact.recorded_on
    slot = (state.user_id, fact.key, owner)
    previous = db.execute("""SELECT id,event_on FROM memory_events
        WHERE user_id=? AND key=? AND owner=? AND status='current'""", slot).fetchone()
    if CORRECTION.search(context):
        if time_scope.uncertain_correction(context, window):
            raise DataConflict("更正涉及无法确定的历史日期，请先核对日期")
        target = previous
        if window:
            axis = time_scope.axis(context)
            versions = db.execute(f"""SELECT id,event_on FROM memory_events
                WHERE user_id=? AND key=? AND owner=? AND {axis} LIKE ?
                AND status IN ('history','current') ORDER BY id DESC LIMIT 2""",
                                  (*slot, window + "%")).fetchall()
            if len(versions) > 1:
                raise DataConflict("指定时间段内有多条可能的更正对象")
            target = versions[0] if versions else None
            if not target and axis == "recorded_on":
                raise DataConflict("未找到对应陈述，无法据此推定事件日期")
            if target:
                # Keep the original precision for a month-level correction,
                # and never copy a disclosure date to an event it describes.
                fact.event_on = target[1]
                fact.historical = target != previous
        if target:
            from .management import _invalidate, _tables
            from .key_privacy import revoke
            changed = revoke(db, state.user_id, event_id=target[0], replacement=fact.value,
                             reserved=(r.key for r in batch))
            for item in batch or (fact,):
                item.key = changed.get(item.key, item.key)
            _invalidate(db, state.user_id, _tables(db))
            db.execute("DELETE FROM memory_events WHERE user_id=? AND id=?", (state.user_id, target[0]))
            if target == previous:
                previous = None
    if time_scope.planned(fact.kind, fact.event_on, fact.recorded_on):
        # Store this report for a later direct question but never promote an
        # intention to an observed change, even after the target day passes.
        fact.historical = True
        if (not owner and "《" not in context and len(fact.value) < len(context) <= 160
                and context in state.user_input):
            fact.value = context
    if previous and not fact.historical:
        # A month alone cannot establish a change *after* a day in that month.
        if fact.event_on < previous[1]:
            fact.historical = True
        else:
            db.execute("UPDATE memory_events SET status='history' WHERE id=?", (previous[0],))
    insert_event(db, state.user_id, owner, fact, "history" if fact.historical else "current")
    return not fact.historical


def _entity(row):
    return MemoryEntity(key=row[0], value=row[1], source_turn_id=row[2], recorded_on=row[3],
                        event_on=row[4], kind=row[5], historical=row[6] != "current")


def enrich(db, state: AgentState, terms, titles, initial, today: date, ablate: str) -> list[MemoryEntity]:
    """Temporal filtering precedes ranking. Historical rows require a solicited recall."""
    text, uid = state.user_input, state.user_id
    # Punctuation alone says nothing about whether the user wants autobiographical recall.
    probe = ablate != "facets" and purpose.personal_probe(text)
    query = bool(state.plan and state.plan.personal_fact_query) or probe or bool(QUESTION.search(text) and
        (titles or re.search(r"记得|我.{0,10}(?:上次|说过|提到|最喜欢|当时|最早|第一次|现在住|那时)", text)))
    history = query and ablate != "history"
    axis = time_scope.axis(text)
    window, end = time_scope.bounds(text, today) if history else ("", "")
    trend = history and (TREND.search(text) or (end and not FIRST.search(text) and not ORDINAL.search(text)))
    span = (window, end + "\uffff") if end else None
    first = history and FIRST.search(text) and not trend
    before = history and BEFORE.search(text)
    relative_to = history and re.search(r"(?:在|比)([^，,。；;！？?]{2,16})(?:之前|以前)", text)
    ordinal = history and ORDINAL.search(text)
    past = history and (PAST.search(text) or EPISODE.search(text))
    plan = history and time_scope.asks_plan(text)
    temporal = bool(window or trend or first or before or ordinal or past or plan)
    links = ablate != "links"
    scope = ablate != "scope"
    asked = set(titles)
    support = bool(FEELING.search(text) or SUPPORT.search(text)) and not query
    if purpose.current_request(text) == "pause":
        return [m for m in initial if m.key == "reply_length"]
    fields = "key,value,source_turn_id,recorded_on,event_on,kind,status,owner,id"
    columns = "SELECT " + fields + " FROM memory_events WHERE user_id=? AND source_turn_id<>?"
    params = (uid, state.turn_id)
    style = [m for m in initial if m.key == "reply_length"]
    if window == "invalid":
        return style
    ranked = []
    if support:
        row = db.execute(columns + " AND kind='support' AND status='current' ORDER BY id DESC LIMIT 1", params).fetchone()
        if row:
            style.append(_entity(row))
    if purpose.isolated(text, ablate):
        # Prefer an action summary over exposing unrelated remembered details.
        return _unique(style)
    if not query and not temporal:
        # Preserve exact-key and title ranking for non-recall conversations.
        for old in initial:
            if old.key == "reply_length" or (scope and asked and "《" in old.value
                                             and not any(t in old.value for t in asked)):
                continue
            hit = db.execute(columns + " AND key=? AND value=? AND source_turn_id=? AND status='current'",
                             (*params, old.key, old.value, old.source_turn_id)).fetchone()
            if hit and hit[5] == "emotion" and (not support or (hit[3] and hit[3] < (today-timedelta(days=14)).isoformat())):
                continue
            if hit and hit[5] == "task" and (hit[4] < today.isoformat()
                                               or not (state.plan and state.plan.care_scope == "same_topic")):
                continue
            if hit and hit[5] == "support" and not support:
                continue
            ranked.append(_entity(hit) if hit else old)
        return _unique(style + ranked)

    search_terms = [t for t in terms if len(t) > 1 and t not in ("reply_length", "我", "我的")]
    anchors = sorted(tokens(text))[:64] if links else []
    # Chinese questions commonly insert 什么 / 哪种 between a predicate and its object.
    # Expand only unambiguous noun phrases, never the proposed answer.
    if links and (match := re.search(r"(?:喜欢|偏爱|讨厌|害怕)(?:吃|喝|的)?(?:什么|哪种|哪一种)([一-龥]{1,8})", text)):
        noun = match[1].rstrip("呢吗呀啊了")
        if noun:
            search_terms.append(noun)
    filters, bindings = [], [*params]
    filters.append("status IN ('current','history')" if temporal else "status='current'")
    if span:
        filters.append(f"{axis} BETWEEN ? AND ?")
        bindings.extend(span)
    elif window:
        filters.append(f"{axis} LIKE ?")
        bindings.append(window + "%")
    if scope and asked:
        filters.append("(owner='' OR owner IN (" + ",".join("?" * len(asked)) + "))")
        bindings.extend(sorted(asked))
    branches = []
    for t in search_terms + list(titles):
        branches.append("(key=? OR instr(lower(value),?)>0)")
        bindings.extend((t, t))
    if anchors:
        placeholders = ",".join("?" * len(anchors))
        branches.append(f"id IN (SELECT event_id FROM memory_topics WHERE user_id=? AND token IN ({placeholders}))")
        bindings.extend([uid, *anchors])
    if not branches:
        return style
    sql = columns + "".join(" AND " + s for s in filters) + " AND (" + " OR ".join(branches) + ")"
    affect = scope and ablate != "facets" and purpose.seeks_affect(text)
    topic = _topic(text) if affect else set()
    candidates = []
    for row in db.execute(sql, bindings):
        key, value, source, recorded, event, kind, status, owner, serial = row
        if key == "reply_length":
            continue
        if time_scope.planned(kind, event, recorded) and not (
                plan or (history and axis == "recorded_on") or (window and event > today.isoformat())):
            continue
        # Appointment keys are date-specific. Their projection can remain
        # current for source management after its due day has passed.
        if kind == "task" and event < today.isoformat() and not (
                temporal or (history and axis == "recorded_on")):
            continue
        named = any(t in value for t in asked)
        if scope and asked and not named and ("《" in value or (state.plan and state.plan.personal_fact_query)):
            continue
        topical = len(set(anchors) & tokens(value))
        direct = key in search_terms
        lexical = sum(t in value.lower() for t in search_terms)
        witnessed = False
        if affect:
            # The question asks for a stated feeling, not another event sharing the subject.
            if kind in {"support", "task"}:
                continue
            overlap = topic & tokens(value)
            witnessed = kind == "emotion" and bool(overlap) and bool(FEELING.search(value))
            if (kind != "emotion" and not FEELING.search(value)) and not trend:
                continue
        if not (named or direct or lexical or topical):
            continue
        # A weak subject-only match cannot substitute for an explicitly sought attribute.
        if scope and search_terms and not (direct or lexical or named or witnessed):
            # Word overlap can find a topic but cannot establish who, when or
            # where. If the extractor explicitly sought a field, require an
            # attribute match before returning a merely thematic neighbour.
            attribute = any(re.fullmatch(r"[a-z][a-z0-9_]*", t) for t in search_terms)
            if attribute or topical < 2:
                continue
        order = (recorded, serial) if axis == "recorded_on" else (event, recorded, serial)
        candidates.append((row, (int(named), int(direct) + 2 * int(witnessed), lexical, topical), order))
    if not candidates:
        return style
    candidates.sort(key=lambda c: (c[0][0], c[0][1]))
    candidates.sort(key=lambda c: (c[1], c[2][:2]), reverse=True)
    if temporal:
        if links and not before and not span and not relative_to:
            if trend and (FEELING.search(text) or candidates[0][0][5] == "emotion"):
                topics = _topic(text)
                if topics:
                    # A missing affect word in a finite lexicon is not negative
                    # evidence. Retain unclassified passages from the same
                    # grounded field if they also share a concrete topic.
                    emotional_slots = {(c[0][0], c[0][7]) for c in candidates if c[0][5] == "emotion"}
                    candidates = [c for c in candidates if (c[0][0], c[0][7]) in emotional_slots
                                  and topics & tokens(c[0][1])]
                    if not candidates:
                        return style
            # Shared topical evidence disambiguates multiple episodes filed as 'mood'.
            linked = [c for c in candidates if c[1][3] or c[1][2] or c[1][0]]
            if linked and (trend or FEELING.search(text) or EPISODE.search(text)
                           or not any(c[1][1] for c in candidates)):
                candidates = linked
        best = candidates[0][0]
        group = [c for c in candidates if (c[0][0], c[0][7]) == (best[0], best[7]) or (
            links and best[5] == c[0][5] == "emotion" and c[1][3] and c[1][0] == candidates[0][1][0])]
        group.sort(key=lambda c: c[2])
        if trend:
            remaining = 5 - len(style)
            candidates = group if len(group) <= remaining else [group[0], *group[-(remaining-1):]]
        elif relative_to:
            references = [i for i, c in enumerate(group) if relative_to[1] in c[0][1]]
            candidates = [group[references[0] - 1]] if len(references) == 1 and references[0] else []
        elif before:
            # A single known state cannot establish the state before a change.
            candidates = group[-2:-1]
        elif ordinal:
            try:
                n = _number(ordinal[1].replace("两", "二"))
            except ValueError:
                return style
            candidates = group[n-1:n] if 0 < n <= len(group) else []
        elif first:
            candidates = group[:1]
        elif not window and re.search(r"以前|曾经|先前|原本|改之前", text) and len(group) > 1:
            candidates = [group[-2]]
        elif links and not window and EPISODE.search(text) and not re.search(r"上次|最近|最后|目前|现在", text):
            # A description of an episode can be more specific than the
            # attribute name. Reserve recency as a tie-breaker.
            candidates = [max(group, key=lambda c: (c[1][3], c[1][2], c[2]))]
        else:
            candidates = group[-1:]
    elif scope and not asked and any(c[1][1] for c in candidates):
        candidates = [c for c in candidates if c[1][1]]
    elif scope and not asked and not search_terms:
        candidates = candidates[:1]
    return _unique(style + [_entity(c[0]) for c in candidates])


def _unique(items):
    seen = set()
    result = []
    for item in items:
        identity = (item.key, item.value, item.source_turn_id)
        if identity not in seen:
            seen.add(identity)
            result.append(item)
    return result[:5]
