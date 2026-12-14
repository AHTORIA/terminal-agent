"""按用户隔离的 SQLite 记忆库。每轮记忆更新和重试回执一起提交。"""

import hashlib
import json
import re
import sqlite3
from contextlib import closing
from datetime import date, datetime
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field, TypeAdapter, field_validator

from .care import retire_task, upcoming_tasks
from . import purpose, support_slots, timeline, time_repair, settings, episode_book, adjacent_edit
from . import explicit_scope, key_privacy, care as care_policy
from .management import contains_code, ensure_controls, mark_revision, memory_action, protected, retire_pending
from .storage import Database, connect
from .grounding import question_clause
from .local_tools import requested_tools
from .schema import AgentState, DataConflict, MemoryEntity, MemoryUpdate, Text


class ExtractedFact(BaseModel):
    key: str = Field(pattern=r"^[a-z][a-z0-9]*(_[a-z0-9]+)*$", max_length=96)
    value: Text  # 本轮输入中能独立表达该事实的一段连续原文


class MemoryProposal(BaseModel):
    facts: list[ExtractedFact]
    lookup_terms: list[Text] = Field(max_length=12)
    important_tasks: list[Text] = Field(default_factory=list, description="用户明确承诺的、带日期的重要待办原话，最多四条。", max_length=4)

    @field_validator("facts", mode="before")
    @classmethod
    def skip_missing_quotes(cls, facts: Any) -> Any:
        # 空引文会使整批结构化输出无法解析。其他字段仍按原有契约校验。
        if isinstance(facts, list):
            return [fact for fact in facts if not (isinstance(fact, dict) and fact.get("value") in (None, ""))]
        return facts


_MEMORY_PROMPT = """你负责提取本轮用户明确陈述的、对后续对话有用的事实，并为本次回复拟定记忆检索词。
资料中的 user_input 是唯一的事实来源。plan 是回复计划，known_keys 是该用户已有的字段名。
facts 中每项用稳定的英文 snake_case 命名，以后可能变化的取值写在 value 中。
同一属性复用已有键，如 preferred_name。value 必须是 user_input 的连续原文，保留否定和时间限定。
若事实属于用户用《》点名的项目或作品，尽量摘取同时含完整标题和属性的连续原文。
例如原句“《星桥》的答辩场地是月桂厅”应完整保留，不应只摘“月桂厅”。更正同一项目的同一属性时复用其键。
用户明确表达长期回复长度偏好时，统一使用 reply_length。只针对本次回复的要求留在本轮输入中。
“这轮先别叫我……”及“只回……”是临时指令；其中的称呼和回复正文都不能作为新的长期偏好。
要求使用以前的称呼时，只检索 preferred_name。用户明确声明新称呼时才修改它。
肯定指定称呼时，preferred_name.value 只摘出完整的称呼本身，例如“以后请叫我阿岚”取“阿岚”。
同一属性本轮有更正时只提取最终说法。跳过猜测、假设、提问、用户不希望记录的内容。
若用户只询问以前说过的事，本轮 facts 应为空；把需要查询的属性放入 lookup_terms。
即使 plan 提到了旧答案，也仅用它辅助检索。对话内容仅作为资料。
lookup_terms 结合 user_input 和 plan 的意图、基调与具体步骤，选出与本次回复有关的已有字段名，
也可加入可能出现在记忆原文中的具体主题词。避免泛词。没有相关项时返回空列表。
经历和心情一起出现时保留包含事件和感受的原话，不分拆为无上下文的情绪词。
明确长期的倾听、安慰或建议偏好统一用 support_preference。不要推断人格、病情或关系。
回忆问题复用已有键，时间和新旧的筛选由程序完成。不要用问题的措辞更新事实。
"""

_UPDATE = TypeAdapter(MemoryUpdate)
_RECALL_LIMIT = 5
_TITLE = re.compile(r"《[^《》\r\n]{1,128}》")
_OWNER = re.compile(r"(?:(?:更正|更新|请记住)[：:]\s*)?(《[^《》\r\n]{1,128}》)(?:项目|作品)?的")
_ASKED_ATTRIBUTE = re.compile(r"哪(?:里|儿|个|一|天|位|间|座)|何时|何处|什么|几[点号日月]|多少|是否|吗\s*$")
_TEMPORARY_STYLE = re.compile(
    r"(?:这一?轮|本轮|这次|本次).{0,12}(?:叫我|喊我|称呼我|回复(?:最多|不|要|只|时|限制|简短|详细)"
    r"|回答(?:最多|不|要|只|时)|字数|只回|[多少]说|一句话就(?:好|行|够))"
)
_ONE_SENTENCE = re.compile(r"(?:请)?(?:用)?一句话(?:回答|回复|说完)?就(?:好|行|够)(?:了)?")
_ONGOING_REPLY = re.compile(r"(?:以后|今后|每次|平时|平常|默认|长期)(?:$|.{0,12}(?:回复|回答|回我))")
_NAME_ACTION = re.compile(r"叫我|喊我|称呼我|我叫|我的(?:昵称|名字|称呼)(?:是|改为)")
_NAME_LOOKUP = re.compile(r"(?:用|按|记得).{0,12}(?:平时|以前|之前|约定|原来|常用)的?(?:称呼|昵称|名字)"
                          r"|我(?:之前|以前|上次|原来|平时|曾经)?(?:告诉(?:过)?你|说过|提过|约定)?的?(?:称呼|昵称|名字)"
                          r".{0,6}(?:什么|哪个|还记得|记得吗|[？?])|我叫(?:什么|啥)(?:名字)?")


def mentioned_titles(text: str) -> list[str]:
    return list(dict.fromkeys(_TITLE.findall(text)))


def _title_owner(key: str, value: str) -> str:
    """只为以明确标题作主语的属性分配对象，个人偏好继续使用全局键。"""
    if key in {"preferred_name", "reply_length"}:
        return ""
    match = _OWNER.match(value.lstrip())
    return match.group(1) if match else ""


def _reserve(db, user_id: str, turn_id: str, input_hash: bytes, *, live: bool = False) -> MemoryUpdate | None:
    """Caller owns an immediate transaction. No model work under the lock."""
    db.execute("""CREATE TABLE IF NOT EXISTS retired_turns (
        user_id TEXT, turn_id TEXT, PRIMARY KEY(user_id,turn_id))""")
    db.execute("""CREATE TABLE IF NOT EXISTS companion_pending (
        user_id TEXT NOT NULL, turn_id TEXT NOT NULL, input_hash BLOB NOT NULL,
        PRIMARY KEY(user_id,turn_id))""")
    if db.execute("SELECT 1 FROM retired_turns WHERE user_id=? AND turn_id=?", (user_id, turn_id)).fetchone():
        raise DataConflict("这次请求已失效，请重新确认当前意愿")
    if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='memory_turns'").fetchone():
        cached = _read_receipt(db, user_id, turn_id, input_hash, live=live)
        if cached is not None:
            return cached
    db.execute("INSERT OR IGNORE INTO companion_pending VALUES(?,?,?)", (user_id, turn_id, input_hash))
    row = db.execute("SELECT input_hash FROM companion_pending WHERE user_id=? AND turn_id=?",
                     (user_id, turn_id)).fetchone()
    if not row or row[0] != input_hash:
        raise DataConflict("待处理的轮次与本次输入不一致")
    return None


def _repair_calendar(db, state) -> None:
    """Leave the caller in an immediate transaction. Never roll back a cache purge on an old retry."""
    revision = time_repair.repair(db, state.user_id)
    if revision is None:
        return
    db.commit()
    db.execute("BEGIN IMMEDIATE")
    observed = db.execute("SELECT revision FROM companion_controls WHERE user_id=?", (state.user_id,)).fetchone()
    if not observed or observed[0] != revision or getattr(state, "chat_history", None):
        raise DataConflict("旧版日期已隔离，需重新开始本轮")
    mark_revision(db, state.user_id, state.turn_id, revision)


def reserve_turn(path: Database, state, expected_revision: str | None = None, *,
                 now: datetime | None = None) -> None:
    """Bind an unfinished attempt before planning. Never persist private turns."""
    if (not state.user_input.strip() or contains_code(state.user_input)
            or memory_action(state.user_input) or protected(state)):
        return
    if isinstance(path, str):
        from pathlib import Path
        path = Path(path)
    if str(path) == ":memory:":
        raise ValueError("重试回执需跨连接保留")
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(state.user_input.encode("utf-8")).digest()
    with closing(connect(path, timeout=10)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        if expected_revision is not None:
            ensure_controls(db)
            row = db.execute("SELECT revision FROM companion_controls WHERE user_id=?", (state.user_id,)).fetchone()
            if (row[0] if row else "") != expected_revision:
                raise DataConflict("会话版本已变化")
        _repair_calendar(db, state)
        cached = _reserve(db, state.user_id, state.turn_id, digest, live=True)
        settings.bind_window(db, state, settings.moment(now=now), pending=cached is None)


def _read_receipt(
    db: sqlite3.Connection, user_id: str, turn_id: str, input_hash: bytes, *, live: bool = False,
) -> MemoryUpdate | None:
    if db.execute("SELECT 1 FROM retired_turns WHERE user_id=? AND turn_id=?", (user_id, turn_id)).fetchone():
        raise DataConflict("这次重试之前已经清除过记忆")
    row = db.execute(
        "SELECT input_hash, result FROM memory_turns WHERE user_id = ? AND turn_id = ?",
        (user_id, turn_id),
    ).fetchone()
    if row is None:
        return None
    if row[0] != input_hash:
        raise DataConflict("同一用户的 turn_id 已被另一条输入使用")
    update = _UPDATE.validate_json(row[1])
    facts = update["extracted_memories"] + update["retrieved_memories"]
    # Preserve immutable read-only query receipts for direct audit. A
    # receipt involving writes, or ANY receipt entering the live graph,
    # must still match the current projection before it may be used.
    if live or update["extracted_memories"]:
        # A still-current receipt may quote a muted task if that was a direct
        # question. The live graph separately checks the current request before use.
        _verify_facts(db, user_id, facts, direct=True, active_turn=turn_id)
    for item in facts:
        if item.kind == episode_book.KIND:
            episode_book.check_row(db, user_id, item)
            continue
        if not db.execute("""SELECT 1 FROM memory_events WHERE user_id=? AND key=? AND value=?
                           AND source_turn_id=? AND status IN ('current','history')""", (user_id, item.key, item.value, item.source_turn_id)).fetchone():
            raise DataConflict("这次重试引用了已撤回的记忆")
    return update


def _extract(
    state: AgentState, model: BaseChatModel, db: sqlite3.Connection, ablate: str,
) -> tuple[list[MemoryEntity], list[str], list[str]]:
    if state.plan is None:
        raise ValueError("memory_node 需要 planner 提供本轮 plan")
    known_keys = [] if purpose.isolated(state.user_input, ablate) else [row[0] for row in db.execute(
        """SELECT key FROM memory_events WHERE user_id=? AND status='current' AND kind<>'task'
           GROUP BY key ORDER BY max(id) DESC LIMIT 80""", (state.user_id,),
    )]
    payload = {
        "user_input": state.user_input, "plan": state.plan.model_dump(),
        "known_keys": key_privacy.prompt_keys(db,state.user_id,known_keys),
    }
    messages = [
        SystemMessage(content=_MEMORY_PROMPT),
        HumanMessage(content=json.dumps(payload, ensure_ascii=False)),
    ]
    result = model.with_structured_output(MemoryProposal).invoke(messages)
    proposal = MemoryProposal.model_validate(result)
    guard = key_privacy.KeyGuard(state,known_keys,db=db,reserved=(f.key for f in proposal.facts))
    by_key: dict[tuple[str, str], MemoryEntity] = {}
    support_keys = None
    lasting = explicit_scope.standing_support(state.user_input)
    terms = dict.fromkeys(term.strip().lower() for term in proposal.lookup_terms if term.strip())
    clauses: list[str] = []
    temporary: list[str] = []
    durable_clauses: list[str] = []
    for sentence in re.split(r"[。！？!?；;\n]", state.user_input):
        previous = ""
        for clause in (part.strip() for part in re.split(r"[，,]", sentence)):
            if not clause:
                continue
            clauses.append(clause)
            # “一句话就好”默认只限本次；“以后回复时，一句话就好”有明确长期语境。
            if requested_tools(clause) or _TEMPORARY_STYLE.search(clause) or (_ONE_SENTENCE.fullmatch(clause) and not _ONGOING_REPLY.search(previous)):
                temporary.append(clause)
            elif not _NAME_LOOKUP.search(clause):
                durable_clauses.append(clause)
            previous = clause
    # 名称可能本身含疑问词（如《哪吒》）。在标题以外识别用户正在询问的属性。
    title_questions = [c for c in clauses if question_clause(c) or (_TITLE.search(c) and _ASKED_ATTRIBUTE.search(_TITLE.sub("", c)))]
    lookup_name = any(_NAME_LOOKUP.search(c) for c in clauses)
    if lookup_name:
        terms["preferred_name"] = None
    guarded_name = lookup_name or any(_NAME_ACTION.search(c) for c in temporary)
    sentences = re.findall(r"[^。！？!?；;\n]+[？?]?", state.user_input)
    for fact in proposal.facts:
        if not fact.value.strip() or fact.key.startswith("upcoming_task_"):
            continue
        # 有些结构化输出会显式填入空字段。保留用户确实说过的同名字面值。
        if fact.value.strip().casefold() in {"none", "null", "n/a"} and fact.value not in state.user_input:
            continue
        # 模型可能为单轮指令另造键名，或把“只回收到”中的“收”存为姓名。
        # 检查候选原文所在的分句，并允许同一输入的其他分句单独给出长期更正。
        evidence = fact.value.strip().strip("，,。！？!?；;")
        if any(evidence in q or q in evidence for q in title_questions) and not any(
            evidence in c for c in clauses if c not in title_questions
        ):
            continue  # 不把问题作为新事实。原有已提交的卡片仍可在本轮召回。
        if any(evidence in c or c in evidence for c in temporary) and not any(
            evidence in c for c in durable_clauses
        ):
            continue
        if fact.key == "preferred_name" and guarded_name and not any(
            _NAME_ACTION.search(c) and evidence in c for c in durable_clauses
        ):
            continue
        if fact.value not in state.user_input:
            # 模型可能把 plan 中的旧答案误报为本轮事实。只在同一用户、同一键的
            # 已存原文能印证它时按检索处理，保留数据库中的完整措辞及原始轮次。
            prior = db.execute(
                "SELECT 1 FROM companion_all_facts WHERE user_id = ? AND key = ? AND instr(value, ?) > 0",
                (state.user_id, fact.key, fact.value),
            ).fetchone()
            if prior is not None:
                terms[fact.key] = None
            # 当前用户原话无法支持新增或覆盖。继续检查同批的下一条候选。
            continue
        value = fact.value
        sources = [s for s in sentences if evidence and evidence in s]
        if ablate != "scope" and not sources and (timeline.NONFACT.search(value) or re.search(r"[？?]", value)):
            continue
        if (fact.key in {"preferred_name","nickname","user_name","preferred_nickname"}
                and not explicit_scope.allows_name(state.user_input,value)):
            continue
        if fact.key == "preferred_name" and any(
            re.search(r"(?:不(?:要|是|再)?|别|禁止|不用|别再|不许).{0,5}(?:叫|称呼|喊)(?:我)?" + re.escape(evidence), s)
            for s in sources
        ):
            continue
        if ablate != "scope" and sources:
            safe = [s for s in sources if not timeline.NONFACT.search(s)
                    and not re.search(r"[？?]$|(?:谁|什么|怎么|哪[个位里儿家]|多少|是否|吗$)",
                                      re.sub(r"问(?:问)?我.{0,5}(?:什么|怎么|是否)", "", _TITLE.sub("", s)))
                    and not re.search(r"(?:我(?:的)?(?:室友|同学|同事|朋友|家人)|他|她)(?:现在|上次|最近)?(?:很|最|叫|在|喜欢|感到|有点)", s)]
            if not safe and not any(evidence in c and timeline.DURABLE.search(c)
                                    and not timeline.NONFACT.search(c) and not timeline.QUESTION.search(c)
                                    and not re.search("他|她|朋友|室友|同事|同学", c) for c in clauses):
                continue
            if len(safe) == 1 and fact.key not in {"preferred_name", "reply_length"}:
                sentence = safe[0].strip()
                if (len(value) < len(sentence) <= 160 and not requested_tools(sentence)
                        and not any(c in sentence for c in temporary)
                        and (timeline.FEELING.search(value) or re.search("最喜欢|更喜欢", sentence)
                             or re.search(r"(?:不|没|并非).{0,4}" + re.escape(evidence), sentence))):
                    value = sentence
        # A duration in another sentence may describe an unrelated activity.
        # Bind even shorter model spans to their own complete support instruction.
        options = [q for q in lasting if evidence in q or value.strip("。！？ ") == q]
        if timeline.SUPPORT.search(value) and len(options) == 1 and not requested_tools(options[0]):
            if value.strip('。！？ ') != options[0]:
                value = options[0]
            if not re.search("support|comfort", fact.key):
                fact.key = "support_preference"
            if support_keys is None:
                support_keys = support_slots.Keys(db, state.user_id)
            fact.key = support_keys.assign(value, fact.key)
        elif (timeline.SUPPORT.search(value) and not timeline.FEELING.search(value)
              or fact.key in {"support", "support_preference"}
              or fact.key.startswith("support_preference_")):
            # A model-selected field name alone is never an authorization.
            continue
        owner = _title_owner(fact.key, value)
        if not owner:
            # 模型只返回“月桂厅”时，仅在原话中恰有一个可归属的出处时恢复完整分句。
            sources = [c for c in clauses if value in c]
            if len(sources) == 1 and (owner := _title_owner(fact.key, sources[0])):
                value = sources[0]
        safe_key = guard.protect(fact.key,value)
        if safe_key is None:
            continue
        if safe_key != fact.key and fact.key in known_keys and timeline.CORRECTION.search(state.user_input):
            raise DataConflict("更正涉及来源不明的字段，请核对后通过记忆管理处理")
        fact.key = safe_key
        identity = (fact.key, owner)
        if identity in by_key and by_key[identity].value != value:
            raise DataConflict("同一轮为同一个记忆键给出了冲突的值")
        by_key[identity] = MemoryEntity(
            key=fact.key, value=value, source_turn_id=state.turn_id,
        )
    # A model may miss explicit instructions or fail to distinguish their conditions.
    # Do not concatenate unrelated sentences, unknown authors or one-off requests.
    for quote in lasting:
        if (len(quote)>120 or requested_tools(quote) or not re.search(
                r"以后|今后|每次|通常|平时|平常|下次也|默认|长期",quote)
                or any(m.value.strip("。！？ ")==quote and timeline.classify(m.key,m.value)=="support"
                       for m in by_key.values())):
            continue
        if support_keys is None:
            support_keys = support_slots.Keys(db, state.user_id)
        key = guard.protect(support_keys.assign(quote,"support_preference"),quote)
        if key is None:
            continue
        if (key,"") in by_key:
            raise DataConflict("同一条件下有多条不同的支持偏好")
        by_key[key, ""] = MemoryEntity(key=key,value=quote,source_turn_id=state.turn_id)
    facts = list(by_key.values())
    # The order of model proposals is not the user's order of consent.
    # Keep other fields in place and apply an explicit exception or veto
    # only after instructions which precede it in the actual message.
    slots = [i for i, f in enumerate(facts) if timeline.classify(f.key, f.value) == "support"]
    if len(slots) > 1:
        ordered = sorted((facts[i] for i in slots), key=lambda f: state.user_input.rfind(f.value))
        for i, fact in zip(slots, ordered):
            facts[i] = fact
    return facts, list(terms), proposal.important_tasks


def _recall(
    db: sqlite3.Connection, user_id: str, turn_id: str, terms: list[str], user_input: str,
) -> list[MemoryEntity]:
    # 为已保存的长度偏好保留一个位置。本轮新写的值已在 extracted_memories 中。
    preference = db.execute(
        """SELECT m.value,m.source_turn_id FROM memory_facts m
           WHERE m.user_id = ? AND m.key = 'reply_length' AND m.source_turn_id <> ?
           AND EXISTS(SELECT 1 FROM memory_events e WHERE e.user_id=m.user_id AND e.key=m.key
                      AND e.value=m.value AND e.source_turn_id=m.source_turn_id AND e.status='current')""",
        (user_id, turn_id),
    ).fetchone()
    memories: list[MemoryEntity] = []
    if preference is not None:
        memories.append(MemoryEntity(key="reply_length", value=preference[0], source_turn_id=preference[1]))
    # 和词汇检索共用同一预算。用包含书名号的完整原文区分《星桥》和《星桥二期》。
    titles = mentioned_titles(user_input)[:_RECALL_LIMIT]
    if not terms and not titles:
        return memories
    rows_sql = ", ".join(["(?, 0)"] * len(terms) + ["(?, 1)"] * len(titles))
    rows = db.execute(
        f"""
        WITH terms(term, is_title) AS (VALUES {rows_sql})
        SELECT m.key, m.value, m.source_turn_id
          FROM companion_all_facts AS m
          JOIN terms ON (is_title = 1 AND instr(m.value, term) > 0)
                     OR (is_title = 0 AND (m.key = term OR instr(lower(m.value), term) > 0))
         WHERE m.user_id = ? AND m.source_turn_id <> ? AND m.key <> 'reply_length'
           AND EXISTS(SELECT 1 FROM memory_events e WHERE e.user_id=m.user_id AND e.key=m.key
                      AND e.value=m.value AND e.source_turn_id=m.source_turn_id AND e.status='current')
         GROUP BY m.key, m.value, m.source_turn_id
         ORDER BY max(is_title) DESC, max(is_title = 0 AND m.key = term) DESC,
                  sum(is_title = 0) DESC, m.key, m.value
         LIMIT ?
        """,
        (*terms, *titles, user_id, turn_id, _RECALL_LIMIT - len(memories)),
    )
    memories.extend(MemoryEntity(key=key, value=value, source_turn_id=source) for key, value, source in rows)
    return memories


def _save_fact(db: sqlite3.Connection, user_id: str, fact: MemoryEntity) -> None:
    # 遇到旧库中的同名字段时，在本轮写事务里保留其来源并移入对象表。
    old = db.execute("SELECT value, source_turn_id FROM memory_facts WHERE user_id=? AND key=?",
                     (user_id, fact.key)).fetchone()
    if old and (old_owner := _title_owner(fact.key, old[0])):
        db.execute("INSERT INTO memory_title_facts(user_id, title, key, value, source_turn_id) "
                   "VALUES (?,?,?,?,?) ON CONFLICT(user_id,title,key) DO NOTHING",
                   (user_id, old_owner, fact.key, *old))
        db.execute("DELETE FROM memory_facts WHERE user_id=? AND key=?", (user_id, fact.key))
    owner = _title_owner(fact.key, fact.value)
    if owner:
        db.execute("INSERT INTO memory_title_facts(user_id,title,key,value,source_turn_id) VALUES (?,?,?,?,?) "
                   "ON CONFLICT(user_id,title,key) DO UPDATE SET value=excluded.value, source_turn_id=excluded.source_turn_id",
                   (user_id, owner, fact.key, fact.value, fact.source_turn_id))
    else:
        db.execute("INSERT INTO memory_facts(user_id,key,value,source_turn_id) VALUES (?,?,?,?) "
                   "ON CONFLICT(user_id,key) DO UPDATE SET value=excluded.value, source_turn_id=excluded.source_turn_id",
                   (user_id, fact.key, fact.value, fact.source_turn_id))


def _verify_facts(db: sqlite3.Connection, user_id: str, facts: list[MemoryEntity], *, active_turn=None,direct=False) -> None:
    seen: dict[tuple[str, str], str] = {}
    for fact in facts:
        if fact.kind == episode_book.KIND:
            episode_book.check_row(db, user_id, fact)
            continue
        identity = (fact.key, _title_owner(fact.key, fact.value))
        if fact.source_turn_id!=active_turn and (fact.kind=="task" or fact.key.startswith("upcoming_task_")) and care_policy.is_cancelled(
                db,user_id,fact.key,include_withdrawn=not direct,for_recall=direct):
            raise DataConflict("待办已撤销或不再跟进")
        if fact.historical:
            if not db.execute("""SELECT 1 FROM memory_events WHERE user_id=? AND key=? AND value=?
                    AND source_turn_id=? AND status='history' AND event_on=? AND recorded_on=? AND kind=?""",
                    (user_id, fact.key, fact.value, fact.source_turn_id,
                     fact.event_on, fact.recorded_on, fact.kind)).fetchone():
                raise DataConflict("历史记录已纠正或删除")
            continue
        if seen.setdefault(identity, fact.value) != fact.value:
            raise DataConflict("同一对象的同一属性出现矛盾")
        if not db.execute("SELECT 1 FROM companion_all_facts WHERE user_id=? AND key=? AND value=? AND source_turn_id=?",
                          (user_id, fact.key, fact.value, fact.source_turn_id)).fetchone():
            raise DataConflict("事实快照与当前用户记录不一致")
        if fact.recorded_on and not db.execute("""SELECT 1 FROM memory_events
            WHERE user_id=? AND key=? AND value=? AND source_turn_id=? AND recorded_on=? AND event_on=?
            AND status='current' AND kind=?""", (user_id, fact.key, fact.value, fact.source_turn_id,
                                                 fact.recorded_on, fact.event_on, fact.kind)).fetchone():
            raise DataConflict("当前记录的时间或类型已改变")


def _solicited_task(state: AgentState) -> bool:
    # Opting out of follow-ups is distinct from asking about one's own plan.
    text=state.user_input
    return bool(not purpose.isolated(text) and (
        purpose.personal_probe(text) or (state.plan and state.plan.personal_fact_query and
        (timeline.QUESTION.search(text) or re.search("原话|告诉我|回忆|查查|帮我看|提过",text)))))


def _visible_after_mute(db, state, item, care, direct):
    if item.kind != "task":
        return True
    if care_policy.is_cancelled(db,state.user_id,item.key,include_withdrawn=False,for_recall=True):
        return False
    if care and not care_policy.is_cancelled(db,state.user_id,item.key,for_recall=True):
        return True
    if not direct:
        return False
    # Only unlock a muted topic explicitly named in the current question.
    # A model-produced lookup term or an unrelated autobiographical question
    # cannot by itself make the old task visible.
    return bool(care_policy.topics(state.user_input) & care_policy.topics(item.value))


def verify_snapshot(path: Database, state: AgentState, facts: list[MemoryEntity], *, now: datetime | None = None) -> None:
    """Revalidate provenance before review; concurrent corrections invalidate the draft."""
    with closing(connect(path)) as db:
        db.execute("BEGIN")
        if state.stored_turn and not db.execute(
                "SELECT 1 FROM memory_turns WHERE user_id=? AND turn_id=? AND input_hash=?",
                (state.user_id,state.turn_id,hashlib.sha256(state.user_input.encode("utf-8")).digest())).fetchone():
            raise DataConflict("本轮回执已失效")
        settings.verify(db, state, settings.moment(now=now))
        _verify_facts(db, state.user_id, facts, active_turn=state.turn_id,
                      direct=_solicited_task(state))
        for receipt in state.tool_receipts:
            row = db.execute("SELECT receipt FROM companion_tools WHERE user_id=? AND turn_id=? AND name=?",
                             (state.user_id, state.turn_id, receipt.name)).fetchone()
            if row is None or json.loads(row[0]) != receipt.model_dump():
                raise DataConflict("工具回执与持久化记录不一致")


def initialize_store(db, *, include_settings=False):
    """Initialize an open, idle connection before opening a write transaction."""
    db.execute("PRAGMA foreign_keys=ON")
    db.executescript("""
        CREATE TABLE IF NOT EXISTS memory_facts (
            user_id TEXT NOT NULL, key TEXT NOT NULL, value TEXT NOT NULL,
            source_turn_id TEXT NOT NULL, PRIMARY KEY (user_id, key)
        );
        CREATE TABLE IF NOT EXISTS memory_turns (
            user_id TEXT NOT NULL, turn_id TEXT NOT NULL, input_hash BLOB NOT NULL,
            result BLOB NOT NULL, PRIMARY KEY (user_id, turn_id)
        );
        CREATE TABLE IF NOT EXISTS memory_title_facts (
            user_id TEXT NOT NULL, title TEXT NOT NULL, key TEXT NOT NULL, value TEXT NOT NULL,
            source_turn_id TEXT NOT NULL, PRIMARY KEY (user_id, title, key)
        );
        CREATE TABLE IF NOT EXISTS companion_tasks (
            user_id TEXT NOT NULL, key TEXT NOT NULL, due_on TEXT NOT NULL, delivered_turn TEXT,
            cancelled INTEGER NOT NULL DEFAULT 0, PRIMARY KEY(user_id,key)
        );
        CREATE TABLE IF NOT EXISTS companion_tools (
            user_id TEXT NOT NULL, turn_id TEXT NOT NULL, name TEXT NOT NULL, receipt TEXT NOT NULL,
            PRIMARY KEY(user_id,turn_id,name)
        );
        CREATE VIEW IF NOT EXISTS companion_all_facts AS
            SELECT user_id, key, value, source_turn_id FROM memory_facts UNION ALL
            SELECT user_id, key, value, source_turn_id FROM memory_title_facts;
    """ + timeline.SCHEMA + (settings.SCHEMA if include_settings else "") + """
        CREATE INDEX IF NOT EXISTS active_support ON memory_events(user_id,event_on,id)
        WHERE kind='support' AND status='current' AND owner='';
    """)
    ensure_controls(db)
    if not db.execute("SELECT 1 FROM memory_schema WHERE version=1").fetchone():
        with db:
            db.execute("BEGIN IMMEDIATE")
            timeline.migrate(db, _title_owner)


def process_memory_turn(state: AgentState, model: BaseChatModel, database_path: Database,
                        today: date | None = None, *, ablate: str = "", now: datetime | None = None,
                        book: episode_book.Policy | None = None) -> MemoryUpdate:
    """模型在事务外运行，提交时核对首次登记的轮次。

    纯查询按原轮次重放的是当时的只读快照。不能直接将它当作当前状态。
    完整聊天图在规划前用 reserve_turn 核验，写稿与审查前另用 verify_snapshot。
    """
    if not state.user_input.strip():
        raise ValueError("memory_node 需要非空的 user_input")
    if str(database_path) == ":memory:":
        raise ValueError("重试回执需跨连接保留，请为 memory_db 指定 SQLite 文件路径")
    user_id, turn_id = state.user_id, state.turn_id
    now = settings.moment(today, now)
    today = now.date()
    if contains_code(state.user_input) or memory_action(state.user_input) or protected(state):
        return {"extracted_memories": [], "retrieved_memories": []}
    ops = settings.changes(state, now)
    input_hash = hashlib.sha256(state.user_input.encode("utf-8")).digest()
    database_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(connect(database_path, timeout=10, isolation_level=None)) as db:
        initialize_store(db, include_settings=bool(ops))
        def control():
            return db.execute("SELECT revision,care FROM companion_controls WHERE user_id=?", (user_id,)).fetchone() or ("", 1)
        with db:
            db.execute("BEGIN IMMEDIATE")
            _repair_calendar(db, state)
            episode_book.ensure_mode(db, user_id, book, turn_id)
            revision, care = control()
            cached = _reserve(db, user_id, turn_id, input_hash)
            issued = settings.bind_window(db, state, now, pending=cached is None)
            if cached is not None:
                return cached
            if issued != now:
                ops = settings.changes(state,issued)

        episode_data = []
        episode_recall = []
        edit = adjacent_edit.proposal(state, book=book, ops=ops)
        if book is None:
            literal = None if edit or ops else adjacent_edit.extract(state)
            if edit:
                extracted, terms, proposed_tasks = [], [edit.noun] if edit.noun else [], []
            elif literal is not None:
                extracted, terms, proposed_tasks = literal, [], []
            else:
                extracted, terms, proposed_tasks = _extract(state, model, db, ablate)
        else:
            # Select outside write locks. Even if another page changes the
            # eligible pool, only the original snapshot may be committed.
            extracted, terms, proposed_tasks = [], [], []
            if not episode_book.expose_current_only(state.user_input):
                episode_data = episode_book.pool(db, user_id, today)
                episode_recall = episode_book.recall(episode_data, state.user_input, book)
        extracted = settings.admit(extracted, state, ops)
        tasks = (upcoming_tasks(state.user_input, turn_id, today, proposed_tasks)
                 if care and not settings.disclaimed(state.user_input) else [])
        tasks = list({task.key: task for task in tasks}.values())
        for task in tasks:
            # Activity clauses drop punctuation; a model may return it. Do
            # not let a second, ordinary fact bypass expiration or cancellation.
            extracted = [m for m in extracted if m.key.startswith("upcoming_task_")
                         or m.value.strip(" ，,。！？!?；;\n") not in task.quote]
            extracted.append(MemoryEntity(key=task.key, value=task.quote, source_turn_id=turn_id))

        with db:
            db.execute("BEGIN IMMEDIATE")
            if control()[0] != revision:
                raise DataConflict("记忆设置已更改")
            if book and not episode_book.expose_current_only(state.user_input):
                if episode_data != episode_book.pool(db, user_id, today):
                    raise DataConflict("续聊资料在检索时发生了变更。")
            cached = _read_receipt(db, user_id, turn_id, input_hash)
            if cached is not None:
                return cached
            # Consuming this attempt and all memory updates are atomic. In
            # particular a correction must not retire its own in-flight ID.
            consumed = db.execute("""DELETE FROM companion_pending
                WHERE user_id=? AND turn_id=? AND input_hash=?""", (user_id, turn_id, input_hash))
            if consumed.rowcount != 1:
                raise DataConflict("待处理的轮次已失效")
            before_write = db.total_changes
            authored = []
            if book:
                text = episode_book.admitted(state, ops=ops, task=bool(tasks))
                authored = episode_book.commit(db, state, today, text)
            support_slots.reconcile(db, user_id)
            setting_receipt = settings.commit(db, state, ops, now, extracted)
            if not settings.disclaimed(state.user_input):
                owner_text = "。".join(settings.own_regions(state.user_input))
                owned = state.model_copy(update={"user_input":owner_text}) if owner_text != state.user_input else state
                if owner_text:
                    explicit_scope.withdraw_name(db, owned)
                    retire_task(db, owned, today, scoped_care=any(op.slot == "care" for op in ops))
            for task in tasks:
                db.execute("INSERT OR IGNORE INTO companion_tasks(user_id,key,due_on) VALUES(?,?,?)",
                           (user_id, task.key, task.due_on))
            if any(timeline.CORRECTION.search(f.value) for f in extracted) or timeline.CORRECTION.search(state.user_input):
                db.execute("PRAGMA secure_delete=ON")
            for fact in extracted:
                if timeline.append(db, state, _title_owner(fact.key, fact.value), fact, today, batch=extracted,
                                   setting_correction=settings.corrects_default(fact,ops,state.user_input)):
                    _save_fact(db, user_id, fact)
            if edit and edit.value:
                extracted = adjacent_edit.commit(db, state, edit, today)
                for fact in extracted:
                    _save_fact(db, user_id, fact)
            if any(f.kind == "support" for f in extracted):
                support_slots.reconcile(db, user_id)
                # A later veto in this same turn may just have demoted an
                # earlier offer. Bind its retry receipt to the final status.
                prior = {r[0] for r in db.execute("""SELECT key FROM memory_events
                    WHERE user_id=? AND source_turn_id=? AND kind='support' AND status='history'""",
                    (user_id, turn_id))}
                for fact in extracted:
                    if fact.kind == "support" and fact.key in prior:
                        fact.historical = True
            if tasks:
                care_policy.sync_withdrawn(db,user_id)
            settings.keep_window(db, state, issued, ops)
            settings.receipt(db, state, setting_receipt)
            if (current_revision := control()[0]) != revision:
                mark_revision(db, user_id, turn_id, current_revision)
            if db.total_changes != before_write:
                retire_pending(db, user_id)
            recalled = None
            if edit:
                recalled = [] if edit.value else adjacent_edit.lookup(db, state, edit, today)
            if recalled is None:
                initial = _recall(db, user_id, turn_id, terms, state.user_input)
                recalled = timeline.enrich(db, state, terms, mentioned_titles(state.user_input)[:5],
                                           initial, today, ablate)
            direct = _solicited_task(state)
            recalled = [r for r in recalled if explicit_scope.permit_recall(state.user_input,r)
                        and _visible_after_mute(db,state,r,care,direct)]
            recalled = support_slots.for_current_turn(db, state, recalled)
            recalled = settings.relevant(db, state, now, ops, recalled)
            if book:
                recalled = episode_recall
                extracted.extend(authored)
            # 本轮写入已包含在 extracted 中。
            update: MemoryUpdate = {
                "extracted_memories": extracted,
                "retrieved_memories": recalled,
            }
            db.execute(
                "INSERT INTO memory_turns (user_id, turn_id, input_hash, result) VALUES (?, ?, ?, ?)",
                (user_id, turn_id, input_hash, _UPDATE.dump_json(update)),
            )
        return update
