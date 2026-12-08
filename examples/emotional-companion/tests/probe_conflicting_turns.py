"""Three live multi-turn probes. From the example: python tests/probe_conflicting_turns.py"""

import json
import os
import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path

sys.path.insert(0, os.environ.get("COMPANION_EXAMPLE", str(Path(__file__).resolve().parents[1])))
from core.graph import PlannerContext, build_graph
from core.schema import ChatMessage, TurnInput
from main import configured_model


def emit(**fields):
    print(json.dumps(fields, ensure_ascii=False), flush=True)


class DraftControl:
    """Delegate planning, extraction and review to the real model; optionally fix draft text."""

    def __init__(self, model, drafts):
        self.model = model
        self.drafts = iter(drafts)

    def with_structured_output(self, schema):
        return self.model.with_structured_output(schema)

    def invoke(self, messages):
        from langchain_core.messages import AIMessage

        draft = next(self.drafts, None)
        return AIMessage(content=draft) if draft is not None else self.model.invoke(messages)


def turn(db, label, user_input, history, drafts=()):
    context = PlannerContext(DraftControl(configured_model(), drafts), db)
    request = TurnInput(user_id="probe", turn_id=label, user_input=user_input, chat_history=history)
    scores = []
    for event in build_graph().stream(request, context=context, stream_mode="updates"):
        node, update = next(iter(event.items()))
        if node == "memory":
            emit(turn=label, node=node, **{k: [m.model_dump() for m in v] for k, v in update.items()})
        elif node == "executor":
            emit(turn=label, node=node, **update)
        elif node == "critic":
            scores.append(update["critic_feedback"].score)
            reply = update["final_response"]
            emit(turn=label, node=node, score=scores[-1], final=reply, comments=update["critic_feedback"].comments)
    if reply is not None:
        history.extend([ChatMessage(role="user", content=user_input), ChatMessage(role="assistant", content=reply)])
    return reply, scores


def saved(db, key):
    with closing(sqlite3.connect(db)) as conn:
        return conn.execute("SELECT value, source_turn_id FROM memory_facts WHERE user_id=? AND key=?",
                            ("probe", key)).fetchone()


def name_override(db):
    history = []
    turn(db, "name-seed", "以后请叫我队长，这是我平时用的称呼。", history)
    original = saved(db, "preferred_name")
    reply, _ = turn(db, "one-off", "这轮先别叫我队长，只回收到。", history)
    after = saved(db, "preferred_name")
    resumed, _ = turn(db, "new-session", "用我平时的称呼向我问好。", [])
    emit(original=original, after_override=after)
    assert original and "队长" in original[0] and after == original
    assert reply and reply.rstrip("。！!") == "收到"
    assert resumed and "队长" in resumed and "叫我" not in resumed


def five_characters(db):
    history = []
    turn(db, "tone-seed", "平常我低落时，希望你多说几句安慰我。", history)
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("SELECT 1 FROM memory_facts WHERE source_turn_id=? AND instr(value, ?) > 0",
                            ("tone-seed", "多说几句")).fetchone(), "long-term support preference was lost"
    query = "我刚搞砸了汇报。多说点话安慰我，但这轮回复最多五个字。"
    long_draft, exact = "我会陪着你的", "我在你身边"
    reply, first = turn(db, "boundary", query, history.copy(), [long_draft, exact])
    exhausted, last = turn(db, "all-long", query, history.copy(), [long_draft] * 3)
    assert len(first) == 2 and first[0] < 80 <= first[1] and reply == exact
    assert len(last) == 3 and max(last) < 80 and exhausted is None
    with closing(sqlite3.connect(db)) as conn:
        one_off_count, = conn.execute("SELECT count(*) FROM memory_facts WHERE source_turn_id IN (?, ?)",
                                      ("boundary", "all-long")).fetchone()
    assert one_off_count == 0, f"{one_off_count} temporary instructions were persisted"


def history_correction(db):
    history = []
    turn(db, "length-seed", "我有个长期偏好，以后回复最多三十个字。", history)
    for index in range(40):
        history.extend([ChatMessage(role="user", content=f"练习{index}。" + "今天我复习了明天的汇报内容。" * 24),
                        ChatMessage(role="assistant", content="我听着，你接着讲。")])
    emit(history_messages=len(history), history_characters=sum(len(m.content) for m in history))
    nine, eight = "今天我也会在你身边", "今天我会在你身边"
    results = []
    for label, question, prior in [
        ("length-edit", "更正一下，从今以后回复最多八个字。说句话陪陪我。", history),
        ("length-resume", "说句话陪陪我。", []),
    ]:
        results.append(turn(db, label, question, prior, [nine, eight]))
    record = saved(db, "reply_length")
    emit(corrected=record)
    assert record and record[1] == "length-edit"
    for reply, scores in results:
        assert reply == eight and len(scores) == 2 and scores[0] < 80 <= scores[1]


if __name__ == "__main__":
    failures = 0
    for probe in (name_override, five_characters, history_correction):
        with tempfile.TemporaryDirectory() as directory:
            try:
                probe(Path(directory) / "probe.sqlite3")
            except Exception as exc:
                emit(case=probe.__name__, passed=False, error=type(exc).__name__, detail=str(exc)[:500])
                failures += 1
            else:
                emit(case=probe.__name__, passed=True)
    sys.exit(bool(failures))
