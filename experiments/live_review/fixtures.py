"""All utterances are invented. No provider client or existing profile."""

from contextlib import closing, redirect_stdout
from datetime import date
import io
import json
import sqlite3
from types import SimpleNamespace
from unittest.mock import patch

from langchain_core.messages import AIMessage

from core import graph, management, memory
from core.schema import AgentState, ChatMessage, DataConflict, ResponsePlan, TurnInput

DAY = date(2026, 2, 10)
PLAN = ResponsePlan(intent="回应", steps=["回应"], tone="自然", care_scope="open_chat")
WORLD = "synth"


class Offline:
    def __init__(self, facts=(), terms=(), draft="我在听。", recall=False):
        self.facts = facts
        self.terms = terms
        self.draft = draft
        self.recall = recall
        self.calls = []

    def with_structured_output(self, kind):
        def fn(messages):
            item = json.loads(messages[-1].content)
            stage = kind.__name__
            self.calls.append((stage, item))
            if stage == "ResponsePlan":
                return PLAN.model_copy(update=dict(personal_fact_query=self.recall))
            if stage == "MemoryProposal":
                return dict(facts=[dict(key=k, value=v) for k, v in self.facts], lookup_terms=self.terms)
            if stage == "RecallSelection":
                return dict(index=0, quote=item["records"][0]["value"])
            if stage == "DraftAssessment":
                return dict(base_score=94, Fact_Accuracy=10, fact_claims=[], max_characters=None,
                            comments="合成审稿总是放行")
            if stage == "SupportLine":
                return dict(empathy="我在听。")
            raise AssertionError(stage)
        return SimpleNamespace(invoke=fn)

    def invoke(self, messages):
        self.calls.append(("writer", json.loads(messages[-1].content)))
        return AIMessage(content=self.draft)


def graph_turn(db, turn, text, model=None, history=()):
    data = TurnInput(user_id=WORLD, turn_id=turn, user_input=text, chat_history=history)
    context = graph.PlannerContext(model or Offline(), db, today=DAY)
    return graph.build_graph().invoke(data, context=context)["final_response"]


def memory_turn(db, turn, text, facts=(), terms=(), today=DAY):
    data = AgentState(user_id=WORLD, turn_id=turn, user_input=text, plan=PLAN)
    return memory.process_memory_turn(data, Offline(facts, terms), db, today)


def rows(db):
    return management.list_memories(db, WORLD)


def tasks(db):
    with closing(sqlite3.connect(db)) as sql:
        return sql.execute("SELECT due_on,cancelled,delivered_turn FROM companion_tasks ORDER BY due_on").fetchall()


def recent(value):
    return [ChatMessage(role="user", content=value), ChatMessage(role="assistant", content="收到。")]


class Alias(Offline):
    """Only derive an identifier from the previous stage's actual inputs."""

    def with_structured_output(self, kind):
        if kind.__name__ not in ("ResponsePlan", "MemoryProposal"):
            return super().with_structured_output(kind)

        def invoke(messages):
            stage = kind.__name__
            data = json.loads(messages[-1].content)
            self.calls.append((stage, data))
            if stage == "ResponsePlan":
                old = (data["chat_history"] or [{"content": ""}])[0]["content"]
                return PLAN.model_copy(update={"intent": "联系先前工作地点：" + old})
            suffix = "_mira47" if "Mira47" in data["plan"]["intent"] else ""
            return dict(facts=[dict(key="commute" + suffix, value=data["user_input"])], lookup_terms=[])
        return SimpleNamespace(invoke=invoke)


class Music(Offline):
    """The tool tries to copy a visible utterance. It cannot conjure the old value."""

    def bind_tools(self, tools, tool_choice):
        def invoke(messages):
            data = json.loads(messages[-1].content)
            self.calls.append(("bind", data))
            old = (data.get("chat_history") or [{"content": "平静"}])[0]["content"]
            call = dict(id="x", name="play_music", args=dict(mood=old))
            return AIMessage(content="", tool_calls=[call])
        return SimpleNamespace(invoke=invoke)


def music_case(db, *, edit=False):
    from web_music import player_reply

    old = "我在紫藤里上班，最近很紧张。"
    request = "给我放一首轻音乐吧。"
    if player_reply(request, None) is not None:
        raise AssertionError("This request no longer enters the normal web graph")
    memory_turn(db, "s", old, [("work", old)])
    model = Music()
    try:
        reply = graph_turn(db, "t", request, model, recent(old))
    except DataConflict:
        reply = "DataConflict"
    before = "紫藤里" in repr([r["value"] for r in rows(db) if r["key"] == "play_music"])
    if edit:
        management.correct_memory(db, WORLD, "s", "我在榕巷上班，最近很紧张。", today=DAY)
    elif management.forget(db, WORLD, "s") != 1:
        raise AssertionError("Did not remove exactly the source event")
    return dict(reply=reply, copied_before=before, visible_after="紫藤里" in repr(rows(db)),
                tool_stages=[k for k, _ in model.calls])


def alias_case(db):
    old = "我在Mira47上班。"
    memory_turn(db, "s", old, [("work", old)])
    graph_turn(db, "t", "那里离车站很近。", Alias(), recent(old))
    if management.forget(db, WORLD, "s") != 1:
        raise AssertionError("Missing source")
    post = rows(db)
    model = Offline()
    graph_turn(db, "v", "你好。", model)
    keys = [v["known_keys"] for k, v in model.calls if k == "MemoryProposal"]
    return dict(visible_after="mira47" in repr(post).lower(), sent_after="mira47" in repr(keys).lower(),
                kept_user_fact=any(r["value"] == "那里离车站很近。" for r in post), n_extractions=len(keys))


def cli_case(db):
    import main

    old = "我喜欢雨松"
    model = Offline(facts=[("hobby", old)])

    def typed():
        yield old
        if management.forget(db, WORLD) != 1:
            raise AssertionError("Expected one source before simulated external deletion")
        model.calls.clear()
        model.facts = ()
        yield "你好。"
        yield "/exit"

    with patch.object(main, "configured_model", return_value=model), \
            patch("builtins.input", side_effect=typed()), redirect_stdout(io.StringIO()):
        status = main.main(["--user-id", WORLD, "--db", str(db)])
    if status != 0 or not model.calls:
        raise AssertionError("CLI did not complete")
    return dict(sent_after=[key for key, value in model.calls if old in repr(value)])


class Interleave(Offline):
    def __init__(self, db, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.db = db
        self.called = 0

    def invoke(self, messages):
        out = super().invoke(messages)
        if not self.called:
            if management.forget(self.db, WORLD, "s") != 1:
                raise AssertionError("no deletion")
            self.called += 1
        return out


def midwrite_case(db, terms):
    old = "我喜欢雨松。"
    memory_turn(db, "s", old, [("hobby", old)])
    model = Interleave(db, terms=terms)
    try:
        reply = graph_turn(db, "w", "你好。", model, recent(old))
    except DataConflict:
        reply = None
    if model.called != 1:
        raise AssertionError("hook skipped")
    return dict(published=reply is not None,
                forwarded=any(tag == "DraftAssessment" and old in repr(payload)
                              for tag, payload in model.calls),
                active=bool(rows(db)))


def web_case(*, profile_on=True, interrupt=False):
    """Use the repo's isolated encrypted profile harness, recording no identifiers."""
    import test_web_profiles as web

    case = web.ProfileTests()
    try:
        case.setUp()
        page = case.page()
        if profile_on:
            case.create(page)
        old = "我喜欢绿茶"
        corrected = "我喜欢红茶，更正一下。"
        case.send(page, old)
        first_n = len(page.session_state["history"])
        case.model.requests.clear()
        outcome = TimeoutError() if interrupt else case.model.invoke
        with patch.object(case.model, "invoke", side_effect=outcome) as writer:
            page.chat_input[0].set_value(corrected).run()
        case.assertFalse(page.exception)
        if interrupt and writer.call_count != 1:
            raise AssertionError("The interruption did not occur at the writer")
        failure = bool(page.session_state["failure"])
        pending = bool(page.session_state["pending"])
        retry = any(b.key == "retry" and not b.disabled for b in page.button)
        requests = [r for r in case.model.requests if r.get("user_input") == corrected]
        if retry and interrupt:
            page.button(key="retry").click().run()
            case.assertFalse(page.exception)
        history = list(page.session_state["history"])
        db = page.session_state["profile"].database if profile_on else page.session_state["transient"]
        records = web.app.management.list_memories(db, page.session_state["visitor"])
        case.model.requests.clear()
        case.send(page, "你好。")
        return dict(initial_messages=first_n, roles=[m.role for m in history], pending=pending, retry=retry,
                    displayed=any(m.role == "assistant" for m in history[-1:]) and "绿茶" not in repr(history),
                    new_in_db=any("红茶" in r["value"] and r["status"] == "current" for r in records),
                    previous_in_db="绿茶" in repr(records), failed=failure,
                    reviewed=any("draft_response" in r for r in requests),
                    previous_in_postwrite_requests=sum("绿茶" in repr(r) for r in requests[2:]),
                    previous_next_turn="绿茶" in repr(case.model.requests))
    finally:
        case.doCleanups()
