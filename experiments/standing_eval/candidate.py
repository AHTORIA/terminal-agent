"""Replay through the shipped LangGraph and observe its settings channel.

The generated text is only a transport fixture. It does not parse an intent,
update settings, see labels, read other profiles, or score the replies.
"""
from __future__ import annotations
from contextlib import closing
from datetime import datetime
from functools import lru_cache
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from uuid import uuid4

HERE = Path(__file__).resolve().parents[2] / "examples" / "emotional-companion"
sys.path.insert(0, str(HERE))
from core import graph, management, settings, storage, support
from core.schema import ChatMessage, TurnInput
from langchain_core.messages import AIMessage

if Path(graph.__file__).resolve().parent != HERE / "core":
    raise RuntimeError("Run adapter in its own interpreter")


class FixedGenerator:
    def with_structured_output(self, schema):
        def respond(messages):
            return {
                "ResponsePlan": dict(intent="交谈", tone="自然", steps=["回应用户"], care_scope="open_chat"),
                "MemoryProposal": dict(facts=[], lookup_terms=[]),
                "DraftAssessment": dict(base_score=100, Fact_Accuracy=10, fact_claims=[],
                                        comments="通过", max_characters=None),
            }[schema.__name__]
        return SimpleNamespace(invoke=respond)

    def invoke(self, messages):
        prompt = messages[0].content
        if support.GUIDE["ask"] in prompt:
            return AIMessage(content="你希望我怎样陪你？")
        if support.GUIDE["action"] in prompt:
            return AIMessage(content="可以先写下最想做的一件事。")
        return AIMessage(content="我在听。")


@lru_cache(maxsize=1)
def build():
    return graph.build_graph()


class Profile:
    def __init__(self):
        self.root = TemporaryDirectory(prefix="echo-policy-")
        self.db = Path(self.root.name) / "fresh.sqlite3"
        self.uid = uuid4().hex
        self.history = []
        self.delivered = self.invoked = self.management_routes = 0
        self.last_reply = ""

    def close(self):
        self.history.clear()
        self.root.cleanup()

    def persistent(self, at):
        if not self.db.exists():
            return {}, {}
        with closing(storage.connect(self.db)) as db:
            db.execute("BEGIN")
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name='companion_settings'").fetchone():
                return {}, {}
            defaults, timed = settings.layers(db, self.uid, at)
        return ({s:r.value for s,r in defaults.items()},
                {s:dict(value=r.value, until=r.end.isoformat()) for s,r in timed.items()})

    def step(self, text, now, new_session):
        if new_session:
            # No survivor except the SQLite file and the authenticated principal.
            self.history.clear()
            self.last_reply = ""
        at = datetime.fromisoformat(now)
        if management.memory_action(text) or management.contains_code(text):
            self.management_routes += 1
            base, timed = self.persistent(at)
            return dict(base=base, timed=timed, corrected=False,
                        active={**base, **{k:v["value"] for k,v in timed.items()}})
        turn = TurnInput(user_id=self.uid, turn_id=uuid4().hex, user_input=text,
                         chat_history=list(self.history), off_record=management.private_turn(text))
        revision = management.get_revision(self.db, self.uid)
        ctx = graph.PlannerContext(model=FixedGenerator(), memory_db=self.db, now=at,
                                   today=at.date(), session_revision=revision)
        chosen, reply = None, None
        self.invoked += 1
        for event in build().stream(turn, context=ctx, stream_mode="updates"):
            if "memory" in event:
                chosen = event["memory"].get("settings")
            if "critic" in event:
                reply = event["critic"]["final_response"]
        latest, mine = management.revision_for(self.db, self.uid, turn.turn_id)
        if latest != revision:
            self.history.clear()
            if not mine:
                raise RuntimeError("Unauthorised revision")
        if reply:
            self.delivered += 1
            if not (turn.off_record or graph.explicit_scope.isolate(text)):
                self.history.extend([ChatMessage(role="user", content=text), ChatMessage(role="assistant", content=reply)])
        self.last_reply = reply
        base, timed = self.persistent(at)
        confirmed = bool(chosen and chosen.correction and reply and
                         reply.startswith(settings.confirmation(SimpleNamespace(settings=chosen))))
        return dict(base=base, timed=timed, active=chosen.active if chosen else {}, corrected=confirmed)


def factory():
    return Profile()
