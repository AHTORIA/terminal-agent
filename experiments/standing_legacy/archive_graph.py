"""Public R30 adapter for the archived Echo graph with a fixed, local generation fixture.

Set R30_LEGACY_HOME to an exported examples/emotional-companion directory.
The adapter imports no benchmark or reference policy. Each synthetic profile is disposable.
"""
from __future__ import annotations

from contextlib import closing
from datetime import datetime
from functools import lru_cache
from hashlib import sha256
import importlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from uuid import uuid4

CORE_SHA = "f22b8c63a1c27f2e1ff82d7b7a104401cf8a42ab5efe283453d5caed1f4f3823"
SCOPE = "_echo_r30_" + CORE_SHA[:16]
USER = "synthetic"
SUPPORT = {"listen": "listen", "action": "advice"}


def verify(home):
    core = Path(home).resolve() / "core"
    files = sorted(core.iterdir(), key=lambda f: f.name)
    if len(files) != 33 or core.is_symlink() or any(
            f.is_symlink() or f.suffix != ".py" or not f.is_file() for f in files):
        raise ValueError("Expected a clean archive containing exactly 33 core source files")
    fingerprint = sha256(b"".join(f.name.encode() + b"\0" + sha256(f.read_bytes()).digest()
                                  for f in files)).hexdigest()
    if fingerprint != CORE_SHA:
        raise ValueError("Archived graph fingerprint mismatch")
    return core


@lru_cache(maxsize=1)
def load(home):
    core = verify(home)
    # Keep archive imports isolated from the current product checkout. Require
    # a clean, bytecode-free export so that every imported module was verified.
    if not sys.dont_write_bytecode:
        raise RuntimeError("Use python -B with the archived graph")
    for name in tuple(os.environ):
        if name.upper().startswith(("LANGCHAIN_", "LANGSMITH_", "OPENAI_", "ECHO_")):
            os.environ.pop(name)
    spec = importlib.util.spec_from_file_location(SCOPE, core / "__init__.py",
                                                  submodule_search_locations=[str(core)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[SCOPE] = module
    spec.loader.exec_module(module)
    modules = ("graph", "schema", "memory", "management", "explicit_scope", "support",
               "timeline", "purpose", "care", "grounding")
    old = SimpleNamespace(**{k: importlib.import_module(f"{SCOPE}.{k}") for k in modules})
    old.app = old.graph.build_graph()
    return old


def reply_length(old, clause):
    """Decode only archived reply-style vocabulary. Leave ambiguous quantities unset."""
    if not old.management._same_scope("reply_length", "fact", "", clause):
        return None
    # Both literals appear in memory._TEMPORARY_STYLE and the critic prompt.
    if "简短" in clause and "详细" not in clause:
        return "short"
    if "详细" in clause and "简短" not in clause:
        return "long"
    return None


def proposals(old, text):
    """Use candidate spans accepted by the old product's own guards. No reference slots."""
    scope = old.explicit_scope
    facts = {}
    for clause in re.split(r"[，,。;；!?！？\n]", text):
        for marker in re.finditer(scope._NAME, clause):
            name = scope._clean(scope._POLITE.sub("", clause[marker.end():]))
            if name and scope.allows_name(text, name):
                facts["preferred_name"] = name
    for sentence in re.split(r"[。;；!?！？\n]", text):
        if (scope._LOCAL.search(sentence) or old.timeline.NONFACT.search(sentence)
                or not (scope._ROUTINE.search(sentence) or scope._CONFIRMED.search(sentence))):
            continue
        for clause in old.support._authored_clauses(sentence):
            if reply_length(old, clause):
                facts["reply_length"] = clause
    offers = old.explicit_scope.standing_support(text)
    if len(offers) == 1:
        facts["support_preference"] = offers[0]
    return dict(facts=[dict(key=k, value=v) for k, v in facts.items()],
                lookup_terms=["preferred_name", "reply_length", "support_preference"])


class FixedGenerator:
    """A deterministic test double for the graph's language model only."""
    def __init__(self, old):
        self.old = old
        self.used = {}
        self.draft = None

    def with_structured_output(self, schema):
        def respond(messages):
            if schema is self.old.schema.ResponsePlan:
                return schema(intent="回应当前话题", tone="平和", steps=["回应用户"], care_scope="open_chat")
            if schema is self.old.memory.MemoryProposal:
                raw = json.loads(messages[-1].content)["user_input"]
                return schema(**proposals(self.old, raw))
            if schema is self.old.grounding.RecallSelection:
                return schema(index=None, quote="")
            if schema in (self.old.graph.DraftAssessment, self.old.graph.VenueAssessment):
                extra = dict(venue_claims=[]) if schema is self.old.graph.VenueAssessment else {}
                return schema(Fact_Accuracy=10, fact_claims=[], max_characters=None, base_score=100,
                              comments="固定生成器，保留程序核验。", **extra)
            raise ValueError("Unexpected archived graph call")
        return SimpleNamespace(invoke=respond)

    def invoke(self, messages):
        from langchain_core.messages import AIMessage
        system, body = messages[0].content, json.loads(messages[-1].content)
        self.used = {}
        if "required_reply" in body:
            self.draft = body["required_reply"]
            return AIMessage(content=self.draft)
        # Executor appends this guide only after selecting its own policy.
        mode = next((k for k, v in self.old.support.GUIDE.items()
                     if v in system or v == body.get("support_action")), "")
        if mode in SUPPORT:
            self.used["support"] = SUPPORT[mode]
        for clause in self.old.support._authored_clauses(body["user_input"]):
            if length := reply_length(self.old, clause):
                self.used["length"] = length
        if mode == "ask":
            text = "你希望我怎样陪你？"
        elif mode == "action":
            text = "可以先写下最想做的一件事。"
        else:
            text = "我在听。"
        if self.used.get("length") == "long":
            text += "我们可以按你的节奏，从你关心的那部分开始，一次只聊一点，把各个部分慢慢说清。"
        self.draft = text
        return AIMessage(content=text)


def stored(old, path):
    """Read the original SQLite facts and standing vetoes. Never infer consent from defaults."""
    if not path.exists():
        return {}
    selected = {}
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='memory_events'").fetchone():
            for key, value, kind in db.execute(
                    "SELECT key,value,kind FROM memory_events WHERE user_id=? AND status='current' "
                    "AND owner='' ORDER BY id", (USER,)):
                if key == "preferred_name":
                    selected["name"] = value
                elif key == "reply_length" and (value_ := reply_length(old, value)):
                    selected["length"] = value_
                elif kind == "support":
                    mode, _ = old.support._request(value)
                    if mode in SUPPORT:
                        selected["support"] = SUPPORT[mode]
        if ("全部", "") in old.care._scopes(db, USER) or not old.management.care_enabled(path, USER):
            selected["care"] = "deny"
    return selected


class Archived:
    def __init__(self):
        self.old = load(os.environ["R30_LEGACY_HOME"])
        self.home = TemporaryDirectory(prefix="r30-archive-")
        self.path = (Path(self.home.name) / "profile.sqlite3").resolve()
        self.history = []
        self.invocations = self.delivered = self.management_routes = 0

    def close(self):
        self.history.clear()
        self.home.cleanup()

    def step(self, text: str, now: str, new_session: bool):
        if new_session:
            self.history.clear()
        old = self.old
        if old.management.memory_action(text) or old.management.contains_code(text):
            # Planner rejects management turns. Never counterfeit a local
            # confirmation or use a management operation to repair a miss.
            self.management_routes += 1
            base = stored(old, self.path)
            return dict(base=base, active=dict(base), timed={}, corrected=False)
        writer = FixedGenerator(old)
        current = old.schema.TurnInput(user_id=USER, turn_id=uuid4().hex, user_input=text,
                                       chat_history=list(self.history))
        context = old.graph.PlannerContext(model=writer, memory_db=self.path,
                                           today=datetime.fromisoformat(now).date())
        self.invocations += 1
        outcome = old.app.invoke(current, context=context)
        base = stored(old, self.path)
        active = dict(base)
        reply = outcome["final_response"]
        if reply:
            self.delivered += 1
            self.history.extend([old.schema.ChatMessage(role="user", content=text),
                                 old.schema.ChatMessage(role="assistant", content=reply)])
            if writer.draft == reply:
                active.update(writer.used)
            if "name" in active and old.explicit_scope.forbidden(text, active["name"]):
                active.pop("name")
        # The legacy graph has neither a standing expiration stack nor an
        # acknowledgement signal. A revision or model approval cannot substitute.
        return dict(base=base, active=active, timed={}, corrected=False)


def factory():
    return Archived()
