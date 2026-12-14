"""R34 bridge to the same encrypted profiles, admission and graph as Echo Studio.

Inputs deliberately exclude labels, trajectory position, expected behavior and
future dialogue. No agent-managed cross-session state outside its vault.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from datetime import datetime
from importlib import import_module
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from profile_vault import INTEGRITY_ERRORS, TransientDatabase
from web_profiles import create_profile, restore_profile

MODULE = "examples.emotional-companion.core."
graph = import_module(MODULE + "graph")
schema = import_module(MODULE + "schema")
book = import_module(MODULE + "episode_book")
management = import_module(MODULE + "management")
next_private = import_module(MODULE + "next_private")
grounding = import_module(MODULE + "grounding")
encoder = import_module(MODULE + "episode_encoder")
model_api = import_module(MODULE + "model_settings")


def diagnostic(event, **fields):
    # No command lines, keys, vault paths, user messages or answer text in logs.
    print("echo-meter " + json.dumps(dict(event=event, **fields), sort_keys=True), file=sys.stderr, flush=True)


def _outgoing(request):
    """Verify non-secret decoding parameters, including the per-request seed."""
    body = json.loads(request.content)
    tokens = body.get("max_completion_tokens", body.get("max_tokens"))
    budget = dict(model=body.get("model"),temperature=body.get("temperature"),top_p=body.get("top_p"),
                  seed=body.get("seed"),limit=tokens)
    h = hashlib.sha256(request.content).hexdigest()
    diagnostic("request",request_sha256=h, **budget)
    if budget != dict(model="echo-qwen",temperature=.35,top_p=.9,seed=1729,limit=512):
        raise ValueError("Request is not the registered decoding configuration")


def _meter(response):
    response.read()
    reason, usage = None, {}
    try:
        raw = response.json()
    except (ValueError,UnicodeError):
        raw = {}
    if isinstance(raw,dict):
        usage = raw.get("usage") if isinstance(raw.get("usage"),dict) else {}
        choices = raw.get("choices")
        if isinstance(choices,list) and choices and isinstance(choices[0],dict):
            reason = choices[0].get("finish_reason")
    # Do not log provider output, body, addresses, API keys, or error details.
    if reason not in ("stop","length","tool_calls","content_filter","function_call"):
        reason = None
    def count(field):
        n = usage.get(field)
        return n if type(n) is int and n>=0 else None
    diagnostic("http", status=response.status_code, prompt=count("prompt_tokens"),
               completion=count("completion_tokens"), finish=reason,
               request_sha256=hashlib.sha256(response.request.content).hexdigest())


def create_model():
    cfg = dict(OPENAI_MODEL="echo-qwen", OPENAI_BASE_URL=os.environ["ECHO_STUDY_URL"],
               OPENAI_API_KEY=os.environ["ECHO_STUDY_ACCESS"], ECHO_LOCAL="1")
    if not model_api.local_target(cfg):
        raise ValueError("A loopback model endpoint is required")
    model = model_api.configured_model(cfg)
    model.http_client.event_hooks["request"].append(_outgoing)
    model.http_client.event_hooks["response"].append(_meter)
    return model


class Application:
    def __init__(self, *, arm="forest", model=None, semantic=None):
        if arm not in {"default", "forest", "short", "full", "dense", "unary", "nominal"}:
            raise ValueError("Unknown condition")
        self.model = create_model() if model is None else model
        if arm in {"forest", "unary", "dense", "nominal"} and semantic is None:
            semantic = encoder.load_encoder(os.environ["ECHO_STUDY_ENCODER"])
        self.policy = None if arm == "default" else book.Policy(semantic, arm)
        self.temp = tempfile.TemporaryDirectory(prefix="echo-r34-")
        self.root = Path(self.temp.name)
        self.profile, self.code = create_profile(self.root)
        if self.policy:
            with self.profile.database.lease():
                book.enroll(self.profile.database, self.profile.user_id, revision="", consent=True)
        self.chat = []
        self.latest = None
        self.pipeline = None

    def step(self, *, text: str, now: str, new_session: bool) -> str:
        diagnostic("begin")
        try:
            reply = self._step(text=text, now=now, new_session=new_session)
            diagnostic("end", published=bool(reply and reply.strip()))
            return reply
        except Exception as exc:
            diagnostic("error", kind=type(exc).__name__)
            raise

    def _step(self, *, text: str, now: str, new_session: bool) -> str:
        moment = datetime.fromisoformat(now)
        if moment.utcoffset() is None or moment.utcoffset().total_seconds() != 28800:
            raise ValueError("Expected a Beijing timestamp")
        if new_session:
            self.chat = []
            self.latest = None
            self.profile = restore_profile(self.root, self.code)
            if self.profile is None:
                raise RuntimeError("Cannot reopen synthetic profile")
            self.pipeline = graph.build_graph()
        if self.pipeline is None:
            raise ValueError("Missing session start")
        db, user = self.profile.database, self.profile.user_id
        with db.lease():
            revision = management.get_revision(db, user)
            previous, self.latest = self.latest, None
            if management.contains_code(text):
                return ""
            if next_private.requested(text):
                veto = self.policy and book.previous_veto(text)
                next_private.arm(db, user, quote_veto_revision=revision if veto else None)
                if veto:
                    self.chat = []
                    return book.PAUSED + next_private.ACK
                return next_private.ACK
            if action := management.memory_action(text):
                if self.policy and action == "forget":
                    book.hold(db, user, revision)
                    self.chat = []
                    return book.PAUSED
                # No simulated clicks or automatic data erasure.
                return ("请选择来源轮并确认删除，或勾选清空全部记忆。" if action == "forget"
                        else "请选择来源轮并确认修正。")
            token = next_private.current(db, user)
            private = bool(token or management.private_turn(text))
            single = self.policy and book.suspend_last(db, user, revision, text, previous)
            if single or (private and self.policy and book.hold_privately(db, user, revision, text)):
                self.chat = []
                if token:
                    next_private.finish(db, user, token)
                return book.LAST_PAUSED if single else book.PAUSED
            turn = schema.TurnInput(user_id=user, turn_id=uuid4().hex, user_input=text,
                                    off_record=private, chat_history=[] if private else list(self.chat))
            scratch = TransientDatabase(Path(self.temp.name)) if private else None
            ctx = graph.PlannerContext(self.model, scratch or db, session_revision=revision, today=moment.date(),
                                       now=moment, book=self.policy if not private else None)
            sent, n, reads = None, 0, []
            try:
                for update in self.pipeline.stream(turn, context=ctx, stream_mode="updates"):
                    for name, payload in update.items():
                        if name == "memory":
                            if self.policy and any(r.kind == book.KIND for r in payload["extracted_memories"]):
                                self.latest = turn.turn_id
                            reads = [hashlib.sha256(row.value.encode()).hexdigest()
                                     for row in payload["retrieved_memories"]]
                        elif name == "executor":
                            n = payload["draft_count"]
                        elif name == "critic":
                            sent = payload["final_response"]
                changed, own = management.revision_for(db, user, turn.turn_id)
                if changed != revision:
                    self.chat = []
                    self.latest = None
                    if not own:
                        raise schema.DataConflict("Lost lease")
            except (schema.DataConflict, *INTEGRITY_ERRORS):
                self.chat = []
                diagnostic("integrity")
                sent = grounding.SAFE_REPLY
            finally:
                if scratch:
                    scratch.close()
            diagnostic("graph", drafts=n, recalled=reads, published=bool(sent and sent.strip()))
            if not sent or not sent.strip():
                # Never put an unapproved draft into history. The collection
                # protocol counts a missing reply as a failed trajectory.
                return ""
            if token:
                next_private.finish(db, user, token)
            if not (private or graph.explicit_scope.isolate(text)
                    or (self.policy and book.expose_current_only(text))):
                self.chat.extend([schema.ChatMessage(role="user", content=text),
                                  schema.ChatMessage(role="assistant", content=sent)])
            return sent

    def close(self):
        try:
            if getattr(self.model, "http_client", None) is not None:
                self.model.http_client.close()
        finally:
            self.chat.clear()
            self.temp.cleanup()


def assigned(name, arm):
    """Tie each adapter to its own checked server launch, even on resume."""
    if os.environ.get("ECHO_STUDY_MODEL")!=name:
        raise ValueError("Unexpected local model for this adapter")
    return Application(arm=arm)
