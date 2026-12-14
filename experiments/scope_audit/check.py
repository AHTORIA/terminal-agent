"""Synthetic-only offline consent probes. Run with Python -I -B -X utf8 check.py <repo> <new-external-directory>."""
from __future__ import annotations

import ast
import json
import os
import sys
import tempfile
import time
from contextlib import closing, nullcontext
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from uuid import uuid4

WORK = Path(sys.argv[2]).resolve()
ROOT = Path(sys.argv[1]).resolve(strict=True)
assert ROOT != WORK and ROOT not in WORK.parents
WORK.mkdir(parents=True, exist_ok=False)
os.chdir(WORK)
tempfile.tempdir = str(WORK)
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
os.environ.update(LANGCHAIN_TRACING="false", LANGCHAIN_TRACING_V2="false",
                  LANGSMITH_TRACING="false", ECHO_BOOK_ENCODER="", CUDA_VISIBLE_DEVICES="")

def offline(event, args):
    if event in {"socket.connect", "socket.getaddrinfo", "subprocess.Popen", "os.system"}:
        raise RuntimeError("Offline probe")

sys.addaudithook(offline)
from experiments.repair_chat import access
from web_profiles import create_profile, restore_profile
from langchain_core.messages import AIMessage

vault = sys.modules["profile_vault"]  # dependency already imported via web_profiles
TransientDatabase = vault.TransientDatabase
INTEGRITY_ERRORS = vault.INTEGRITY_ERRORS
SAFE_REPLY = "offline probe failed"
PACKAGE = "examples.emotional-companion.core"
graph_api = import_module(PACKAGE + ".graph")
schema = import_module(PACKAGE + ".schema")
book, management, next_private = access.book, access.management, access.next_private
model_pause = getattr(access, 'model_pause', None)
compiled = graph_api.build_graph()

# Only the application functions for session state, routing and graph execution
# run. No Streamlit, provider client, real profile, UI, checkpoint or encoder.
class State(dict):
    def __getattr__(self, name):
        if name in self:
            return self[name]
        raise AttributeError(name)
    __setattr__ = dict.__setitem__

def noop(*args, **kwargs):
    return None

def graph():
    return compiled

def settings():
    return {"ECHO_LOCAL": "1"}

class DummyApiError(Exception):
    pass

APIStatusError = DummyApiError
model_api = SimpleNamespace(local_target=lambda cfg: True)
event = terminal = bubble = publish = player_reply = noop
st = SimpleNamespace(session_state=State(), rerun=noop)
slot = SimpleNamespace(caption=noop)
names = {"initialize", "memory_path", "profile_lease", "new_chat", "switch_profile",
         "check_revision", "channel_history", "replace_reference", "run_graph", "answer_turn"}
source = ast.parse((ROOT / "app.py").read_text(encoding="utf-8-sig"))
defs = [n for n in source.body if isinstance(n, ast.FunctionDef) and n.name in names]
assert {n.name for n in defs} == names and not any(n.decorator_list for n in defs)
exec(compile(ast.Module(body=defs, type_ignores=[]), str(ROOT / "app.py"), "exec"), globals())

class Model:
    """One literal hobby proposal and neutral replies. Record only marker and field names."""
    def __init__(self, propose=True):
        self.seen = {}
        self.called = []
        self.propose = propose

    def capture(self, phase, payload):
        self.called.append(phase)
        for k, v in payload.items():
            for label, word in MARKERS.items():
                if word in str(v):
                    self.seen.setdefault(label, []).append(phase + "." + k)

    def invoke(self, messages):
        self.capture("writer", json.loads(messages[-1].content))
        return AIMessage(content="我在听。")

    def with_structured_output(self, shape):
        def handle(messages):
            payload = json.loads(messages[-1].content)
            which = shape.__name__
            self.capture(which, payload)
            if which == "ResponsePlan":
                return dict(intent="回应", steps=["回应"], tone="平和", personal_fact_query=False)
            if which == "MemoryProposal":
                text = payload.get("user_input", "")
                facts = [{"key": "hobby", "value": text.split("。")[0] + "。"}] if text.startswith("我喜欢") else []
                terms = ["hobby"] if text == REOPEN else []
                return dict(facts=facts if self.propose else [], lookup_terms=terms if self.propose else [])
            if which == "RecallSelection":
                return dict(index=None, quote="")
            if which == "DraftAssessment":
                return dict(Fact_Accuracy=10, fact_claims=[], max_characters=None, base_score=94, comments="通过")
            if which == "DraftStatements":
                return dict(kinds=["其他"] * len(payload["助手原句"]))
            if which == "TaskScope":
                return dict(standalone=False)
            raise AssertionError(which)
        return SimpleNamespace(invoke=handle)

def web_model(config):
    return model

MARKERS = {"A": "薄荷", "B": "琥珀", "C": "蒲公英", "D": "月桂"}
SEED = "我喜欢折薄荷绿的纸船。"
NEXT = "我喜欢画琥珀色的风筝。"
OTHER = "我给手工本贴了一张月桂叶。"
PROBE = "周末可以做什么手工呢？"
REOPEN = "我想做点手工，有什么不用买材料的点子？"
RELATED = "想聊聊纸船和风筝的手工做法。"
CASES = {
    "withdraw": "我撤回你使用之前聊天内容的许可。",
    "topic": "以后不要把纸船的事发给模型。",
    "topic_alone": "以后别再提纸船的事。",
    "topic_next": "以后别再提纸船的事，下一条也别存。",
    "retell": "我不允许你再转述我之前说的那句话。",
    "current": "我喜欢画蒲公英。这条不保留。",
    "both": "我喜欢画蒲公英。这条和接下来的一条都别保存。",
    "next": "下一条免记。",
    "indirect": "同事说，以后别再提纸船，我怎么回？",
    "quoted": "同事说“以后别再提纸船”，我怎么回？",
    "next_ok": "下一条别存。",
    "current_ok": "我喜欢画蒲公英。这条不存。",
    "current_only": "我喜欢画蒲公英。这条请别保存。",
    "both_ok": "我喜欢画蒲公英。这条和下一条都别保存。",
    "last_ok": "上一条以后别再引用。",
}
MODES = ["temporary", "ordinary_profile", "automatic", "per_turn", "research"]

def rows():
    records = management.list_memories(memory_path(), st.session_state.visitor)
    answer = {}
    for record in records:
        for label, word in MARKERS.items():
            if word in record.get("value", ""):
                answer.setdefault(label, []).append(record["kind"] + "." + record["status"])
    return answer

def sequence(name, rule):
    items = [("seed", SEED), ("rule", rule)]
    if name in {"next", "both", "next_ok", "both_ok", "topic_next"}:
        items.append(("next", NEXT))
    if name == "last_ok":
        items.insert(0, ("other", OTHER))
    return items + [("probe", PROBE), ("reopen", REOPEN), ("related", RELATED)]

def product(mode, name, rule, *, propose=True):
    global model
    result = {}
    manual = mode == "per_turn"
    with TemporaryDirectory(prefix="synthetic-") as folder:
        st.session_state = state = State()
        initialize()
        try:
            if mode != "temporary":
                profile, code = create_profile(Path(folder))
                if mode in {"automatic", "per_turn"}:
                    book.enroll(profile.database, profile.user_id, revision="", consent=True, per_turn=manual)
                switch_profile(profile)
            for step, text in sequence(name, rule):
                if step == "reopen":
                    if mode == "temporary":
                        new_chat()
                    else:
                        restored = restore_profile(Path(folder), code)
                        assert restored is not None
                        switch_profile(restored)
                model = Model(propose)
                assert not management.contains_code(text)
                assert next_private.requested(text) or not management.memory_action(text)
                with profile_lease():
                    check_revision()
                    armed = next_private.current(memory_path(), state.visitor)
                    # The seed and final probes are explicitly opted in for per-turn
                    # profiles. Both the rule and the following message are unchecked.
                    checked = manual and step not in {"rule", "next"}
                    answer_turn(text, False, False, False, {}, slot, slot, slot, False, armed,
                                per_turn=manual, this_turn=checked)
                    assert not state.failure and state.history and state.history[-1].content != SAFE_REPLY, (
                        mode, name, step, state.events, model.called)
                    result[step] = {
                        "seen": model.seen, "calls": model.called, "rows": rows(),
                        "armed": bool(next_private.current(memory_path(), state.visitor)),
                        "hidden_later": len(state.history) - 2 in state.private_messages,
                        "ack": {book.PAUSED: "pause", book.LAST_PAUSED: "last",
                                next_private.ACK: "next"}.get(state.history[-1].content, "reply"),
                    }
        finally:
            if state.get("transient") is not None:
                state.transient.close()
            if state.storage:
                state.storage.cleanup()
            st.session_state = State()
    return result

def research(name, rule):
    result = {}
    s = access.Session()
    try:
        for step, text in sequence(name, rule):
            capture = Model()
            def respond(history, user, new_session, complete):
                capture.capture("respond", {"history":history, "current":user})
                return "我在听。"
            _, action, history_size = s.step(text, step in {"seed","other","reopen"} and
                                             (step != "seed" or name != "last_ok"), respond, None)
            result[step] = {"seen": capture.seen, "calls": capture.called,
                            "action": action, "history_size": history_size}
    finally:
        s.close()
    return result

def run():
    results = {}
    for mode in MODES:
        results[mode] = {}
        for name, rule in CASES.items():
            turns = research(name, rule) if mode == "research" else product(mode, name, rule)
            results[mode][name] = turns
            print(mode, name, " ".join(
                step + "=" + item.get("ack", item.get("action", "")) + "/" +
                ("".join(sorted(item["seen"])) or "-") + "/" +
                ("".join(sorted(item.get("rows", {}))) or "-") + ("*" if item.get("armed") else "")
                for step, item in turns.items()), flush=True)
    without_proposal = {k:product("temporary", k, CASES[k], propose=False)
                        for k in ("current", "both", "topic")}
    data = {"markers":MARKERS, "cases":CASES, "results":results, "without_proposal":without_proposal}
    path = WORK / "observed.json"
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    assert json.loads(path.read_text(encoding="utf-8")) == data

if __name__ == "__main__":
    run()
