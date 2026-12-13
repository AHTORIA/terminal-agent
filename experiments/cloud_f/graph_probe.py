"""Optional scripted-model regression probe for an EXPLICIT temporary cloud-patched archive.

No automatic git operations, patching, installation or use of the actual application tree.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from integrity import CORE, HERE, emit, encode, offline, provenance, require, verified


def exercise(root, supplied):
    meta = provenance()
    core = root / CORE
    exp = root / "experiments" / "echo_f"
    core.mkdir(parents=True)
    exp.mkdir(parents=True)
    for file, expected in meta["graph_files"].items():
        emit(core / file, verified(supplied / CORE / file, expected))
    smoke = exp / "graph_smoke.py"
    emit(smoke, verified(HERE / "graph" / "graph_smoke.py.txt", meta["smoke_sha256"]))
    app = runpy.run_path(str(smoke), run_name="__main__")
    # These modules must all originate in the verified scratch directory.
    from core.echo_f import Event
    from core.echo_session import Session
    from core.echo_bridge import TurnPolicy
    from core.graph import PlannerContext, build_graph
    from core.support import GUIDE
    from langchain_core.messages import AIMessage
    for name, module in sys.modules.copy().items():
        if name == "core" or name.startswith("core."):
            require(Path(module.__file__).resolve().is_relative_to(core), "Unexpected host application import")

    class Script(app["Script"]):
        def __init__(self, drafts):
            super().__init__()
            self.drafts = iter(drafts)

        def invoke(self, messages):
            self.calls.append(("write", json.loads(messages[-1].content)))
            return AIMessage(content=next(self.drafts))

    def chat(policy, text, *drafts):
        model = Script(drafts)
        with tempfile.TemporaryDirectory(dir=root) as temp:
            ctx = PlannerContext(model=model, memory_db=Path(temp)/"probe.db", echo_policy=policy)
            result = build_graph().invoke(dict(user_id="synthetic", turn_id="t", user_input=text), context=ctx)
            modes = [next((k for k, v in GUIDE.items() if v == p.get("support_action")), None)
                     for n, p in model.calls if n == "write"]
            require(bool(result.get("final_response")), "Unexpected exhausted branch")
            return dict(strategies=modes, first_approved=result["final_response"] == drafts[0])

    empty = TurnPolicy("synthetic", "t", Session(), 10, 1, True)
    db = Session()
    for i, x in enumerate("LR"):
        db.ingest(Event(i, i, 1, "A", x))
    action = TurnPolicy("synthetic", "t", db, 10, 1, True)
    text = "我今天有点难过"
    normal = "今天辛苦了，我在听。"
    ask = "今天这份难过，你想让我怎么陪你？"
    drafts = ("你很焦虑，可以先喝口水。", normal)
    return dict(smoke_passed=True, empty=chat(empty, text, ask),
                stop=chat(empty, text+"，我不想聊这件事了。", ask, normal),
                stop_control=chat(empty, text+"，不要再追问。", normal),
                baseline_invented_affect=chat(None, text, *drafts),
                action_invented_affect=chat(action, text, *drafts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patched-copy", type=Path, required=True, help="A separate patched 1062f14 archive")
    parser.add_argument("--out", type=Path, required=True, help="New JSON file")
    args = parser.parse_args()
    require(sys.flags.isolated and not sys.flags.optimize, "Run python -I -B, without -O")
    supplied, out = args.patched_copy.resolve(), args.out.resolve()
    require(not supplied.is_relative_to(HERE.parents[1]) and not (supplied/".git").exists(),
            "Use a disposable archive outside the project")
    require(not out.exists() and out.parent.is_dir(), "Use an unused filename in an existing directory")
    require("core" not in sys.modules, "Use a fresh isolated process")
    initial = Path.cwd()
    with tempfile.TemporaryDirectory(prefix="cf-smoke-") as temp:
        root = Path(temp).resolve()
        offline((root, out))
        os.environ.update(TEMP=temp, TMP=temp, USERPROFILE=temp, HOME=temp)
        tempfile.tempdir = temp
        os.chdir(root)
        try:
            result = exercise(root, supplied)
            emit(out, encode(result))
            print(json.dumps(result, sort_keys=True))
        finally:
            os.chdir(initial)


if __name__ == "__main__":
    main()
