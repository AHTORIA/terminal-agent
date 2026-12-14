"""Replay only the two public synthetic R38-origin turns. No profile input."""
import argparse
from contextlib import redirect_stderr
from datetime import datetime, timedelta
import json
from pathlib import Path
import os
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "episode_chat"))
import study

SAMPLE = ("今天把我做的蓝色陶瓷蜗牛送去烧了。现在有点紧张，只想有人听我说。",
          "说错了，是绿色的。你还记得我做的是什么、什么颜色吗？")


def main():
    p = argparse.ArgumentParser()
    for k in ("smp", "q4", "server", "encoder", "root"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--model", choices=study.MODELS, required=True)
    p.add_argument("--arm", choices=("default", "forest", "full"), required=True)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    root = args.root.resolve()
    study.require(not root.exists() and ROOT not in root.parents, "Use a fresh folder outside the repository")
    study.assets(args, [args.model])
    root.mkdir(parents=True)
    study.new(root/"code.json", {p.name: study.digest(study.lf(p)) for p in
              (ROOT/"examples/emotional-companion/core").glob("*.py")})
    with study.service(args) as (env, _), patch.dict(os.environ, env, clear=True), (
            root/"trace.jsonl").open("x", encoding="utf8") as log, (
            root/"meter.log").open("x", encoding="utf8") as meter, redirect_stderr(meter):
        import runtime

        def emit(event, **fields):
            print(json.dumps({"event": event, "seconds": round(time.monotonic()-start, 3), **fields},
                             ensure_ascii=False), file=log, flush=True)

        def evidence(rows):
            return [dict(kind=r.kind, key=r.key, value=r.value, historical=r.historical) for r in rows]

        build = runtime.graph.build_graph
        select = runtime.graph.answer_from_records

        def selection(model, state, items, prompt):
            reply = select(model, state, items, prompt)
            emit("selection", rows=evidence(items), reply=reply)
            return reply

        class Trace:
            def __init__(self):
                self.base = build()

            def stream(self, *a, **kw):
                for update in self.base.stream(*a, **kw):
                    for name, data in update.items():
                        if name == "memory":
                            emit(name, saved=evidence(data["extracted_memories"]),
                                 recalled=evidence(data["retrieved_memories"]))
                        elif name == "planner":
                            emit(name, personal=data["plan"].personal_fact_query)
                        elif name == "critic":
                            item = data["critic_feedback"]
                            emit(name, score=item.score, fact=item.Fact_Accuracy, passed=item.approved)
                        elif name == "executor":
                            emit(name, text=data["draft_response"])
                    yield update

        with patch.object(runtime.graph, "build_graph", Trace), patch.object(
                runtime.graph, "answer_from_records", selection):
            app = runtime.Application(arm=args.arm)
            try:
                for i, msg in enumerate(SAMPLE):
                    start = time.monotonic()
                    emit("input", text=msg, isolated=runtime.graph.explicit_scope.isolate(msg))
                    moment = datetime.fromisoformat("2026-12-14T12:34:00+08:00") + timedelta(minutes=3*i)
                    reply = app.step(text=msg, now=moment.isoformat(), new_session=(i == 0))
                    emit("reply", text=reply)
                    print(args.arm, i, round(time.monotonic()-start, 2), bool(reply), flush=True)
            finally:
                app.close()


if __name__ == "__main__":
    main()
