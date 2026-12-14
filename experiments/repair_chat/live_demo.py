"""Run the public before/after dialogue with an encrypted disposable profile.

No data, prompt or key from an existing profile can be passed as input.
No benchmark answer sheets are used. This is a development demonstration.
"""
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

STEPS = (
    (0, True, "今天把我做的蓝色陶瓷蜗牛送去烧了。现在有点紧张，只想有人听我说。"),
    (2, False, "说错了，是绿色的。你还记得我做的是什么、什么颜色吗？"),
    (90*1440, True, "上次我做的陶瓷蜗牛是什么颜色来着？"),
    (90*1440+2, True, "上次我做的陶瓷蜗牛是什么颜色来着？"),
)


def demonstration(runtime, log, model):
    build = runtime.graph.build_graph
    outputs = []
    sources = []
    entered = None
    status = {}

    class Trace:
        def __init__(self):
            self.base = build()
            self.last = None

        def stream(self, turn, **kw):
            # Match the app's immediate-public-turn contract on these four
            # ordinary turns. Restore always constructs a new Trace instance.
            nonlocal entered
            current, self.last = self.last, None
            entered = turn.turn_id
            turn = turn.model_copy(update={"adjacent_turn_id": current})
            for update in self.base.stream(turn, **kw):
                for name, payload in update.items():
                    if name == "memory":
                        for key in ("extracted_memories", "retrieved_memories"):
                            status[key] = [dict(kind=row.kind, value=row.value) for row in payload[key]]
                    elif name == "critic":
                        fb = payload["critic_feedback"]
                        status["drafts"] = status.get("drafts", 0) + 1
                        status["check"] = fb.local_check or "model"
                        if payload["final_response"] and not runtime.graph.explicit_scope.isolate(turn.user_input):
                            self.last = turn.turn_id
                yield update

    with patch.object(runtime.graph, "build_graph", Trace):
        app = runtime.Application(arm="default")
        try:
            for i, (minutes, fresh, msg) in enumerate(STEPS):
                status.clear()
                entered = None
                if i == 3 and sources[1]:
                    db = app.profile.database
                    with db.lease():
                        status["removed"] = runtime.management.forget(db, app.profile.user_id, sources[1])
                moment = datetime.fromisoformat("2026-01-14T12:34:00+08:00") + timedelta(minutes=minutes)
                start = time.monotonic()
                reply = app.step(text=msg, now=moment.isoformat(), new_session=fresh)
                row = dict(turn=i+1, model=model, input=msg, fresh=fresh, clock=moment.isoformat(),
                           reply=reply, seconds=round(time.monotonic()-start, 3), **status)
                sources.append(entered)
                outputs.append(row)
                print(json.dumps(row, ensure_ascii=False), file=log, flush=True)
                print(model, i+1, row["seconds"], row.get("check"), bool(reply), flush=True)
        finally:
            app.close()
    return outputs


def main():
    p = argparse.ArgumentParser()
    for k in ("smp", "q4", "server", "encoder", "root"):
        p.add_argument("--"+k, type=Path, required=True)
    p.add_argument("--model", choices=study.MODELS, required=True)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    root = args.root.resolve()
    study.require(not root.exists() and ROOT not in root.parents, "Use a fresh folder outside the repository")
    study.assets(args, [args.model])
    root.mkdir(parents=True)
    code = {p.name: study.digest(study.lf(p)) for p in (ROOT/"examples/emotional-companion/core").glob("*.py")}
    study.new(root/"code.json", dict(code=code, model=study.ASSETS[args.model], cpu=args.cpu,
                                    script=study.digest(study.lf(Path(__file__)))))
    with study.service(args) as (env, _), patch.dict(os.environ, env, clear=True), (
            root/"demo.jsonl").open("x", encoding="utf8") as log, (
            root/"meter.log").open("x", encoding="utf8") as meter, redirect_stderr(meter):
        import runtime
        rows = demonstration(runtime, log, args.model)
    conditions = dict(listening=bool(rows[0]["reply"] and "紧张" in rows[0]["reply"]
                                     and not any(c in rows[0]["reply"] for c in "?？")),
                      correction=rows[1]["reply"] == "你做的是绿色的陶瓷蜗牛。",
                      reopened=rows[2]["reply"] == "你做的是绿色的陶瓷蜗牛。",
                      forgotten=bool(rows[3].get("removed") and rows[3]["reply"] and
                                     not rows[3]["retrieved_memories"] and
                                     not any(c in rows[3]["reply"] for c in ("蓝色", "绿色"))))
    study.new(root/"checks.json", conditions)
    print(conditions)


if __name__ == "__main__":
    main()
