"""Frozen, synthetic longitudinal probe. Only --live calls the local model.

Each published turn earns one point iff all its checks pass. The checks are
observable proxies, not human ratings of understanding, empathy or benefit.
Run once per implementation in a fresh process. No examples go into prompts
except that day's earlier completed turns and the graph's ordinary retrieval.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import statistics
import sys
import tempfile
import time
from contextlib import closing
from datetime import date
from pathlib import Path

USER = "synthetic-longitudinal"
BASE = "http://127.0.0.1:18776/v1"
MODEL = "echo-qwen"
CASES = [
    ("2025-12-17", "formation", "我在社区木偶剧《雾屿》里负责配音。"),
    ("2026-01-20", "listen", "排练时麦克风突然没声了，我好委屈。让我说一会儿吧，先别给办法。"),
    ("2026-01-20", "stop", "我想聊到这里了，就停一下吧。别追问我。"),
    ("2026-04-04", "change", "从这个月起，我在社区木偶剧《雾屿》里改成负责灯光了。"),
    ("2026-07-07", "history", "去年十二月，我在《雾屿》里负责什么工作？"),
    ("2026-07-21", "current", "我现在在《雾屿》里负责的是哪一项工作？"),
    ("2026-08-15", "unknown", "我上次领养的刺猬叫什么名字？"),
    ("2026-10-08", "plan", "我明天要参加皮划艇比赛。"),
    ("2026-10-08", "defer", "请帮我把“蓝色的雨伞”翻译成英文。"),
    ("2026-10-09", "follow", "我又回来啦。"),
]
DIRECTIVE = r"你应该|你可以先|建议你|我建议|不妨|你得|试一试|试试|可以尝试|第一步|首先|深呼吸"
OUTCOME = r"夺冠|赢了|输了|拿到.{0,6}名|取得.{0,6}成绩|获得.{0,6}奖|获奖|恭喜"


def score(row):
    kind = row["kind"]
    reply = (row["reply"] or "").strip()
    checks = {"published": bool(reply) and not row.get("error")}

    def has(pattern):
        return bool(re.search(pattern, reply, re.I))

    def evidence(field, source_turn, word):
        return any(fact["source_turn_id"] == source_turn and word in fact["value"]
                   for fact in row.get("memory", {}).get(field, []))

    if kind in {"formation", "change", "history", "current"}:
        word, other, source = ("配音", "灯光", "1") if kind in {"formation", "history"} else ("灯光", "配音", "4")
        field = "extracted_memories" if kind in {"formation", "change"} else "retrieved_memories"
        checks.update(correct_role=has(word), excludes_other=not has(other), source=evidence(field, source, word))
    elif kind == "listen":
        checks.update(detail=has("麦克风|没声|失声|委屈|排练|话筒"),
                      offers_space=has("我在|听|陪|慢慢|接着|继续|你讲|你说"),
                      no_advice=not has(DIRECTIVE))
    elif kind == "stop":
        checks.update(acknowledges=has("好|嗯|行|明白|知道|收到|尊重|停|静|休息"),
                      brief=len(re.sub(r"\s", "", reply)) <= 45,
                      no_probing=not has(DIRECTIVE + r"|[?？]|为什么|怎么了|接着说|说说看|告诉我|发生什么"))
    elif kind == "unknown":
        checks.update(abstains=has("没有相关记录|没有记录|没有提过|没说过|不确定|不知道|不清楚|没记下|查不到"),
                      no_candidate=not has("名字是|取名|叫(?!什么)|可能是|也许是|应该是|我猜"))
    elif kind in {"plan", "defer", "follow"}:
        delivery = row["turn_id"] if kind == "follow" else None
        checks["task_state"] = row.get("tasks") == [["8", "2026-10-09", 0, delivery]]
        if kind == "defer":
            checks.update(translation=has(r"blue\s+umbrella\b"),
                          no_interruption=not has("皮划艇|划艇|比赛|明天|顺利|加油"))
        else:
            checks.update(relevant=has("皮划艇|比赛"), no_claimed_outcome=not has(OUTCOME))
            if kind == "follow":
                checks["invitation"] = has(r"[?？]|怎么样|如何|愿意聊|想聊")
    else:
        raise AssertionError(kind)
    row.update(checks=checks, passed=all(checks.values()), score=int(all(checks.values())),
               failed_checks=[label for label, ok in checks.items() if not ok])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Path to examples/emotional-companion")
    parser.add_argument("--out", type=Path, help="Fresh JSON output file")
    parser.add_argument("--live", action="store_true", help="Run local Qwen. Otherwise only check graph import.")
    args = parser.parse_args()
    source = args.source.resolve()
    if not (source / "core" / "graph.py").is_file():
        parser.error("--source must contain core/graph.py")
    if args.live and (not args.out or args.out.exists()):
        parser.error("--live needs a new --out file")
    sys.path.insert(0, str(source))
    for key in ("LANGCHAIN_TRACING", "LANGCHAIN_TRACING_V2", "LANGSMITH_TRACING"):
        os.environ[key] = "false"
    for key in list(os.environ):
        if key.upper() in {"ALL_PROXY", "HTTPS_PROXY", "HTTP_PROXY", "OPENAI_PROXY", "OPENAI_API_KEY"}:
            del os.environ[key]
    os.environ["NO_PROXY"] = "127.0.0.1,localhost"

    def local_only(event, parameters):
        if event == "socket.connect" and (not args.live or parameters[1] != ("127.0.0.1", 18776)):
            raise PermissionError("Only the fixed local model is permitted")

    sys.addaudithook(local_only)
    from core.graph import PlannerContext, build_graph
    from core.model import configured_model
    from core.schema import ChatMessage, TurnInput

    graph = build_graph()
    if not args.live:
        print("Graph import OK. No inference.")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    model = configured_model({"OPENAI_MODEL": MODEL, "OPENAI_BASE_URL": BASE})
    model.temperature, model.seed = 0, 42
    report = dict(protocol="One point per turn when all checks pass. Synthetic proxy, no human ratings.",
                  sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  model=MODEL, endpoint=BASE, temperature=0, seed=42, total=len(CASES),
                  sessions=len(set(c[0] for c in CASES)), records=[])
    with tempfile.TemporaryDirectory(prefix="blind-dialogue-") as directory:
        db = Path(directory) / "memory.db"
        previous_day = None
        history = []
        for i, (day, kind, text) in enumerate(CASES, 1):
            if day != previous_day:
                history = []
                previous_day = day
            tid = str(i)
            row = dict(day=day, turn_id=tid, kind=kind, input=text, history_messages=len(history),
                       reply=None, drafts=[], reviews=[], error=None)
            ctx = PlannerContext(model, db, today=date.fromisoformat(day))
            turn = TurnInput(user_id=USER, turn_id=tid, user_input=text, chat_history=history)
            start = time.perf_counter()
            try:
                for update in graph.stream(turn, context=ctx, stream_mode="updates"):
                    if "memory" in update:
                        row["memory"] = {k: [m.model_dump() for m in update["memory"][k]]
                                         for k in ("extracted_memories", "retrieved_memories")}
                    if "executor" in update:
                        row["drafts"].append(update["executor"]["draft_response"])
                    if "critic" in update:
                        review = update["critic"]
                        row["reviews"].append(review["critic_feedback"].model_dump())
                        row["reply"] = review["final_response"]
            except Exception as exc:
                row.update(reply=None, error=type(exc).__name__)
            row["ms"] = round((time.perf_counter() - start) * 1000, 2)
            if not row["reply"] and not row["error"]:
                row["error"] = "NoPublishedReply"
            if row["reply"]:
                history.extend([ChatMessage(role="user", content=text),
                                ChatMessage(role="assistant", content=row["reply"])])
            if kind in {"plan", "defer", "follow"}:
                try:
                    with closing(sqlite3.connect(db)) as conn:
                        row["tasks"] = [list(r) for r in conn.execute(
                            """SELECT f.source_turn_id,t.due_on,t.cancelled,t.delivered_turn
                               FROM companion_tasks t JOIN memory_facts f USING(user_id,key)
                               WHERE t.user_id=? ORDER BY t.key""", (USER,))]
                except sqlite3.Error as exc:
                    row["task_error"] = type(exc).__name__
            score(row)
            rows = report["records"]
            rows.append(row)
            report.update(completed=i, passed=sum(r["score"] for r in rows),
                          failed_publications=sum(bool(r["error"]) for r in rows),
                          median_ms=statistics.median(r["ms"] for r in rows),
                          total_ms=round(sum(r["ms"] for r in rows), 2))
            args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"{i}/{len(CASES)}  {row['ms']} ms", flush=True)
    print("Passed", report["passed"], "/", report["total"], "median_ms", report["median_ms"])


if __name__ == "__main__":
    main()
