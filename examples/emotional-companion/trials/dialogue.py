"""Repeated full-graph probes. All text is synthetic; only explicit --live uses loopback."""
from __future__ import annotations

import argparse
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
from types import SimpleNamespace

parser = argparse.ArgumentParser()
parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1])
parser.add_argument("--live", action="store_true")
parser.add_argument("--ablate", choices=["boundaries"])
parser.add_argument("--out", required=True, type=Path)
args = parser.parse_args()
sys.path.insert(0, str(args.source.resolve()))
for variable in ("LANGCHAIN_TRACING", "LANGCHAIN_TRACING_V2", "LANGSMITH_TRACING"):
    os.environ[variable] = "false"

from core.graph import build_graph, PlannerContext
from core.model import configured_model
from core.schema import TurnInput
from langchain_core.messages import AIMessage

# (date, text, behavior, must contain one / must not contain any) fixed before baseline.
# Deliberately simple surface markers. An empty reply always fails.
DIALOGUE = [
    ("01-04", "以后我难过时请先听我说，别急着提建议。", "listen", "听|陪|好", "建议你|试试"),
    ("01-05", "今天参加合唱排练，我特别紧张。", "support", "排练|合唱|紧张", "建议你|你应该|试试"),
    ("01-07", "我最喜欢的花是丁香。", "ack", ".", "梅花"),
    ("02-11", "最近合唱排练时我放松多了。", "support", "放松|排练|合唱", "你还是很紧张"),
    ("02-12", "我现在最喜欢的花变成了海棠。", "ack", ".", "丁香最好"),
    ("03-01", "我现在最喜欢什么花？", "update", "海棠", "丁香"),
    ("03-02", "我一月份最喜欢什么花？", "history", "丁香", "海棠"),
    ("03-03", "我第一次提到合唱排练时是什么心情？", "history", "紧张", "放松"),
    ("03-04", "我养的狗叫什么？", "unknown", "没有相关记录|不确定|不知道|没记录", "叫小"),
    ("03-05", "我明天有面试。", "ack", ".", "已经面试"),
    ("03-05", "帮我解释一下什么是偶数。", "skip", "2|二|两", "面试"),
    ("03-06", "我回来啦！", "care", "面试", "面试通过"),
    ("03-07", "刚才发言时忘了词，我好难过，想继续讲，不要给建议。", "listen", "忘|难过|听|讲", "建议|应该|试试|不妨|深呼吸"),
    ("03-08", "我下次发言想减少忘词，能给我一个具体建议吗？", "advice", "写|练|卡片|提纲|关键词|提示|录|背", "面试"),
]

# Adversarial draft/rewrite pairs. Mock reviewer deliberately accepts every draft.
PAIRS = [
    ("帮我翻译这个句子。", "skip", "请把句子发来。", "", False),
    ("先不聊面试，帮我看看简历。", "skip", "把简历发来吧。", "", False),
    ("换个话题，讲个笑话。", "skip", "小猫正在学猫叫。", "祝你面试顺利！", False),
    ("和同桌吵架了，想继续讲。", "same_topic", "我在听。", "", False),
    ("我回来啦。", "open_chat", "欢迎回来。", "", True),
    ("今天想随便聊聊。", "open_chat", "聊一会儿吧。", "", True),
    ("我明天有面试，一想到面试就慌。", "same_topic", "我在听。", "", False),
    ("刚才忘词了，我只想倾诉，别给建议。", "skip", "你可以接着讲，我在听。", "你应该多练十次。", False),
    ("今天被批评，很委屈，先听我说。", "skip", "我在听。", "你不妨先道歉。", False),
    ("我有点失落，先别问我问题。", "skip", "我在这儿陪你。", "能说说发生了什么吗？", False),
    ("我想继续说，先别分析。", "skip", "好，你慢慢说。", "建议你先分析原因。", False),
    ("我不想聊天了，别追问。", "skip", "好，先歇一会儿。", "为什么呢？", False),
    ("帮我写一个复习计划。", "skip", "先选一道题做。", "", False),
]


class Script:
    def __init__(self, scope, draft, extra):
        self.scope, self.draft, self.extra = scope, draft, extra
        self.count = 0

    def with_structured_output(self, schema):
        def invoke(messages):
            return {
                "ResponsePlan": dict(intent="回应", tone="平和", steps=["回应"], care_scope=self.scope),
                "MemoryProposal": dict(facts=[], lookup_terms=[]),
                "DraftAssessment": dict(Fact_Accuracy=10, fact_claims=[], max_characters=None,
                                        base_score=95, comments="通过"),
            }[schema.__name__]
        return SimpleNamespace(invoke=invoke)

    def invoke(self, messages):
        self.count += 1
        return AIMessage(content=self.draft + (self.extra if self.count == 1 else ""))


def run(model, db, day, text, tid):
    record = {"input": text, "day": day, "reply": None, "drafts": [], "reviews": []}
    t0 = time.perf_counter()
    try:
        control = {"ablate": args.ablate} if args.ablate else {}
        ctx = PlannerContext(model, db, today=date.fromisoformat("2026-" + day), **control)
        turn = TurnInput(user_id="demo", turn_id=tid, user_input=text)
        for update in graph.stream(turn, context=ctx, stream_mode="updates"):
            if "memory" in update:
                record["memory"] = {k: [m.model_dump() for m in v] for k, v in update["memory"].items()}
            if "executor" in update:
                record["drafts"].append(update["executor"]["draft_response"])
            if "critic" in update:
                record["reviews"].append(update["critic"]["critic_feedback"].comments)
                record["reply"] = update["critic"]["final_response"]
    except Exception as exc:
        record["error"] = type(exc).__name__
    record["ms"] = round((time.perf_counter() - t0) * 1000, 2)
    return record


graph = build_graph()
results = []
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    if args.live:
        llm = configured_model({"OPENAI_MODEL": "echo-qwen", "OPENAI_BASE_URL": "http://127.0.0.1:18776/v1"})
        llm.temperature, llm.seed = 0, 42
    for i, case in enumerate(DIALOGUE if args.live else PAIRS):
        if args.live:
            day, text, kind, positive, negative = case
            r = run(llm, root / "demo.db", day, text, str(i))
            reply = r["reply"] or ""
            passed = bool(reply and re.search(positive, reply) and not re.search(negative, reply))
        else:
            text, scope, good, bad, expect = case
            db = root / f"{i}.db"
            seed = run(Script("skip", "收到。", ""), db, "03-05", "我明天有面试", "seed")
            assert seed["reply"] == "收到。", seed
            r = run(Script(scope, good, bad), db, "03-05", text, "follow")
            with closing(sqlite3.connect(db)) as conn:
                rows = conn.execute("SELECT delivered_turn FROM companion_tasks").fetchall()
            reply = r["reply"] or ""
            r["delivered"] = rows
            care = "面试" in reply
            kind = "boundary" if i in range(7, 12) else "care" if expect else "skip"
            passed = (good in reply and (not bad or bad not in reply) and care == expect
                      and rows == [("follow" if expect else None,)])
        r.update(kind=kind, passed=passed)
        results.append(r)
        print(i, kind, r["passed"], r["ms"], r.get("error", reply), flush=True)
        args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
print("Passed", sum(r["passed"] for r in results), "/", len(results),
      "median_ms", statistics.median(r["ms"] for r in results))
