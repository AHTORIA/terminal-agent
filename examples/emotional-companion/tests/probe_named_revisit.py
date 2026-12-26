"""Run with a configured chat model. Pass --check to require the corrected answer."""

import argparse
import json
import sys
import tempfile
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("example", type=Path, nargs="?", default=Path(__file__).resolve().parents[1])
parser.add_argument("--check", action="store_true", help="Fail if either mode misses the correction")
args = parser.parse_args()
example = args.example.resolve()
sys.path.insert(0, str(example))

from langchain_core.runnables import RunnableLambda
from langgraph.runtime import Runtime
from core.graph import PlannerContext, build_graph, memory_node
from core.memory import MemoryProposal
from core.schema import AgentState, ResponsePlan, TurnInput
from main import configured_model


class ControlledExtraction:
    """Replay only the structured memory decision; all other node calls use the live model."""

    def __init__(self, model, facts):
        self.model = model
        self.proposal = MemoryProposal(facts=facts, lookup_terms=[])

    def with_structured_output(self, schema):
        if schema is MemoryProposal:
            return RunnableLambda(lambda _: self.proposal)
        return self.model.with_structured_output(schema)

    def invoke(self, messages):
        return self.model.invoke(messages)


def run() -> None:
    model = configured_model()
    plan = ResponsePlan(intent="记住项目场地", tone="简洁", steps=["核对场地"])
    question = "我有点紧张，能提醒我《星桥》的答辩定在哪个厅吗？一句话就好。"
    failures = []
    for mode in ("missing_terms", "natural"):
        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory) / "probe.sqlite3"
            seeds = [("original", "bridge_venue", "《星桥》的答辩场地是纸鸢厅"),
                     ("other", "sequel_venue", "《星桥二期》的答辩场地是琥珀厅"),
                     ("correction", "bridge_venue", "《星桥》的答辩场地改为月桂厅")]
            for turn, key, quote in seeds:
                seed = AgentState(user_id="demo", turn_id=turn, user_input=quote, plan=plan)
                fixed = ControlledExtraction(model, [{"key": key, "value": quote}])
                memory_node(seed, Runtime(context=PlannerContext(fixed, db)))
            query_model = ControlledExtraction(model, []) if mode == "missing_terms" else model
            graph = build_graph()
            state = TurnInput(user_id="demo", turn_id="revisit", user_input=question)
            observed = {"mode": mode, "input": question, "writes": [], "hits": [], "reviews": [], "final": None}
            for event in graph.stream(state, context=PlannerContext(query_model, db), stream_mode="updates"):
                if "memory" in event:
                    observed["writes"] = [m.model_dump() for m in event["memory"]["extracted_memories"]]
                    observed["hits"] = [m.model_dump() for m in event["memory"]["retrieved_memories"]]
                if "critic" in event:
                    observed["reviews"].append(event["critic"]["critic_feedback"].score)
                    observed["final"] = event["critic"]["final_response"]
            print(json.dumps(observed, ensure_ascii=False), flush=True)
            if args.check:
                answer = observed["final"] or ""
                expected = seeds[-1]
                hit = any((m["source_turn_id"], m["key"], m["value"]) == expected for m in observed["hits"])
                if observed["writes"] or not hit or "月桂厅" not in answer or answer not in expected[-1]:
                    failures.append(mode)
    if failures:
        raise SystemExit("Missing or ungrounded venue correction in " + ", ".join(failures))


if __name__ == "__main__":
    run()
