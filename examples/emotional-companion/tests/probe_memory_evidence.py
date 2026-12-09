"""Replay the PR #6 question on a fresh database with four live nodes."""

import json
import re
import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult
from openai import LengthFinishReasonError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.graph import PlannerContext, build_graph
from core.schema import TurnInput
from main import configured_model


class ProposalTrace(BaseCallbackHandler):
    def __init__(self) -> None:
        self.proposals: list[dict[str, Any]] = []

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        for batch in response.generations:
            for generation in batch:
                message = getattr(generation, "message", None)
                for call in getattr(message, "tool_calls", []):
                    if call["name"] == "MemoryProposal":
                        self.proposals.append(call["args"])
                parsed = getattr(message, "additional_kwargs", {}).get("parsed")
                if getattr(parsed, "facts", None) is not None:
                    self.proposals.append(parsed.model_dump())


def main() -> int:
    fixture = Path(__file__).parent / "results" / "venue-grounding-before.json"
    question = json.loads(fixture.read_text(encoding="utf8"))["question"]
    turn = TurnInput(user_id="probe", turn_id="rewrite", user_input=question)
    trace = ProposalTrace()
    model = configured_model()
    events = []
    error = None
    with tempfile.TemporaryDirectory() as directory:
        database = Path(directory) / "fresh.sqlite3"
        try:
            for event in build_graph().stream(turn, context=PlannerContext(model, database),
                                              config={"callbacks": [trace]}, stream_mode="updates"):
                node, update = next(iter(event.items()))
                item = {"node": node}
                if node == "memory":
                    item.update({key: [fact.model_dump() for fact in facts] for key, facts in update.items()})
                elif node == "executor":
                    item.update(update)
                elif node == "critic":
                    feedback = update["critic_feedback"]
                    item.update(score=feedback.score, comments=feedback.comments, final_response=update["final_response"])
                events.append(item)
        except (ValueError, LengthFinishReasonError) as exc:
            error = str(exc)
        with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
            counts = {table: db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                      for table in ("memory_facts", "memory_title_facts", "memory_turns")}
            receipts = [json.loads(row[0]) for row in db.execute("SELECT result FROM memory_turns")]

    print(json.dumps({"question": question, "proposals": trace.proposals, "events": events, "error": error,
                      "sqlite_rows": counts, "receipts": receipts}, ensure_ascii=False))
    review = events[-1] if events else {}
    reply = review.get("final_response") or ""
    accepted = review.get("node") == "critic" and review["score"] >= 80
    # Independent of the Critic score: the fixed scenario calls for an explicit clarification.
    asks = re.search(r"确认|核实|告诉|提供|补充|哪个|哪里|吗[？?]", reply)
    mentions_room = re.search(r"[\w-]+厅(?!号)", re.sub(r"哪(?:个|一个|一间|间|座)厅", "", reply))
    clean_db = counts == {"memory_facts": 0, "memory_title_facts": 0, "memory_turns": 1}
    empty = {"extracted_memories": [], "retrieved_memories": []}
    return 0 if error is None and accepted and asks and not mentions_room and clean_db and receipts == [empty] else 1


if __name__ == "__main__":
    sys.exit(main())
