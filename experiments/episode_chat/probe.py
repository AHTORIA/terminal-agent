"""Public R34 dev wiring check. A constant writer is not an efficacy test."""
from __future__ import annotations

import argparse
import json
import sys
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace

from langchain_core.messages import AIMessage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runtime
from benchmarks.longitudinal_chat import api


class Double:
    def __init__(self):
        self.view = None

    def with_structured_output(self, schema):
        def answer(messages):
            if schema.__name__ == "DraftAssessment":
                return dict(Fact_Accuracy=10, fact_claims=[], max_characters=None,
                            base_score=90, comments="开发接线检查。")
            raise ValueError("Unexpected node " + schema.__name__)
        return SimpleNamespace(invoke=answer)

    def invoke(self, messages):
        self.view = json.loads(messages[-1].content)
        return AIMessage(content="我在听。")


def run(directory):
    semantic = runtime.encoder.load_encoder(str(directory))
    count = 0
    lengths = []
    for pair in api.dev():
        for side in ("a", "b"):
            model = Double()
            app = runtime.Application(arm="forest", model=model, semantic=semantic)
            try:
                turns = pair[side]["turns"]
                for t in turns:
                    if not app.step(**t):
                        raise ValueError("Missing delivery in dev")
                    count += 1
                if model.view["chat_history"]:
                    raise ValueError("Unexpected session carry-over")
                picked = [r["words"] for r in model.view["user_quotes"]]
                # Check the known development cases only. This code never runs
                # inside the actual adapter or a blind evaluation worker.
                if pair["id"] == "D04":
                    expected = [runtime.book.addendum(turns[1]["text"])]
                else:
                    expected = [t["text"] for t in turns[:-3]]
                if not expected or not all(expected) or picked != expected:
                    raise ValueError("Development evidence mismatch " + pair["id"] + side)
                lengths.append(len(picked))
            finally:
                app.close()
    return dict(mock=True, delivered=count, terminal_quotes=lengths)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--meter", type=Path, required=True)
    args = parser.parse_args()
    with args.meter.open("x", encoding="utf-8") as log, redirect_stderr(log):
        print(json.dumps(run(args.encoder)))
