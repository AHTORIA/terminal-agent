"""Replay the saved drafts against a configured real reviewer. Use --check for acceptance."""

import argparse
import json
import sys
from pathlib import Path

BASELINE = Path(__file__).parent / "results" / "venue-grounding-before.json"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--example", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(args.example.resolve()))
    from langgraph.runtime import Runtime
    from core.graph import PlannerContext, critic_node, route_after_critic
    from core.schema import AgentState
    from main import configured_model

    base = json.loads(BASELINE.read_text(encoding="utf8"))
    runtime = Runtime(context=PlannerContext(configured_model()))
    passed = True
    for case in base["cases"]:
        state = AgentState(user_id="demo", turn_id=case["case"], user_input=base["question"],
                           plan=base["plan"], draft_count=1, draft_response=case["draft"],
                           retrieved_memories=case["retrieved_memories"])
        update = critic_node(state, runtime)
        route = route_after_critic(state.model_copy(update=update))
        approved = case["expected_approval"] and (bool(case["retrieved_memories"]) or not hasattr(update["critic_feedback"], "Fact_Accuracy"))
        correct = route == ("approved" if approved else "rewrite")
        passed &= correct and update["final_response"] == (case["draft"] if approved else None)
        print(json.dumps({"case": case["case"], "score": update["critic_feedback"].score, "route": route,
                          "comments": update["critic_feedback"].comments, "final_response": update["final_response"]},
                         ensure_ascii=False), flush=True)
    return int(args.check and not passed)


if __name__ == "__main__":
    sys.exit(main())
