"""Live, controlled memory/critic probe; run separately from the offline suite."""

import argparse
import json
import sys
import tempfile
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--example", type=Path, default=Path(__file__).resolve().parents[1],
                        help="example directory of the checkout to measure")
    args = parser.parse_args()
    # Load every production node from the selected checkout, including its SQLite query.
    sys.path.insert(0, str(args.example.resolve()))
    from langgraph.runtime import Runtime
    from core.graph import PlannerContext, critic_node, executor_node, memory_node, route_after_critic
    from core.schema import AgentState, ResponsePlan
    from main import configured_model
    from test_critic_routes import ScriptedModel, structured

    plan = ResponsePlan(intent="用用户指定的称呼打招呼", tone="自然亲切", steps=["用称呼问好"])
    greeting = "请用之前约定的称呼跟我打个招呼。"
    fixed_draft = "青柚七号，见到你真高兴"
    scenarios = [
        ("over_limit", greeting, fixed_draft),
        ("at_limit", greeting, "青柚七号，见到你真好"),
        ("override", "这次放宽到50字。" + greeting, fixed_draft),
    ]
    facts = [{"key": "preferred_name", "value": "青柚七号"},
             {"key": "reply_length", "value": "以后回复不超过10字"}]
    with tempfile.TemporaryDirectory() as directory:
        db = Path(directory) / "probe.sqlite3"
        real = Runtime(context=PlannerContext(configured_model(), db))
        def memory_runtime(proposed: list[dict[str, str]], terms: list[str]) -> Runtime:
            proposal = structured("MemoryProposal", {"facts": proposed, "lookup_terms": terms})
            return Runtime(context=PlannerContext(ScriptedModel(messages=iter([proposal])), db))

        seed = AgentState(user_id="ab-user", turn_id="seed", user_input="请叫我青柚七号。以后回复不超过10字。", plan=plan)
        inserted = memory_node(seed, memory_runtime(facts, []))
        assert {item.key for item in inserted["extracted_memories"]} == {"preferred_name", "reply_length"}
        for case, question, draft in scenarios:
            state = AgentState(user_id="ab-user", turn_id=case, user_input=question, plan=plan)
            memories = memory_node(state, memory_runtime([], ["preferred_name"]))
            state = state.model_copy(update={**memories, "draft_response": draft, "draft_count": 1})
            reviews = []
            while True:
                state = state.model_copy(update=critic_node(state, real))
                route = route_after_critic(state)
                reviews.append({"draft": state.draft_response, "score": state.critic_feedback.score,
                                "comments": state.critic_feedback.comments, "route": route})
                if route != "rewrite":
                    break
                state = state.model_copy(update=executor_node(state, real))
            print(json.dumps({"case": case, "keys": [m.key for m in state.retrieved_memories],
                              "reviews": reviews, "final": state.final_response}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
