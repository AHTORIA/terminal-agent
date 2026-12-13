"""Scripted model only. Native optimizers and Echo graph run unmodified."""
import json
import unittest
import httpx
from pilot import ARMS, ChatOpenAI, run, session

NEW = "先倾听具体处境，暂不主动列方案。"


def respond(request):
    data = json.loads(request.content)
    tools = [t["function"]["name"] for t in data.get("tools", [])]
    if tools:
        name = next(k for k in ["recommend", "OptimizedPromptOutput", "think"] if k in tools)
        args = dict(think=dict(thought="test"),
                    recommend=dict(warrants_adjustment=True, hypotheses="tone",
                                   full_recommendations="listen"),
                    OptimizedPromptOutput=dict(analysis="test", improved_prompt=NEW))[name]
        message = dict(role="assistant", content=None, tool_calls=[
            dict(id="call1", type="function", function=dict(name=name, arguments=json.dumps(args)))])
    else:
        schema = data.get("response_format", {}).get("json_schema", {}).get("name")
        outputs = dict(GeneralResponse=dict(logic="test", update_prompt=True, new_prompt=NEW),
                       ResponsePlan=dict(intent="支持", tone="温和", steps=["回应"]),
                       MemoryProposal=dict(facts=[], lookup_terms=[]),
                       DraftAssessment=dict(Fact_Accuracy=10, fact_claims=[], max_characters=None,
                                            base_score=100, comments="通过"))
        body = json.dumps(outputs[schema]) if schema else (
            "项目延期这件事，我在听。" if NEW in data["messages"][0]["content"] else "项目延期了，我在这里。")
        message = dict(role="assistant", content=body)
    return httpx.Response(200, json=dict(id="fake", object="chat.completion", created=1, model="fake",
        choices=[dict(index=0, message=message, finish_reason="tool_calls" if tools else "stop")]))


class Contract(unittest.TestCase):
    def test_paths(self):
        with httpx.Client(transport=httpx.MockTransport(respond)) as client:
            model = ChatOpenAI(model="fake", api_key="fake", base_url="http://127.0.0.1:1/v1",
                               http_client=client, max_retries=0, use_responses_api=False)
            for arm in ARMS:
                with self.subTest(arm=arm):
                    r = run(model, arm, "mock", [session("嗯"), session("算了")])
                    self.assertEqual(len(r["changes"]), 0 if arm=="echo" else 1 if arm.endswith("batch") else 2)
                    self.assertEqual([p["guide_used"] for p in r["probes"]], [True, False, False])
                    self.assertTrue(all(p["delivered"] for p in r["probes"]))
                    self.assertEqual(["我在听" in p["reply"] for p in r["probes"]], [arm!="echo", False, False])


if __name__ == "__main__":
    unittest.main()
