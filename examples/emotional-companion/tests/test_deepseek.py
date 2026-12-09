"""Exercise the actual LangChain/OpenAI wire format without a provider key."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from core.graph import PlannerContext, build_graph
from core.model import configured_model
from core.schema import ResponsePlan, TurnInput


class DeepSeekCompatibilityTests(unittest.TestCase):
    @staticmethod
    def model(url="https://api.deepseek.com/v1"):
        return configured_model({"OPENAI_MODEL": "deepseek-flash", "OPENAI_API_KEY": "test-only",
                                 "OPENAI_BASE_URL": url})

    def test_turns_use_supported_requests_and_validate_tool_arguments(self):
        arguments = {
            "ResponsePlan": {"intent": "回应用户", "tone": "温和", "steps": ["简短回应"]},
            "MemoryProposal": {"facts": [], "lookup_terms": []},
            "DraftAssessment": {"Fact_Accuracy": 10, "fact_claims": [], "max_characters": None,
                                "base_score": 94, "comments": "符合要求"},
            "play_music": {"mood": "放松"},
            "SupportLine": {"empathy": "我陪你一起放松一下。"},
        }
        calls = []

        def respond(client, request, **kwargs):
            body = json.loads(request.content)
            self.assertEqual(request.url.path, "/v1/chat/completions")
            self.assertEqual(body["model"], "deepseek-flash")
            self.assertEqual(body.get("thinking"), {"type": "disabled"})
            self.assertNotIn("parallel_tool_calls", body)
            message = {"role": "assistant", "content": "收到"}
            finish = "stop"
            if "response_format" in body:
                self.assertEqual(body["response_format"], {"type": "json_object"})
                self.assertNotIn("tools", body)
                system = body["messages"][0]
                self.assertEqual(system["role"], "system")
                specification = json.loads(system["content"].splitlines()[-1])
                name = specification["title"]
                self.assertTrue(set(specification["required"]) <= arguments[name].keys())
                calls.append(name)
                message["content"] = json.dumps(arguments[name], ensure_ascii=False)
            elif "tools" in body:
                name = body["tool_choice"]["function"]["name"]
                self.assertEqual([t["function"]["name"] for t in body["tools"]], [name])
                calls.append(name)
                message = {"role": "assistant", "content": None, "tool_calls": [{
                    "id": "call_test", "type": "function",
                    "function": {"name": name, "arguments": json.dumps(arguments[name])},
                }]}
                finish = "tool_calls"
            else:
                calls.append("text")
            return httpx.Response(200, request=request, json={
                "id": "test", "object": "chat.completion", "created": 1, "model": body["model"],
                "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            })

        with tempfile.TemporaryDirectory() as directory, patch.object(httpx.Client, "send", respond):
            graph = build_graph()
            context = PlannerContext(self.model(), Path(directory) / "memory.db")
            for index, prompt in enumerate(("只回收到", "我有点紧张，放首歌吧")):
                turn = TurnInput(user_id="test", turn_id=str(index), user_input=prompt)
                updates = list(graph.stream(turn, context=context, stream_mode="updates"))
                review = updates[-1]["critic"]
                self.assertTrue(review["critic_feedback"].approved)
                if index == 0:
                    self.assertEqual(review["final_response"], "收到")
                else:
                    draft = next(event["executor"] for event in updates if "executor" in event)
                    self.assertEqual([item.name for item in draft["tool_receipts"]], ["play_music"])
                    self.assertIn("模拟播放", review["final_response"])
        self.assertCountEqual(calls, ["ResponsePlan", "MemoryProposal", "text", "DraftAssessment",
                                      "ResponsePlan", "MemoryProposal", "play_music", "SupportLine", "DraftAssessment"])

    def test_schema_failure_retries_only_the_read_only_request(self):
        bodies = []
        valid = {"intent": "回应", "tone": "温和", "steps": ["听用户说"]}

        def respond(client, request, **kwargs):
            bodies.append(json.loads(request.content))
            value = {} if len(bodies) == 1 else valid
            return httpx.Response(200, request=request, json={
                "id": "test", "object": "chat.completion", "created": 1, "model": "deepseek-flash",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {
                    "role": "assistant", "content": json.dumps(value, ensure_ascii=False)}}]})

        with patch.object(httpx.Client, "send", respond):
            result = self.model().with_structured_output(ResponsePlan).invoke("你好")
        self.assertEqual(result.intent, valid["intent"])
        self.assertEqual(len(bodies), 2)
        self.assertTrue(all("tools" not in body for body in bodies))

    def test_other_hosts_keep_native_json_schema_even_for_the_same_model_name(self):
        for host in ("api.openai.com", "api.deepseek.com.example.org"):
            with self.subTest(host=host):
                model = self.model(f"https://{host}/v1")
                self.assertIsNone(model.extra_body)
                runnable = model.with_structured_output(ResponsePlan)
                self.assertIn("response_format", runnable.first.kwargs)
