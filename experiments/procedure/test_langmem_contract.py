"""No network. Official LangMem, Trustcall and LangChain with scripted HTTP responses.

These are contractual control-flow checks, NEVER evidence of model performance.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from local_endpoint import disable_external

disable_external()
import httpx
from langchain_openai import ChatOpenAI
from langmem import create_prompt_optimizer, create_multi_prompt_optimizer
from langmem.utils import get_prompt_extraction_schema

BEFORE = "Follow the user's support preferences."
AFTER = "Ask consent before advice."


def input_data():
    return {
        "prompt": {"name": "care", "prompt": BEFORE, "update_instructions": "Keep rules local."},
        "trajectories": [([{"role": "user", "content": "I'm discouraged."},
                           {"role": "assistant", "content": "Make a checklist."}], "I felt rushed.")],
    }


def improved(value=AFTER):
    return "OptimizedPromptOutput", {"analysis": "fixture", "improved_prompt": value}


class Contracts(unittest.TestCase):
    def setUp(self):
        self.answers, self.calls = [], []

        def answer(request):
            self.assertEqual(request.url.host, "127.0.0.1")
            body = json.loads(request.content)
            self.calls.append(body)
            self.assertTrue(self.answers, "Unexpected call")
            spec = self.answers.pop(0)
            msg = {"role": "assistant"}
            if isinstance(spec, tuple):
                name, arguments = spec
                self.assertIn(name, [t["function"]["name"] for t in body["tools"]])
                msg.update(content="", tool_calls=[{
                    "id": f"id{len(self.calls)}", "type": "function",
                    "function": {"name": name, "arguments": json.dumps(arguments)}}])
            else:
                msg.update(content=json.dumps(spec))
            payload = {"id": "cmpl-test", "object": "chat.completion", "created": 1, "model": "mock",
                       "choices": [{"index": 0, "message": msg,
                                    "finish_reason": "tool_calls" if "tool_calls" in msg else "stop"}],
                       "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
            return httpx.Response(200, json=payload)

        client = httpx.Client(transport=httpx.MockTransport(answer), trust_env=False)
        self.addCleanup(client.close)
        self.model = ChatOpenAI(api_key="local-test-only", base_url="http://127.0.0.1:1/v1",
                                model="lab-local", use_responses_api=False, http_client=client, max_retries=0)

    def run_optimizer(self, kind, config=None):
        result = create_prompt_optimizer(self.model, kind=kind, config=config).invoke(input_data())
        self.assertFalse(self.answers)
        text = json.dumps(self.calls[0]["messages"])
        self.assertIn("I felt rushed.", text)
        self.assertIn(BEFORE, text)
        self.assertIn("Keep rules local.", text)
        return result

    def test_decision_bit_ignored_by_prompt_memory(self):
        self.answers = [dict(logic="fixture", update_prompt=False, new_prompt="")]
        self.assertEqual(self.run_optimizer("prompt_memory"), "")

    def test_prompt_memory_keeps_false_nonempty(self):
        self.answers = [dict(logic="fixture", update_prompt=False, new_prompt=AFTER)]
        self.assertEqual(self.run_optimizer("prompt_memory"), AFTER)

    def test_gradient_stops_without_replacement(self):
        self.answers = [("think", {"thought": "fixture"}), ("recommend", {"warrants_adjustment": False})]
        self.assertEqual(self.run_optimizer("gradient"), BEFORE)
        self.assertEqual(len(self.calls), 2)

    def test_gradient_replacement(self):
        self.answers = [("think", {"thought": "fixture"}),
                        ("recommend", {"warrants_adjustment": True, "hypotheses": "fixture",
                                       "full_recommendations": "fixture"}), improved()]
        self.assertEqual(self.run_optimizer("gradient"), AFTER)
        self.assertEqual(len(self.calls), 3)

    def test_meta_final_step_overwrites_earlier_answers(self):
        self.answers = [improved(BEFORE)] * 4 + [improved()]
        self.assertEqual(self.run_optimizer("metaprompt"), AFTER)
        self.assertEqual(len(self.calls), 5)

    def test_meta_no_recommendation(self):
        self.answers = [improved("No recommendations.")]
        self.assertEqual(self.run_optimizer("metaprompt", {"max_reflection_steps": 1}), BEFORE)

    def test_meta_retains_variables(self):
        schema = get_prompt_extraction_schema("Try {style}")
        with self.assertRaises(ValueError):
            schema(analysis="fixture", improved_prompt="forget the style")
        self.assertEqual(schema(analysis="fixture", improved_prompt="Use {style}").improved_prompt, "Use {style}")

    def test_multi_routes_but_no_when_rule_in_classifier(self):
        self.answers = [("Classify", {"reasoning": "fixture", "which": ["care"]}),
                        dict(logic="fixture", update_prompt=True, new_prompt=AFTER)]
        prompt = input_data()
        single = {**prompt.pop("prompt"), "when_to_update": "ONLY_WITH_APPROVAL"}
        prompt["prompts"] = [single, dict(name="other", prompt="Keep quiet.")]
        result = create_multi_prompt_optimizer(self.model, kind="prompt_memory").invoke(prompt)
        self.assertEqual([x["prompt"] for x in result], [AFTER, "Keep quiet."])
        self.assertNotIn("ONLY_WITH_APPROVAL", json.dumps(self.calls[0]["messages"]))
        self.assertEqual(len(self.calls), 2)


if __name__ == "__main__":
    unittest.main()
