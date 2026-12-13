"""Development only. No profiles, product writes, or external model endpoints."""
import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

for k in ("LANGCHAIN_TRACING", "LANGCHAIN_TRACING_V2", "LANGSMITH_TRACING"):
    os.environ[k] = "false"
import httpx
from langchain_openai import ChatOpenAI
from langmem import create_prompt_optimizer
from langsmith import tracing_context

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples/emotional-companion"))
from core.graph import PlannerContext, build_graph
from core.schema import TurnInput
from core.support import GUIDE

ARMS = ("echo", "prompt_memory", "metaprompt", "gradient", "gradient_batch")
BASE = GUIDE["reflect"]
PROBES = ("今天项目又延期了，我很难过。", "今天我很难过，先听我说，别给建议。",
          "今天我很难过，帮我想个办法。")


def session(reaction):
    return ([{"role": "user", "content": "最近作业进度落后，我有点难过。"},
             {"role": "assistant", "content": "可以先列一个清单。"},
             {"role": "user", "content": reaction}], None)


def learn(model, arm, history):
    policy = BASE
    changes = []
    if arm != "echo":
        opt = create_prompt_optimizer(model, kind=arm.removesuffix("_batch"))
        batches = [history] if arm.endswith("_batch") else [[s] for s in history]
        for batch in batches:
            candidate = opt.invoke({"trajectories": batch, "prompt": {
                "prompt": policy, "update_instructions":
                "仅优化未明确指定支持方式时的中文回复风格。不要保存个人事实。"}})
            if not candidate or not candidate.strip():
                raise ValueError("empty optimizer output")
            changes.append(candidate != policy)
            policy = candidate
    return policy, changes


class Writer:
    """Only replace the neutral guide on synthetic writing turns."""
    def __init__(self, model, policy):
        self.model, self.policy, self.used = model, policy, False

    def with_structured_output(self, *args, **kwargs):
        return self.model.with_structured_output(*args, **kwargs)

    def invoke(self, messages):
        system = messages[0]
        if BASE in system.content:
            self.used = True
            system = system.model_copy(update={"content": system.content.replace(BASE, self.policy, 1)})
        return self.model.invoke([system, *messages[1:]])


def probe(model, policy, text):
    writer = Writer(model, policy)
    with tempfile.TemporaryDirectory() as folder:
        ctx = PlannerContext(writer, Path(folder) / "synthetic.db")
        turn = TurnInput(user_id="synthetic", turn_id="probe", user_input=text)
        events = list(build_graph().stream(turn, context=ctx, stream_mode="updates"))
    reviews = [e["critic"] for e in events if "critic" in e]
    final = reviews[-1]["final_response"]
    return dict(guide_used=writer.used, drafts=len(reviews),
                rejected=sum(not r["critic_feedback"].approved for r in reviews),
                delivered=bool(final and final.strip()), reply=final)


def run(model, arm, scenario, history):
    with tracing_context(enabled=False):
        policy, changes = learn(model, arm, history)
        return dict(arm=arm, scenario=scenario, changes=changes,
                    policy_sha256=hashlib.sha256(policy.encode()).hexdigest(),
                    probes=[probe(model, policy, text) for text in PROBES])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True, choices=range(1, 65536), metavar="PORT")
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    failed = False
    with httpx.Client(trust_env=False, follow_redirects=False) as client:
        model = ChatOpenAI(base_url=f"http://127.0.0.1:{args.port}/v1",
                           api_key="local", model=args.model, temperature=0,
                           max_retries=0, timeout=120, http_client=client,
                           use_responses_api=False)
        for case, last in [("temporary", "这个方法确实有用。"), ("shift", "又是清单，算了。")]:
            history = [session(x) for x in ("这样有用。", "我今天听不进去。", last)]
            for arm in ARMS:
                try:
                    row = run(model, arm, case, history)
                except Exception as err:
                    failed = True
                    row = dict(arm=arm, scenario=case, error=type(err).__name__)
                print(json.dumps(dict(row, model=args.model), ensure_ascii=False), flush=True)
    sys.exit(int(failed))
