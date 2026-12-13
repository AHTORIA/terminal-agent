"""Real-model measurements for the official LangMem algorithms. No paid fallback."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path[:0] = [str(EXP), str(EXP / "echo_langmem")]
from local_endpoint import RequestMeter, disable_external, file_sha, serve
from verify_source import COMMIT, installed

disable_external()
os.environ["LANGCHAIN_OPENAI_TCP_KEEPALIVE"] = "0"
for _key in tuple(os.environ):
    if _key.upper().startswith(("ANTHROPIC_", "LANGSMITH_", "OPENAI_", "AZURE_OPENAI_")):
        os.environ.pop(_key)
os.environ["LANGSMITH_TRACING"] = "false"
from langchain_openai import ChatOpenAI
from langsmith import tracing_context

TREE = "545495f5d02a283e3ea7c8c40102565a646969a97ab79e527369b0f765e2ad82"


def fingerprint():
    if installed() != TREE:
        raise ValueError("Expected unmodified LangMem 103dbd0 sources")
    return {"langmem_commit": COMMIT, "langmem_sources": TREE, "python": sys.version.split()[0],
            "packages": {p: version(p) for p in ("langmem", "trustcall", "langchain", "langchain-core",
                                                "langgraph", "langsmith", "openai", "langchain-openai",
                                                "httpx", "pydantic", "numpy", "scipy")}}


def digest(value):
    content = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return sha256(content.encode()).hexdigest()


def write_once(file: Path, data):
    content = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n"
    file.parent.mkdir(parents=True, exist_ok=True)
    if file.exists():
        if file.read_bytes() != content.encode():
            raise ValueError(f"Refusing overwrite of {file.name}")
        return
    tmp = file.with_suffix(".writing")
    with tmp.open("x", encoding="utf8", newline="\n") as out:
        out.write(content)
    tmp.rename(file)


class Meter(RequestMeter):
    """Observe HTTP requests and protocol status, never headers or raw model reasoning."""
    def __init__(self):
        super().__init__()
        self.stage = "unassigned"
        self.max_requests = None
        self.tokens = 0
        self.start_clock = time.perf_counter()

    def start(self, request):
        if self.max_requests is not None and len(self.rows) >= self.max_requests:
            raise RuntimeError("Per-trial call budget used")
        body = json.loads(request.content)
        if body.get("stream") or request.url.path != "/v1/chat/completions":
            raise ValueError("Expected a non-streaming local model request")
        super().start(request)
        self.rows[-1].update(stage=self.stage,
                             output_limit=body.get("max_completion_tokens",body.get("max_tokens")),
                             schema_digest=digest(body.get("response_format",{})),
                             tools=[x["function"]["name"] for x in body.get("tools", [])],
                             choice=body.get("tool_choice"), body=digest(body))

    def finish(self, response):
        super().finish(response)
        row = self.rows[-1]
        if row.get("http") != 200:
            # Persist a closed category, never error bodies (they may echo input).
            try:
                message=str(response.json().get("error",{})).lower()
            except (ValueError,AttributeError):
                message=""
            classes=(("context",("context size","context length","context window","exceed_context_size",
                                  "larger than the context","too many tokens","n_ctx")),
                     ("tool",("tool_call","tool call","tool choice","tool message","tool_choice")),
                     ("grammar",("grammar","json_schema","json schema")),
                     ("template",("template","jinja")))
            row["failure_hint"]=next((k for k,tests in classes if any(v in message for v in tests)),"other")
            return
        self.tokens += (row.get("input") or 0) + (row.get("output") or 0)
        choice = response.json()["choices"][0]["message"]
        output = choice.get("content") or ""
        row["functions"] = [call["function"]["name"] for call in choice.get("tool_calls") or ()]
        if row["schema"] == "GeneralResponse":
            try:
                decision = json.loads(output)
                row["update_bit"] = bool(decision["update_prompt"])
                row["produced_text"] = bool(decision.get("new_prompt", "").strip())
            except (AttributeError, ValueError, TypeError, KeyError):
                row["malformed"] = True

    def reset(self):
        self.rows.clear()
        self.stage = "unassigned"
        self.tokens = 0
        self.start_clock = time.perf_counter()

    def logs(self):
        return dict(http=list(self.rows), elapsed_s=round(time.perf_counter() - self.start_clock, 3))


def aggregate(calls):
    return dict(attempts=len(calls), http_200=sum(r["http"] == 200 for r in calls),
                tokens_metered=sum(type(r.get("input")) is int and type(r.get("output")) is int for r in calls),
                prompt=sum(r.get("input") or 0 for r in calls), output=sum(r.get("output") or 0 for r in calls),
                finish=dict(Counter(str(r.get("stop")) for r in calls)),
                functions=dict(Counter(n for r in calls for n in r.get("functions", []))),
                http_seconds=round(sum(r.get("ms", 0) for r in calls)/1000, 3))


@contextmanager
def live(server, model, *, seed, output, ctx=12288):
    fingerprint()
    meter = Meter()
    with serve(server, model, seed=seed, ctx=ctx) as (url, key, proc), meter.client() as client:
        with tracing_context(enabled=False):
            chat = ChatOpenAI(model="lab-local", base_url=url, api_key=key, use_responses_api=False,
                              max_retries=0, timeout=150, temperature=0., seed=seed, max_tokens=output,
                              http_client=client)
            yield chat, meter, proc


def config(args):
    return {**fingerprint(), "seed": args.seed, "model": file_sha(args.model), "server": file_sha(args.server),
            "output": args.output, "temp": 0., "ctx": 12288, "harness": file_sha(__file__),
            "server_config": file_sha(EXP / "local_endpoint.py")}


def add_cli(parser):
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--output", type=int, default=512)
    parser.add_argument("--resume", action="store_true")
