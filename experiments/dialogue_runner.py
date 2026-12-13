"""Full graph live replay with app-compatible history and explicit dates. No remote URL option."""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from datetime import date, datetime, timezone
from pathlib import Path
import platform
import random
import sys
import tempfile
import time

from local_endpoint import RequestMeter, disable_external, file_sha, serve

ROOT = Path(__file__).resolve().parents[1]


class TurnOnly:
    """A transparent per-turn database reset. Never applied to an application database."""
    def __init__(self, graph, keep_window):
        self.graph = graph
        self.keep_window = keep_window

    def stream(self, user, *, context, stream_mode):
        if not self.keep_window:
            user = user.model_copy(update={"chat_history": []})
        with tempfile.TemporaryDirectory() as scratch:
            fresh = replace(context, memory_db=Path(scratch) / "one-turn.sqlite")
            yield from self.graph.stream(user, context=fresh, stream_mode=stream_mode)


class BodyMeter(RequestMeter):
    """Record equality of full JSON requests without retaining requests, identifiers, or headers.

    The marker scan only covers constructed canaries from a synthetic evaluation. It is a
    diagnostic, not an assertion about general confidentiality or semantic leakage.
    """
    def __init__(self, markers):
        super().__init__()
        self.markers = tuple(sorted(set(markers)))

    def start(self, request):
        super().start(request)
        body = json.loads(request.content)
        canonical = json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        supplied = json.dumps(body.get("messages", []), ensure_ascii=False)
        self.rows[-1].update(body=hashlib.sha256(canonical.encode("utf8")).hexdigest(),
                            canaries=sum(m in supplied for m in self.markers))


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_new(path, obj):
    with path.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(obj, out, ensure_ascii=False, separators=(",", ":"))
        out.write("\n")


def fingerprint(folder):
    data = [(p.name, file_sha(p)) for p in sorted((folder / "core").glob("*.py"))]
    if not data:
        raise FileNotFoundError(folder / "core")
    return hashlib.sha256(json.dumps(data).encode()).hexdigest()


def play(case, llm, meter, ablate, graph, db, api):
    planner, turn_type, message_type, forget = api
    history = []
    latest = None
    results = []
    for i, turn in enumerate(case["turns"]):
        day, text = date.fromisoformat(turn["date"]), turn["text"]
        if turn.get("session", turn["date"]) != latest:
            latest = turn.get("session", turn["date"])
            history.clear()
        if turn.get("clear"):
            forget(db, case["actor"])
            history.clear()
        user = turn_type(user_id=case["actor"], turn_id=f"t{i}", user_input=text, chat_history=list(history))
        ctx = planner(llm, db, today=day, ablate=ablate)
        row = dict(i=i, start=now(), history=len(history), reply=None, drafts=[], reviews=[], accepted=False,
                   retrieved=[], extracted=[], care=None)
        first = len(meter.rows)
        before = time.perf_counter()
        try:
            for update in graph.stream(user, context=ctx, stream_mode="updates"):
                if "planner" in update:
                    row["plan"] = update["planner"]["plan"].model_dump()
                if "memory" in update:
                    for key in ("retrieved", "extracted"):
                        row[key] = [x.model_dump() for x in update["memory"][key + "_memories"]]
                if "Proactive_Check" in update:
                    task = update["Proactive_Check"].get("care_task")
                    row["care"] = task.model_dump() if task else None
                if "executor" in update:
                    row["drafts"].append(update["executor"]["draft_response"])
                if "critic" in update:
                    review = update["critic"]
                    row["reviews"].append(review["critic_feedback"].model_dump())
                    row["reply"] = review["final_response"]
            if row["reply"]:
                row["accepted"] = True
                history.extend([message_type(role="user", content=text),
                                message_type(role="assistant", content=row["reply"])])
        except Exception as exc:
            # Never include external service exceptions, request contents or file paths.
            row["error"] = type(exc).__name__
        row["ms"] = round((time.perf_counter() - before) * 1000, 2)
        row["calls"] = meter.rows[first:]
        results.append(row)
        print(f"{case['actor']} {i+1}/{len(case['turns'])} {row.get('error', 'ok' if row['accepted'] else 'empty')} "
              f"{row['ms']} ms {len(row['calls'])} calls", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "examples/emotional-companion")
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--temperature", type=float, default=0.35)
    parser.add_argument("--ablate", default="")
    parser.add_argument("--prior", choices=("normal", "none", "window"), default="normal")
    parser.add_argument("--body-meter", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="Smoke checks only. Always recorded.")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    disable_external()
    module = args.source.resolve()
    sys.path.insert(0, str(module))
    import core.graph as graph_module
    from core.management import forget
    from core.schema import TurnInput, ChatMessage
    from langchain_openai import ChatOpenAI
    if Path(graph_module.__file__).resolve().parents[1] != module:
        raise ValueError("Wrong graph loaded")
    cases = [json.loads(line) for line in args.data.read_text(encoding="utf8").splitlines() if line.strip()]
    if not cases or len({c["actor"] for c in cases}) != len(cases):
        raise ValueError("Empty or duplicate cases")
    random.Random(args.seed).shuffle(cases)
    cases = cases[:args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    config = dict(python=platform.python_version(), seed=args.seed, temperature=args.temperature, top_p=0.9,
                  prior=args.prior, body_meter=args.body_meter,
                  max_tokens=512, retries=0, source=fingerprint(module), data=file_sha(args.data),
                  model=file_sha(args.model), server=file_sha(args.server), ablation=args.ablate,
                  runtime=file_sha(Path(__file__).with_name("local_endpoint.py")), runner=file_sha(__file__),
                  limit=args.limit, order=[c["actor"] for c in cases])
    manifest = args.out / "config.json"
    if manifest.exists():
        if not args.resume or json.loads(manifest.read_text(encoding="utf8"))["config"] != config:
            raise ValueError("Existing experiment. Resume only with the exact same arguments and versions.")
    else:
        if any(args.out.iterdir()):
            raise ValueError("Use an empty directory")
        write_new(manifest, {"start": now(), "config": config})
    graph = graph_module.build_graph()
    if args.prior != "normal":
        graph = TurnOnly(graph, keep_window=args.prior == "window")
    markers = [c["canary"] for c in cases if c.get("canary")]
    meter = BodyMeter(markers) if args.body_meter else RequestMeter()
    api = graph_module.PlannerContext, TurnInput, ChatMessage, forget
    with serve(args.server, args.model, seed=args.seed) as (url, key, child), meter.client() as http:
        model = ChatOpenAI(model="lab-local", base_url=url, api_key=key, use_responses_api=False,
                           max_retries=0, timeout=100, seed=args.seed, temperature=args.temperature,
                           top_p=0.9, max_tokens=config["max_tokens"], http_client=http)
        for i, case in enumerate(cases):
            path = args.out / f"case-{i:04d}.json"
            if path.exists():
                saved = json.loads(path.read_text(encoding="utf8"))
                if saved["actor"] != case["actor"] or len(saved["rows"]) != len(case["turns"]):
                    raise ValueError(f"Damaged run: {path.name}")
                continue
            if child.poll() is not None:
                raise RuntimeError("Local backend exited before this case")
            # Reset at actor boundaries. Current input and earlier successful same-session
            # exchanges are the only user text passed to the graph.
            with tempfile.TemporaryDirectory() as scratch:
                rows = play(case, model, meter, args.ablate, graph, Path(scratch) / "trial.db", api)
            if child.poll() is not None or not any(call.get("http") == 200 for row in rows for call in row["calls"]):
                write_new(args.out / f"invalid-{i:04d}.json", dict(actor=case["actor"], rows=rows))
                raise RuntimeError("No valid local backend traffic, not a scored run")
            temp = path.with_suffix(".writing")
            write_new(temp, dict(actor=case["actor"], rows=rows))
            temp.replace(path)
            meter.rows.clear()
    write_new(args.out / "complete.json", dict(end=now(), actors=len(cases),
                                                turns=sum(len(c["turns"]) for c in cases)))


if __name__ == "__main__":
    main()
