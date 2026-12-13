"""R08. Prepare and replay the pinned single-question dialog protocol against one local GGUF.

The generation process receives only a list of distinct rendered prompts. The separate
score script reconstructs the assignment of anonymized predictions to methods and questions.
Do not commit the private working directory; it contains copyrighted evaluation material.
"""
from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha1, sha256
import json
from pathlib import Path
import random
import statistics
import time
import urllib.request

from local_endpoint import RequestMeter, disable_external, file_sha, serve
from public_data import groups

REF = "snap-research/locomo/3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376/task_eval/gpt_utils.py"
PIN = "64d65dfb6e36e710f8bbbffa5e7764380fe97a7d"
BASE = {"okapi", "lex", "rrf", "mini", "window", "bge", "e5"}
PAIR = {"expanded", "bounded", "empty-difference", "neighbor", "max-window", "two-sided", "ce"}
DEFAULT = ["none", "rrf", "mini", "expanded", "bounded"]
NOT_GIVEN = "Not mentioned in the conversation"
SEED = 1729
WIDTH = 5
PART = 25


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path, data):
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_suffix(".writing")
    with tmp.open("w", encoding="utf8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        f.write("\n")
    tmp.rename(path)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                             separators=(",", ":")).encode("utf8")).hexdigest()


def upstream(directory, fetch=False):
    """Parse only two string constants from the verified file. Never import a remote client."""
    path = directory / "reference" / "gpt_utils.py"
    if not path.exists() and fetch:
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen("https://raw.githubusercontent.com/" + REF, timeout=45) as source:
            raw = source.read(100_000)
    else:
        raw = path.read_bytes()
    if sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() != PIN:
        raise ValueError("Upstream prompt file drift")
    if not path.exists():
        with path.open("xb") as target:
            target.write(raw)
    names = {"QA_PROMPT", "QA_PROMPT_CAT_5"}
    constants = {node.targets[0].id: ast.literal_eval(node.value) for node in ast.parse(raw).body
                 if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                 and node.targets[0].id in names}
    if constants.keys() != names:
        raise ValueError("Prompt names changed")
    return constants


def question(text, temporal, choices):
    if choices:
        if len(choices) != 2 or any(not value.strip() for value in choices):
            raise ValueError("Incomplete adversarial choices")
        return text + " Select the correct answer: (a) {} (b) {}. ".format(*choices)
    return text + (" Use DATE of CONVERSATION to answer with an approximate date." if temporal else "")


def render(history, text, rows, templates, adversarial):
    if len(rows) > WIDTH or len(rows) != len(set(rows)):
        raise ValueError("Duplicate or over budget")
    if any(type(i) is not int or i < 0 or i >= len(history.texts) for i in rows):
        raise ValueError("Invalid source index")
    context = "\n".join(history.times[i] + ": " + history.texts[i] for i in rows)
    template = templates["QA_PROMPT_CAT_5" if adversarial else "QA_PROMPT"]
    return context + "\n\n" + template.format(text)


def decode(text, choices):
    """Return upstream interpretation and whether it used the invalid-short-answer shortcut."""
    if not choices:
        return text.strip(), False
    value = text.strip().lower()
    if len(value) in (1, 3):
        return choices[0 if value in {"a", "(a)"} else 1], value not in {"a", "(a)", "b", "(b)"}
    return value, False


@dataclass(frozen=True)
class Binding:
    block: str
    key: str
    arm: str
    positions: tuple[int, ...]
    message: str
    choices: tuple[str, ...]


def frames(root, methods, templates, data):
    """Bind fixed positions from earlier stages. The same answer options are used across arms."""
    selected = set(methods)
    if not selected or len(selected) != len(methods) or selected - BASE - PAIR - {"none", "mem0"}:
        raise ValueError("Unknown or duplicated reader arm")
    pairs = {}
    if selected & PAIR:
        location = root / "r04-locomo" / "scored"
        pairs = read(location / "predictions.json")
        if any(len(pairs[m]) != 1986 for m in selected & PAIR):
            raise ValueError("Incomplete paired panel")
    rng = random.Random(SEED)
    for k, (history, probes, targets) in enumerate(groups("locomo", data)):
        rankings = {}
        if selected & BASE:
            rankings = read(root / "r03-dense-locomo" / f"group-{k:04d}.json")["rankings"]
        if "mem0" in selected:
            mem = read(root / "r05-mem0-raw" / f"block-{k:02d}.json")
            if len(mem["writes"]) != len(history.texts):
                raise ValueError("Mem0 source count drift")
            rankings["mem0"] = [t["mem0"] for t in mem["predictions"]]
        if any(len(ranking) != len(probes) for ranking in rankings.values()):
            raise ValueError("Number of rankings changed")
        for j, (probe, target) in enumerate(zip(probes, targets, strict=True)):
            options = ()
            if target.kind == "5":
                options = (NOT_GIVEN, target.lure) if rng.random() < .5 else (target.lure, NOT_GIVEN)
            query = question(probe.text, target.kind == "2", options)
            for name in methods:
                if name == "none":
                    rows = ()
                elif name in PAIR:
                    rows = tuple(pairs[name][target.key])
                else:
                    rows = tuple(rankings[name][j][:WIDTH])
                if name not in {"none", "mem0"} and len(rows) != WIDTH:
                    raise ValueError("Top five missing")
                prompt = render(history, query, rows, templates, bool(options))
                yield Binding(target.block, target.key, name, rows, digest(prompt), options), prompt


def schedule(root, data, methods, *, fetch=False):
    prompts = {}
    assignments = []
    for binding, prompt in frames(root, methods, upstream(data, fetch), data):
        if prompts.setdefault(binding.message, prompt) != prompt:
            raise ValueError("Collision")
        assignments.append(binding)
    if len({(a.key, a.arm) for a in assignments}) != 1986 * len(methods):
        raise ValueError("Wrong assignment coverage")
    order = list(prompts)
    random.Random(SEED).shuffle(order)
    config = dict(upstream=PIN, protocol="R08-v1", seed=SEED, budget=WIDTH, temperature=0, output=32,
                  arms=methods, counts=[len(assignments), len(prompts)], order=digest(order),
                  assignments=digest([vars(a) for a in assignments]), source=file_sha(data / "locomo10.json"),
                  reader=file_sha(Path(__file__)), runtime=file_sha(Path(__file__).with_name("local_endpoint.py")),
                  adapter=file_sha(Path(__file__).with_name("public_data.py")))
    return config, assignments, [(k, prompts[k]) for k in order]


def send(url, key, client, meter, prompt):
    before = time.perf_counter()
    meter.rows.clear()
    messages = [{"role": "user", "content": prompt}]
    response = client.post(url.rstrip("/") + "/chat/completions",
                           headers={"Authorization": f"Bearer {key}"},
                           json={"messages": messages, "model": "lab-local", "temperature": 0, "seed": SEED,
                                 "max_tokens": 32, "stream": False, "n": 1})
    if response.status_code != 200:
        raise RuntimeError(f"Local HTTP {response.status_code}")
    result = response.json()["choices"][0]["message"]["content"]
    if not isinstance(result, str) or len(meter.rows) != 1:
        raise ValueError("Invalid completion")
    record = meter.rows[0]
    if record.get("stop") not in {"stop", "length"} or not (0 < record.get("input", 0) < 12000):
        raise ValueError("Missing usage or context overflow")
    return dict(value=result, wall_ms=round((time.perf_counter() - before) * 1000, 2), call=record)


def check_part(block, tasks):
    if len(block) != len(tasks):
        raise ValueError("Missing generations")
    for row, (identifier, prompt) in zip(block, tasks, strict=True):
        if row["id"] != identifier or row["call"].get("http") != 200 or not isinstance(row.get("value"), str):
            raise ValueError("Bad local reader checkpoint")
        sent = sha256(json.dumps([dict(role="user", content=prompt)], ensure_ascii=False,
                                 separators=(",", ":")).encode()).hexdigest()
        if sent != row["call"]["prompt_digest"]:
            raise ValueError("Unexpected HTTP payload")
        if not (0 < row["call"]["input"] < 12000 and 0 <= row["call"]["output"] <= 32):
            raise ValueError("Unexpected token usage")


def run(config, tasks, args):
    if not args.out or not args.model or not args.server:
        raise ValueError("Local --out, --server and --model are required")
    config = dict(config, model=file_sha(args.model), server=file_sha(args.server),
                  smoke=args.smoke, batch=PART)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = args.out / "config.json"
    if manifest.exists():
        if not args.resume or read(manifest)["config"] != config or (args.out / "complete.json").exists():
            raise ValueError("Resume requires an incomplete run with unchanged inputs")
    else:
        if any(args.out.iterdir()):
            raise ValueError("Unexpected files")
        save(manifest, dict(config=config, start=now()))
    meter = RequestMeter()
    parts = {}
    started = time.perf_counter()
    with serve(args.server, args.model, seed=SEED) as (url, key, child), meter.client() as client:
        for n in range(0, len(tasks), PART):
            path = args.out / f"part-{n:05d}.json"
            batch = tasks[n:n+PART]
            if path.exists():
                check_part(read(path), batch)
            else:
                if child.poll() is not None:
                    raise RuntimeError("Local backend exited")
                rows = [dict(id=k, **send(url, key, client, meter, prompt)) for k, prompt in batch]
                check_part(rows, batch)
                save(path, rows)
                print(now(), n + len(rows), len(tasks), round(time.perf_counter() - started, 2),
                      round(statistics.mean(r["wall_ms"] for r in rows), 2), flush=True)
            parts[path.name] = file_sha(path)
    save(args.out / "complete.json", dict(end=now(), tasks=len(tasks), parts=parts))


def parse():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=Path, required=True)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--methods", nargs="+", default=DEFAULT)
    cli.add_argument("--fetch-prompts", action="store_true")
    cli.add_argument("--plan-only", action="store_true")
    cli.add_argument("--server", type=Path)
    cli.add_argument("--model", type=Path)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--smoke", action="store_true")
    return cli.parse_args()


if __name__ == "__main__":
    opts = parse()
    config, _, tasks = schedule(opts.runs, opts.data, opts.methods, fetch=opts.fetch_prompts)
    print(json.dumps(config, ensure_ascii=False), flush=True)
    if not opts.plan_only:
        disable_external()
        run(config, tasks[:6] if opts.smoke else tasks, opts)
