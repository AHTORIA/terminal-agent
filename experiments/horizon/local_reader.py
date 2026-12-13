"""Fixed four-arm local Qwen trial. Defaults to no execution. No labels or hosted service."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import statistics
import sys
import time

from source import HERE, LETTERS, corpus, encode, ensure_private, load, parser, reader, require, sha
from actions import READER
from plan import collect
sys.path.insert(0, str(HERE.parent))
from local_endpoint import RequestMeter, file_sha, serve

SEED = 1729
CTX = 12288


def payload(text, m):
    return dict(model="lab-local", temperature=0., seed=SEED, stream=False, max_tokens=8,
                grammar="root ::= [" + LETTERS[:m] + "]",
                messages=[dict(role="user", content=text)],
                chat_template_kwargs={"enable_thinking": False}, logprobs=True, top_logprobs=8)


def address(k, method, payload):
    value = json.dumps(payload["messages"], separators=(",", ":"), ensure_ascii=False)
    return dict(key=k, method=method, prompt_digest=sha(value))


def trial(data, work, split, release):
    rows = corpus(work, split, release)
    records = collect(work, rows, split, True)
    expected = {}
    api = reader(data, "horizon/evaluate.py")
    for row in rows:
        k = row["key"]
        if k not in records:
            continue
        rec = records[k]
        require(set(rec["reader"]) == (set(READER) if rec["status"] == "ok" else set()), "Incomplete trial")
        for method in READER:
            q = payload(rec["reader"].get(method, ""), len(row["options"]))
            expected[sha("local/r11/v1/" + k + "/" + method)] = (address(k, method, q), q)
    ordered = [expected[key] for key in sorted(expected)]
    require(len(ordered) == len(READER)*len(records), "Schedule collision")
    headers = [h for h, _ in ordered]
    config = dict(dataset="HorizonBench", split=split, sample=load(work/split/"policy.json")["sample"],
                  projection=load(work/split/"source.json")["projection"],
                  forecasts=load(work/split/"trial.json")["forecasts"],
                  prompts=sha(encode(headers)), n=len(ordered), ctx=CTX, attempts=1,
                  options={k: v for k, v in payload("", 5).items() if k != "messages"},
                  reader=sha(Path(__file__).read_text(encoding="utf8")),
                  endpoint=sha((HERE.parent/"local_endpoint.py").read_text(encoding="utf8")))
    return config, ordered, api["extract_letter"]


def validate(path, spec, ordered, binary=None):
    """Check all completed requests (including failures) against the exact plan; never reissue."""
    with path.open("rb") as stream:
        header = json.loads(next(stream))
        require(header["config"] == spec and (binary is None or binary == header["binary"]),
                "Different model, binary, prompts, or policy")
        rows = []
        for i, line in enumerate(stream):
            require(line.endswith(b"\n") and i < len(ordered), "Damaged or extra request")
            row = json.loads(line)
            locator, request = ordered[i]
            require(all(row[k] == v for k, v in locator.items()), "Unrecognized request")
            require(row["request"].get("prompt_digest", locator["prompt_digest"]) == locator["prompt_digest"],
                    "HTTP boundary saw another prompt")
            require(row["pred"] == "" or (len(row["pred"]) == 1 and
                    row["pred"] in request["grammar"].split("[")[1][:-1]), "Invalid saved letter")
            require(not row["pred"] or row["request"].get("http") == 200, "Missing response")
            rows.append(row)
    return header["binary"], rows


def ask(client, url, key, meter, request, parse):
    start = time.perf_counter()
    previous = len(meter.rows)
    pred, error, letters = "", None, {}
    valid = False
    offered = request["grammar"].split("[")[1][:-1]
    if request["messages"][0]["content"]:
        try:
            response = client.post(url + "/chat/completions", headers={"Authorization": "Bearer " + key},
                                   json=request, timeout=180)
            response.raise_for_status()
            turn = response.json()["choices"][0]
            answer = turn["message"]["content"]
            pred = parse(answer)
            valid = bool(pred) and answer.strip() == pred and pred in offered
            if pred not in offered:
                pred = ""
            # Optional telemetry only. Never store arbitrary output or use it to change the decision.
            entries = (turn.get("logprobs") or {}).get("content") or []
            for entry in (entries[0].get("top_logprobs") or []) if entries else []:
                token, value = entry.get("token"), entry.get("logprob")
                if token in tuple(offered) and isinstance(value, (int, float)) and math.isfinite(value):
                    letters[token] = value
        except Exception as exc:
            error = type(exc).__name__
    else:
        error = "NoHistory"
    usage = dict(meter.rows[-1]) if len(meter.rows) > previous else {}
    usage.pop("schema", None)
    if usage.get("stop") not in (None, "stop", "length", "eos"):
        usage["stop"] = "other"
    return dict(pred=pred, error=error, request=usage, single_letter=valid, logprobs=letters,
                elapsed_ms=round((time.perf_counter()-start)*1000, 3))


def append(stream, row):
    stream.write(encode(row))
    stream.flush()
    os.fsync(stream.fileno())


def run(args):
    spec, schedule, parse = trial(args.data, args.work, args.split, args.release_holdout)
    print("split", args.split, "requests", spec["n"], "prompts_sha256", spec["prompts"], flush=True)
    for method in READER:
        sizes = [len(p["messages"][0]["content"]) for h, p in schedule if h["method"] == method]
        print(method, "characters min/median/max/total", min(sizes), statistics.median(sizes), max(sizes), sum(sizes))
    if not args.run_local:
        return
    require(args.out and args.server and args.model, "--run-local needs --server, --model and --out")
    ensure_private(args.out)
    require(args.out.resolve().is_relative_to((args.work / args.split).resolve()) and args.out.suffix == ".jsonl",
            "Keep this private JSONL under work/<split>/")
    binary = dict(model=file_sha(args.model), server=file_sha(args.server))
    start_at = 0
    if args.out.exists():
        start_at = len(validate(args.out, spec, schedule, binary)[1])
    if start_at == len(schedule):
        print("Run already complete")
        return
    with args.out.open("ab" if start_at or args.out.exists() else "xb") as stream:
        if not args.out.stat().st_size:
            append(stream, dict(config=spec, binary=binary))
        meter = RequestMeter()
        failures = 0
        with serve(args.server, args.model, seed=SEED, ctx=CTX) as (url, secret, proc), meter.client() as client:
            require(url.startswith("http://127.0.0.1:"), "Require local inference")
            for i, (locator, request) in enumerate(schedule[start_at:], start_at + 1):
                require(proc.poll() is None, "Local server exited")
                row = ask(client, url, secret, meter, request, parse)
                append(stream, locator | row)
                if i <= start_at + 3 or i % 20 == 0 or i == len(schedule):
                    print(i, "/", len(schedule), "http", row["request"].get("http"), "parsed", bool(row["pred"]),
                          "ms", row["elapsed_ms"], flush=True)
                failures = failures + 1 if row["error"] not in (None, "NoHistory") else 0
                require(failures < 3, "Three consecutive local errors. Inspect the service before resuming")
    require(len(validate(args.out, spec, schedule, binary)[1]) == len(schedule), "Missing attempted rounds")
    print("Trial complete. Score separately.")


if __name__ == "__main__":
    cli = parser()
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--dry-run", action="store_true")
    modes.add_argument("--run-local", action="store_true")
    cli.add_argument("--server", type=Path)
    cli.add_argument("--model", type=Path)
    cli.add_argument("--out", type=Path)
    run(cli.parse_args())
