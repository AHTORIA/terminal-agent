"""Recount only completed V1 editor receipts, never invoke a chat client or read answers."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
STAGE = HERE.parents[1] / "results/r14p/r14p-user_a-q4-all.json"
STAGE_SHA = "9507ecaaa905c8ffce325ae39d532ee3ba3f19583590f82ffb7a48b456b16dcd"
METHODS = ("metaprompt7", "signal_metaprompt7", "gradient7", "signal_gradient7",
           "prompt_memory7", "plain7")
FINAL = "OptimizedPromptOutput"
TOOLS = {"think", "critique", "recommend", FINAL}


def offline():
    """Process-scoped guard, including a ban on local connections and server launch."""
    def guard(event, args):
        if event in ("socket.connect", "socket.bind", "socket.getaddrinfo", "subprocess.Popen",
                     "os.system", "os.spawn", "os.exec", "os.startfile"):
            raise RuntimeError("Network, process launch and inference are outside this audit")
    sys.addaudithook(guard)
    for name in tuple(os.environ):
        if name.upper().startswith(("LANGSMITH_", "LANGCHAIN_", "OPENAI_", "AZURE_OPENAI_", "ANTHROPIC_")):
            os.environ.pop(name, None)
    os.environ.update(LANGSMITH_TRACING="false", LANGCHAIN_TRACING_V2="false",
                      LANGCHAIN_OPENAI_TCP_KEEPALIVE="0", NO_PROXY="*")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(v, sorted_keys=True):
    return sha256(json.dumps(v, sort_keys=sorted_keys, separators=(",", ":"),
                             ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def fingerprint(path):
    return sha256(path.read_text(encoding="utf-8").encode()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def load(args):
    check(fingerprint(STAGE) == STAGE_SHA, "Unexpected release file")
    check(args.run.name == "r14p-user_a-q4", "Only the completed development V1 is permitted")
    stage = read(STAGE)
    meta = stage["run"]
    check(meta == read(args.run / "config.json") and meta["cap"] == "cap" and
          meta["ctx"] == 12288 and meta["output"] == 512, "V1 configuration drift")
    snap = args.snapshot.resolve()
    for key, value in meta["code"].items():
        file = (snap / key).resolve()
        check(snap in file.parents and digest(file.read_text(encoding="utf-8")) == value,
              "Frozen V1 implementation required")
    for key, path in (("harness", "procedure/native.py"), ("server_config", "local_endpoint.py")):
        check(fingerprint(snap / "experiments" / path) == meta[key], "Harness source changed")
    sys.path.insert(0, str(snap / "experiments/procedure_replay"))
    import interface as obs
    import mempabench as mp
    check(all(snap in Path(mod.__file__).resolve().parents for mod in (obs, mp)), "Unexpected import")
    check(meta["raw"] == mp.REVISION and meta["archive"] == mp.HASHES["user_a"]
          and meta["condition"] == mp.CONDITION, "Not the approved simulated archive")
    sessions, probes = mp.load(args.root, actor="user_a")
    views = tuple(map(obs.compact, sessions))
    check(digest([obs.render(s) for s in views]) == meta["visible"]
          and digest([asdict(q) for q in probes]) == meta["probe_sha"], "Visible inputs changed")
    readings = []
    for i, s in enumerate(views):
        entry = read(args.run / "signals" / f"{i:03}.json")
        check(entry["stage"] == "extract" and entry["key"] == digest(obs.render(s)), "Extraction input drift")
        readings.append(obs.verify(s, entry["value"]))
    check([asdict(v) for v in readings] == read(args.run / "verified.json")["readings"],
          "Verified observation drift")
    return stage, obs, views, probes, readings


def choice(row):
    item = row.get("choice")
    if isinstance(item, dict):
        check(item == {"type": "function", "function": {"name": FINAL}}, "Unexpected forced tool")
        return "forced"
    check(item in ("required", None), "Unexpected tool choice")
    return item or "no_tools"


def receipts(method, args, source):
    """Local-only history. Never return raw records from the command-line entrypoint."""
    check(method in METHODS, "Method not on V1 allowlist")
    stage, obs, views, probes, readings = source
    ref = stage["algorithms"][method]
    folder = args.run / method
    record = read(folder / "predictions.json")
    check(record["arm"] == method, "Out of scope")
    for order in ("forward", "reverse"):
        check(digest(record["outcomes"][order]) == ref["outcomes"][order]["digest"], "Reader drift")
    policy = obs.BASE
    calls = 0
    for (end, kind, data), update in zip(obs.schedule(method, views, probes, readings),
                                        record["updates"], strict=True):
        check(end == update["after"], "Prefix mismatch")
        row = read(folder / "edits" / f"{end:03}.json")
        check(row["stage"] == "edit" and row["key"] == digest([method, kind, policy, data]),
              "Editor input mismatch")
        steps = row["http"]
        check(row["cap"] == len(views)-calls and
              0 < len(steps) == update["attempted"] <= row["cap"], "Editor budget mismatch")
        calls += len(steps)
        for req in steps:
            check(req["stage"] == "edit" and req["http"] in (200, 400, 500), "Unexpected status")
            check(set(req.get("tools", ())) | set(req.get("functions", ())) <= TOOLS,
                  "Undocumented tool")
            check(req.get("stop") in (None, "length", "tool_calls", "stop"), "Unexpected termination")
            if req.get("stop") == "length":
                check(req["output"] == stage["run"]["output"], "Unexpected length stop")
        error = row["error"]
        if not error and not obs.accepted(row["value"]):
            error = "over_capacity" if isinstance(row["value"], str) and row["value"].strip() else "empty"
        next_policy = policy if error else row["value"]
        check(update["failure"] == error and update["changed"] == (next_policy != policy)
              and update["new_hash"] == digest(next_policy)
              and update["guide_size"] == len(next_policy), "Incorrect policy transition")
        yield policy, data, update, steps
        policy = next_policy


def transport(calls):
    return dict(attempts=len(calls), http_200=sum(c["http"] == 200 for c in calls),
                complete_usage=sum(type(c.get("input")) is int and type(c.get("output")) is int
                                   for c in calls),
                prompt=sum(c.get("input") or 0 for c in calls),
                output=sum(c.get("output") or 0 for c in calls),
                seconds=round(sum(c["ms"] for c in calls)/1000, 3),
                finish=dict(Counter(str(c.get("stop")) for c in calls)))


def summarize(method, windows, source):
    stage = source[0]
    original = stage["algorithms"][method]
    rows = [calls for _, _, _, calls in windows]
    all_calls = [r for row in rows for r in row]
    usage = transport(all_calls)
    failed = Counter(u["failure"] for _, _, u, _ in windows if u["failure"])
    changes = sum(u["changed"] for _, _, u, _ in windows)
    check(len(rows) == original["editor_windows"] and dict(failed) == original["editor_errors"]
          and changes == original["changes"] and usage == original["editor"], "Published totals differ")
    emitted = lambda c: bool(c.get("functions"))
    term = Counter()
    preceding = Counter()
    forced = Counter()
    for _, _, update, steps in windows:
        last = steps[-1]
        stop = last.get("stop") or "missing"
        failure = update["failure"] or "ok"
        term[f"{failure}/step{len(steps)}/{last['http']}/{stop}"] += 1
        if last["http"] != 200:
            if all(c.get("stop") == "length" and not emitted(c) for c in steps[-3:-1]) and len(steps) >= 3:
                kind = "two_length_without_name"
            elif steps[-2].get("stop") == "length":
                kind = "length_with_"+str(len(steps[-2].get("functions", [])))+"_names"
            else:
                kind = "other"
            preceding[f"{last['http']}/{kind}"] += 1
        if choice(last) == "forced":
            forced[f"{failure}/{stop}/"+("named" if emitted(last) else "unnamed")] += 1
    controls = stage["algorithms"]["none"]["outcomes"]
    same = {o: controls[o]["digest"] == u["digest"] for o, u in original["outcomes"].items()}
    out = dict(windows=len(rows), changes=changes, failures=dict(failed), usage=usage,
               identity_to_no_guide_trials=same, terminal=dict(term),
               immediately_before_transport_error=dict(preceding), forced_final=dict(forced),
               statuses=dict(Counter(str(c["http"]) for c in all_calls)),
               max_observed_input=max(c.get("input") or 0 for c in all_calls),
               max_observed_sum=max((c.get("input") or 0)+(c.get("output") or 0) for c in all_calls),
               transport_failure_hints=sum("failure_hint" in c for c in all_calls if c["http"] != 200))
    if "metaprompt" in method:
        for steps in rows:
            for i, call in enumerate(steps):
                expected = ["think", "critique", FINAL] if i < 4 else [FINAL]
                check(i < 5 and call["tools"] == expected and
                      choice(call) == ("required" if i < 4 else "forced"), "Meta schedule changed")
        out["stages"] = []
        for ix in range(max(map(len, rows))):
            at = [steps[ix] for steps in rows if ix < len(steps)]
            out["stages"].append(dict(
                step=ix+1, n=len(at), http_ok=sum(c["http"] == 200 for c in at),
                length=sum(c.get("stop") == "length" for c in at),
                tool_end=sum(c.get("stop") == "tool_calls" for c in at),
                named_output=sum(FINAL in c.get("functions", ()) for c in at),
                length_with_name=sum(c.get("stop") == "length" and emitted(c) for c in at),
                clean_tool_stop_prefix=sum(len(r) > ix and all(c.get("stop") == "tool_calls"
                                                           for c in r[:ix+1]) for r in rows)))
        out["third_output_stop_followed_by_two_length"] = sum(
            len(s) == 5 and s[2].get("stop") == "tool_calls" and FINAL in s[2].get("functions", [])
            and s[3].get("stop") == s[4].get("stop") == "length" for s in rows)
        out["prior_400_inputs"] = sorted(c[-2]["input"] for c in rows if c[-1]["http"] == 400)
        out["remaining_after_edits"] = len(source[2])-len(all_calls)
    return out


def report(args):
    details = load(args)
    methods = {name: summarize(name, list(receipts(name, args, details)), details) for name in METHODS}
    # Ranges only. Do not export requests, response bodies, model arguments, or a per-session trace.
    for metrics in methods.values():
        if values := metrics.pop("prior_400_inputs", []):
            metrics["prior_400_input_range"] = [min(values), max(values)]
    return dict(phase="V1 public synthetic development, editor receipts only",
                stage_sha256_lf=STAGE_SHA, counter_sha256_lf=fingerprint(Path(__file__)), methods=methods)


def cli():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "run", "snapshot"):
        ap.add_argument("--"+key, type=Path, required=True)
    return ap.parse_args()


if __name__ == "__main__":
    offline()
    print(json.dumps(report(cli()), indent=2, sort_keys=True, allow_nan=False))
