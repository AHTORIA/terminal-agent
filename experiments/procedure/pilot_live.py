"""Real loopback replay of the five-arm 1fd63cc pilot, preserving all errors and costs.

No opinions or optimizer reasoning are saved. The common history is synthetic.
Diagnostic only. No human empathy claim, calibration or held-out evaluation.
"""
from __future__ import annotations

from argparse import ArgumentParser
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from native import EXP, add_cli, aggregate, config, digest, file_sha, live, write_once
import pilot

PILOT = "1fd63cc2e9dbbe2c0bd8addebd240e23b2fdf583"


def trajectories():
    for scenario, final in (("temporary", "这个方法确实有用。"), ("shift", "又是清单，算了。")):
        yield scenario, [pilot.session(x) for x in ("这样有用。", "我今天听不进去。", final)]


def signature(args):
    files = [p for p in sorted((EXP.parent / "examples/emotional-companion/core").glob("*.py"))]
    if not files:
        raise ValueError("Missing graph source")
    return {**config(args), "kind": "real_model_synthetic_implementation_probe", "source_commit": PILOT,
            "pilot": file_sha(pilot.__file__), "program": file_sha(__file__),
            "graph": digest([(p.name, file_sha(p)) for p in files]),
            "inputs": digest([pilot.BASE, pilot.ARMS, list(trajectories()), pilot.PROBES])}


def run_one(model, meter, scenario, history, arm):
    meter.reset()
    meter.stage = "optimize"
    started = time.perf_counter()
    result = dict(arm=arm, scenario=scenario, changes=[], probes=[], error=None)
    try:
        policy, changes = pilot.learn(model, arm, history)
        result.update(policy_hash=digest(policy), chars=len(policy), changes=changes)
        # Only for local inspection of a synthetic developer experiment. Never put
        # raw replies, personalized text or prompt bodies in the release directory.
        result["policy"] = policy
        for i, text in enumerate(pilot.PROBES):
            meter.stage = f"probe-{i}"
            record = pilot.probe(model, policy, text)
            result["probes"].append(record)
    except Exception as err:
        result["error"] = {"type": type(err).__name__, "stage": meter.stage}
        if type(err) is ValueError and str(err) == "empty optimizer output":
            result["error"]["empty"] = True
    result["ms"] = round(1000 * (time.perf_counter() - started), 2)
    result["http"] = list(meter.rows)
    return result


APPROVED = {"think","critique","recommend","OptimizedPromptOutput"}


def numeric(calls):
    # Upstream tool names are generated tokens. Never export arbitrary strings.
    result = aggregate(calls)
    names = {}
    for key,count in result["functions"].items():
        label = key if key in APPROVED else "other"
        names[label] = names.get(label, 0) + count
    result["functions"] = names
    return result


def checkpoint(path, model, meter, server, scenario, history, arm):
    claim = path.with_suffix(".pending")
    if any(path.with_suffix(s).exists() for s in (".pending", ".interrupted", ".writing")):
        raise RuntimeError("Unresolved pilot attempt. Audit transport before continuing.")
    if path.exists():
        result = json.loads(path.read_bytes())
    else:
        if server.poll() is not None:
            raise RuntimeError("Backend exited before an arm")
        with claim.open("x",encoding="utf8") as f:
            f.write(digest([scenario,history,arm]))
        result = run_one(model,meter,scenario,history,arm)
        if server.poll() is not None:
            write_once(path.with_suffix(".interrupted"),result)
            raise RuntimeError("Backend exited. Attempt recorded separately.")
        write_once(path,result)
        claim.unlink()
    if (scenario, arm) != (result["scenario"], result["arm"]):
        raise ValueError("Out of order")
    return result


def public(row):
    optimizer = [r for r in row["http"] if r["stage"] == "optimize"]
    probes = [r for r in row["http"] if r["stage"] != "optimize"]
    return dict(scenario=row["scenario"], arm=row["arm"], error=row["error"], ms=row["ms"],
                changed=row["changes"], policy_size=row.get("chars"), complete_probes=len(row["probes"]),
                probes=[{k: d[k] for k in ("guide_used", "drafts", "rejected", "delivered")} for d in row["probes"]],
                optimizer=numeric(optimizer), chat=numeric(probes),
                update_bits=[(c.get("update_bit"), c.get("produced_text")) for c in optimizer
                             if c["schema"] == "GeneralResponse"],
                unrequested_changes=sum(c.get("update_bit") is False and c.get("produced_text") is True
                                       for c in optimizer), raw_sha=digest(row))


def main():
    cli = ArgumentParser(description=__doc__)
    add_cli(cli)
    args = cli.parse_args()
    if args.out.exists() and not args.resume:
        raise ValueError("Already started; use --resume with the identical definition")
    ident = signature(args)
    write_once(args.out / "config.json", ident)
    results = []
    with live(args.server, args.model, seed=args.seed, output=args.output) as (model, meter, server):
        for scenario, history in trajectories():
            for arm in pilot.ARMS:
                path = args.out / f"{scenario}-{arm}.json"
                result = checkpoint(path,model,meter,server,scenario,history,arm)
                row = public(result)
                results.append(row)
                print(scenario, arm, row["error"], row["optimizer"]["attempts"], row["complete_probes"],
                      [r["delivered"] for r in row["probes"]], flush=True)
    complete = sum(r["complete_probes"] for r in results)
    if not any(r["optimizer"]["http_200"] for r in results):
        raise ValueError("No real optimizer traffic. Not a scored experiment.")
    if signature(args) != ident:
        raise ValueError("Source changed during experiment")
    write_once(args.out / "summary.json", dict(config=ident, declared_probes=30, completed=complete, arms=results))
    # Preserve upstream pilot convention for an individual method error even
    # after writing a complete accounting of all attempts.
    return int(any(r["error"] is not None for r in results))


if __name__ == "__main__":
    raise SystemExit(main())
