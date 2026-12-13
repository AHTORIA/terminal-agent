"""Independent aggregate export for LoCoMo source alignment. Does not import Mem0."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
from collections import Counter

from local_endpoint import file_sha
from public_data import locomo
from protocol_metrics import summary, evaluate
from paired import paired


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def score(source, histories, limit):
    by_method, hashes, timings, coverage, warnings = {}, {}, [], [], Counter()
    calls, search_times, writes, linked = [], [], [], []
    none, failures, seconds = 0, 0, 0.
    for i, (history, questions, targets) in enumerate(histories[:limit]):
        path = source / f"block-{i:02d}.json"
        run = read(path)
        hashes[path.name] = file_sha(path)
        if len(run["writes"]) != len(history.texts) or len(run["search"]) != len(questions):
            raise ValueError("Incomplete block")
        writes.extend(run["writes"])
        times = run["write_ms"]
        timings.extend(times)
        warnings.update(run["warnings"])
        failures += sum(run["write_failures"].values())
        calls.extend(run["requests"])
        seconds += run["seconds"]
        search_times.extend(q["ms"] for q in run["search"])
        linked.extend(q["unique"] for q in run["search"])
        none += sum(q["notes"] == 0 for q in run["search"])
        active = {j for j, n in enumerate(run["writes"]) if n}
        for pred, target, info in zip(run["predictions"], targets, run["search"], strict=True):
            if len(pred["mem0"]) != info["unique"] or any(len(v) > 10 for v in pred.values()):
                raise ValueError("Budget mismatch")
            if not set(pred["mem0"]) <= active:
                raise ValueError("Source without recorded write")
            if target.evidence and not target.abstain:
                in_store = {target.identifiers[j] for j in active}
                coverage.append(int(set(target.evidence) <= in_store))
            for name, ranked in pred.items():
                by_method.setdefault(name, []).append(evaluate(target, ranked, locomo=True))
    blocks = [r["block"] for r in by_method["mem0"] if r["included"]]
    methods, tests = {}, {}
    for name, values in by_method.items():
        methods[name] = dict(overall=summary(values),
                             blocks={b: summary([r for r in values if r["block"] == b]) for b in sorted(set(blocks))})
        if name != "mem0":
            tests[name] = paired([r["all10"] for r in by_method["mem0"] if r["included"]],
                                 [r["all10"] for r in values if r["included"]], blocks)
    return dict(n_blocks=limit, turn_count=len(writes), indexed=sum(bool(x) for x in writes),
                notes=sum(writes), calls=len(calls), input=sum(x["input"] for x in calls),
                output=sum(x["output"] for x in calls), length_stops=sum(x["stop"] == "length" for x in calls),
                errors=failures, warnings=warnings, available_all=sum(coverage), sources_n=len(coverage),
                empty_results=none, mean_unique=statistics.mean(linked), queries=len(linked),
                seconds=seconds, median_write_ms=statistics.median(timings), median_search_ms=statistics.median(search_times),
                metrics=methods, mem0_minus=tests, blocks_sha256=hashes)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for opt in ("data", "run", "out"):
        cli.add_argument("--" + opt, type=Path, required=True)
    args = cli.parse_args()
    report = read(args.run / "summary.json")
    config = read(args.run / "settings.json")
    if config["smoke"] or report["settings"] != config or config["data"] != file_sha(args.data):
        raise ValueError("Invalid configuration")
    histories = list(locomo(args.data))
    summary_data = dict(settings=config, summary_sha=file_sha(args.run / "summary.json"),
                        score_sha=file_sha(__file__), blocked_connections=report["blocked_connections"],
                        counts=report["counts"], subsets={})
    for cap in sorted({config["blocks"], 2}):
        res = score(args.run, histories, cap)
        if cap == config["blocks"] and res["metrics"] != report["results"]:
            raise ValueError("Scores changed")
        if res["calls"] != int(config["infer"]) * res["turn_count"]:
            raise ValueError("Unexpected call count")
        summary_data["subsets"][cap] = res
        print(cap, res["indexed"], res["sources_n"],
              {k: round(v["overall"]["all10"], 4) for k, v in res["metrics"].items()})
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x", encoding="utf8", newline="\n") as f:
        json.dump(summary_data, f, indent=1, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
