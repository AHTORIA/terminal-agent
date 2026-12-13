"""Reconstruct PersonaMem strict MCQ scores from a complete anonymous paired trajectory."""
from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from pm_data import (FINGERPRINTS, METHODS, REVISION, SEED, digest, fingerprint,
                     load, read_plan, require, select_keys, write_new)
from quiz import order, prompt

RESAMPLES = 10_000


def ratio(n, total):
    return [n, total, round(100 * n / total, 4) if total else None]


def interval(values):
    values.sort()
    return [round(percentile(values, p), 4) for p in (0.025, 0.975)]


def percentile(values, p):
    h = p * (len(values) - 1)
    lo = int(h)
    return values[lo] if lo + 1 == len(values) else values[lo] + (h - lo) * (values[lo + 1] - values[lo])


def pair(keys, labels, by_question, method, reference):
    per_person = defaultdict(list)
    for key in keys:
        truth = labels[key].gold
        row = by_question[key]
        per_person[labels[key].persona].append(int(row[method] == truth) - int(row[reference] == truth))
    blocks = [(sum(g), len(g)) for _, g in sorted(per_person.items())]
    rng = random.Random(SEED)
    values = []
    for _ in range(RESAMPLES):
        draw = rng.choices(blocks, k=len(blocks))
        values.append(100 * sum(d for d, _ in draw) / sum(n for _, n in draw))
    wins = sum(row.count(1) for row in per_person.values())
    losses = sum(row.count(-1) for row in per_person.values())
    return {"wins": wins, "losses": losses, "ties": len(keys) - wins - losses,
            "difference_pp": round(100 * (wins - losses) / len(keys), 4),
            "persona_bootstrap95_pp": interval(values), "persona_groups": len(blocks),
            "macro_difference_pp": round(100 * statistics.mean(d / n for d, n in blocks), 4)}


def score(keys, labels, by_question, methods, comparisons):
    require(len(keys) == len(set(keys)) and set(keys) == set(by_question), "Missing or duplicated question")
    require(all(set(by_question[k]) == set(methods) for k in keys), "Incomplete methods")
    require(all(v in (None, "a", "b", "c", "d") for k in keys for v in by_question[k].values()),
            "Not a four-choice prediction")
    metrics = {}
    for method in methods:
        person = defaultdict(list)
        task = defaultdict(list)
        choices = Counter()
        for key in keys:
            choice = by_question[key][method]
            truth = labels[key]
            hit = int(choice == truth.gold)
            task[truth.category].append(hit)
            person[truth.persona].append(hit)
            choices[choice or "missing"] += 1
        metrics[method] = {
            "correct": ratio(sum(sum(block) for block in person.values()), len(keys)),
            "persona_macro_percent": round(100 * statistics.mean(map(statistics.mean, person.values())), 4),
            "choice_counts": dict(sorted(choices.items())),
            "by_task": {k: ratio(sum(row), len(row)) for k, row in sorted(task.items())},
        }
    return {
        "micro_format": ["hits", "total", "percent"],
        "condition_scores": metrics,
        "paired_differences": {
            f"{method}-minus-{ref}": pair(keys, labels, by_question, method, ref)
            for method, ref in comparisons if method in methods and ref in methods
        }, "bootstrap": {"unit": "persona", "draws": RESAMPLES, "seed": SEED, "CI": "percentile"},
    }


def usage_summary(requests):
    result = {}
    for method, records in requests.items():
        times = sorted(r["elapsed_ms"] for r in records)
        inputs = [r["request"].get("input") for r in records]
        outputs = [r["request"].get("output") for r in records]
        result[method] = {
            "attempts": len(records),
            "request_errors": sum(bool(r["error"]) for r in records),
            "missing_choice": sum(r["pred"] is None for r in records),
            "per_request_ms": {"median": round(statistics.median(times), 3),
                               "p95_interpolated": round(percentile(times, 0.95), 3)},
            "total_request_seconds": round(sum(times) / 1000, 3),
            "input_tokens_known": sum(x or 0 for x in inputs),
            "output_tokens_known": sum(x or 0 for x in outputs),
            "missing_token_counts": sum(a is None or b is None for a, b in zip(inputs, outputs)),
        }
    return result


def score_run(data, plans, path):
    inputs, contexts, labels = load(data, with_labels=True)
    plan = read_plan(plans, inputs, contexts)
    with path.open(encoding="utf8") as stream:
        header = json.loads(next(stream))
        config = header["config"]
        require(config["revision"] == REVISION and config["dataset"] == "PersonaMem-v1/32k", "Wrong benchmark")
        require(config["selection_sha256"] == plan["selection_sha256"], "Wrong retrieval plan")
        require(config["seed"] == SEED and config["temperature"] == 0 and config["attempts"] == 1, "Wrong setup")
        require(config["mode"] in {"choice", "free"}, "Unknown reader mode")
        require(config["max_new_tokens"] == (32 if config["mode"] == "choice" else 128), "Wrong token budget")
        for name, filename in (("reader_source", "quiz.py"), ("adapter_source", "pm_data.py")):
            source = (Path(__file__).parent / filename).read_text(encoding="utf8").encode()
            require(config[name] == digest(source), "Reader or adapter source changed")
        methods = config["methods"]
        require(set(methods) <= set(METHODS) and len(set(methods)) == len(methods) > 0, "Wrong methods")
        keys = select_keys(data, inputs, config["per_persona"])
        require(config["item_sha256"] == fingerprint(keys) and len(keys) == config["question_count"],
                "Selection mismatch")
        requests, by_question = defaultdict(list), defaultdict(dict)
        rows = list(order(keys, methods))
        prompt_checks = 0
        finished = None
        for n, line in enumerate(stream):
            record = json.loads(line)
            require(n < len(rows) and (record["id"], record["method"]) == rows[n], "Wrong run order")
            k, m = rows[n]
            item = inputs[k]
            req = record["request"]
            history = contexts[item.thread]
            msgs = prompt(item, history, m, plan["selected"])
            encoded = json.dumps(msgs, ensure_ascii=False, separators=(",", ":")).encode()
            if req.get("prompt_digest") is not None:
                require(req["prompt_digest"] == digest(encoded), "Unexpected model prompt")
                prompt_checks += 1
            else:
                require(bool(record["error"]), "Missing prompt record")
            if record["error"]:
                require(record["pred"] is None, "A transport failure cannot count as success")
            else:
                require(req.get("http") == 200, "Bad transport metadata")
            requests[m].append(record)
            by_question[k][m] = record["pred"]
            finished = record.get("completed_utc")
    require(sum(map(len, requests.values())) == len(rows), "Incomplete run, resume before scoring")
    comparisons = [("bge", "bm25"), ("bm25", "none"), ("bge", "none"), ("bge", "recent"),
                   ("rrf", "bm25"), ("rrf", "bge"), ("bge", "full")]
    result = score(keys, labels, by_question, methods, comparisons)
    result.update({
        "configuration": config, "data_sha256": FINGERPRINTS,
        "started_utc": header.get("started_utc"), "completed_utc": finished,
        "checked_prompt_digests": prompt_checks, "usage": usage_summary(requests),
        "raw_log_sha256_normalized_lf": digest(path.read_text(encoding="utf8").encode()),
        "predictions": by_question,
    })
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--plans", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = score_run(args.data, args.plans, args.run)
    write_new(args.out, result)
    for name, values in result["condition_scores"].items():
        print(name, values["correct"], result["usage"][name]["request_errors"], "transport errors")
    print(json.dumps(result["paired_differences"], ensure_ascii=False))


if __name__ == "__main__":
    main()
