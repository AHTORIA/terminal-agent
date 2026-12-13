"""R08. Score sealed local generation receipts. Strict matching and no benchmark text in exports."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import contextlib
import io
import json
import math
from pathlib import Path
import statistics

from local_endpoint import file_sha
from locomo_reader import (NOT_GIVEN, PART, check_part, decode, digest, groups, read,
                           save, schedule)
from paired import paired
from protocol_metrics import evaluate, locomo_metric
from reference_audit import official


def audited(data, runs, source):
    config = read(source / "config.json")["config"]
    done = read(source / "complete.json")
    plan, links, tasks = schedule(runs, data, config["arms"])
    if config["smoke"] or config["batch"] != PART or any(config[k] != v for k, v in plan.items()):
        raise ValueError("Smoke test or drift in model inputs")
    generated, parts = {}, {}
    for n in range(0, len(tasks), PART):
        part = source / f"part-{n:05d}.json"
        parts[part.name] = file_sha(part)
        rows = read(part)
        check_part(rows, tasks[n:n+PART])
        generated.update((row["id"], row) for row in rows)
    if len(generated) != len(tasks) or done["tasks"] != len(tasks) or done["parts"] != parts:
        raise ValueError("Incomplete run or post-hoc edits")
    return config, links, generated


def measurements(data, links, generated):
    targets = {t.key: t for _, _, gold in groups("locomo", data) for t in gold}
    by_method, official_rows, flat = defaultdict(dict), [], []
    for link in links:
        g = targets[link.key]
        pred = generated[link.message]
        call = pred["call"]
        answer, default = decode(pred["value"], link.choices)
        marker = locomo_metric(answer, g.response, g.kind)
        # The scorer calls upstream code only after generation has finished.
        items = dict(category=int(g.kind), answer=g.response, prediction=answer,
                     evidence=list(g.evidence))
        if link.positions:
            items.update(prediction_context=[g.identifiers[i] for i in link.positions])
        official_rows.append(items)
        metrics = evaluate(g, link.positions, locomo=True, ks=(5,))
        row = dict(block=g.block, kind=g.kind, n_gold=len(g.evidence), n=len(link.positions),
                   included=metrics["included"], f1=marker, invalid_short=int(default),
                   abstention_score=int(g.kind == "5" and marker == 1),
                   not_given_first=int(bool(link.choices) and link.choices[0] == NOT_GIVEN),
                   stop=call["stop"], empty=int(not pred["value"].strip()),
                   recall=metrics.get("recall5"), all=metrics.get("all5"), any=metrics.get("any5"),
                   wall_ms=pred["wall_ms"], input=call["input"], output=call["output"])
        if link.key in by_method[link.arm]:
            raise ValueError("Duplicate assignment")
        by_method[link.arm][link.key] = row
        flat.append(row)
    if any(values.keys() != targets.keys() for values in by_method.values()):
        raise ValueError("Wrong question coverage")
    up = official(data / "reference")
    with contextlib.redirect_stdout(io.StringIO()):
        values, _, recalls = up["eval_question_answering"](official_rows)
    for row, expected, recalled in zip(flat, values, recalls, strict=True):
        if abs(row["f1"] - expected) > 1e-12:
            raise ValueError("Disagrees with upstream F1")
        if row["n_gold"] and row["n"] and abs(row["recall"] - recalled) > 1e-12:
            raise ValueError("Disagrees with upstream evidence metric")
    return by_method


def summary(rows):
    visible = [r for r in rows if r["included"]]
    scored = [r for r in rows if r["kind"] == "5"]
    if not rows:
        return dict(n=0)

    def mean(values, key):
        return statistics.mean(r[key] for r in values) if values else None

    return dict(n=len(rows), score=mean(rows, "f1"),
                exact_score_one=sum(r["f1"] == 1 for r in rows),
                zero_score=sum(r["f1"] == 0 for r in rows),
                n_adversarial=len(scored), invalid_short=sum(r["invalid_short"] for r in scored),
                invalid_short_successes=sum(r["invalid_short"] * r["abstention_score"] for r in scored),
                adversarial_first=mean([r for r in scored if r["not_given_first"]], "f1"),
                adversarial_second=mean([r for r in scored if not r["not_given_first"]], "f1"),
                n_with_sources=len(visible), recall=mean(visible, "recall"),
                any_hit=mean(visible, "any"), complete=mean(visible, "all"),
                mean_if_complete=mean([r for r in visible if r["all"]], "f1"),
                mean_without_hit=mean([r for r in visible if not r["any"]], "f1"),
                billed_as_standalone={k: sum(r[k] for r in rows) for k in ("input", "output", "wall_ms")},
                median_ms=statistics.median(r["wall_ms"] for r in rows), stops=dict(Counter(r["stop"] for r in rows)),
                empty=sum(r["empty"] for r in rows), mean_slots=mean(rows, "n"))


def compare(arm_a, arm_b, keys):
    items = [(arm_a[k], arm_b[k]) for k in keys]
    delta = paired([a["f1"] for a, b in items], [b["f1"] for a, b in items], [a["block"] for a, _ in items])
    transitions = Counter()

    def sign(t):
        return "up" if t > 1e-12 else ("down" if t < -1e-12 else "tie")

    for a, b in items:
        if a["included"]:
            transitions[f'evidence_{sign(a["recall"] - b["recall"])}_answer_{sign(a["f1"] - b["f1"])}'] += 1
    return dict(paired=delta, changes=dict(sorted(transitions.items())))


def adjust(values):
    ordered = sorted(values.items(), key=lambda t: t[1])
    current, output = 0., {}
    for i, (name, p) in enumerate(ordered):
        if not (0 <= p <= 1 and math.isfinite(p)):
            raise ValueError("Invalid p")
        current = max(current, (len(ordered) - i) * p)
        output[name] = min(1., current)
    return output


def report(table):
    template = next(iter(table.values()))
    groups = {"all": list(template), "primary": [k for k, r in template.items() if r["kind"] != "5"],
              "multiple": [k for k, r in template.items() if r["included"] and r["n_gold"] > 1],
              "single": [k for k, r in template.items() if r["included"] and r["n_gold"] == 1]}
    groups.update({f"category_{i}": [k for k, r in template.items() if r["kind"] == str(i)] for i in range(1, 6)})
    by_arm = {name: {part: summary([arm[k] for k in keys]) for part, keys in groups.items()}
              for name, arm in table.items()}
    main = [("mini", "rrf", "primary"), ("bounded", "expanded", "multiple")]
    comparisons = {}
    for a, b, group in main + [("bounded", "expanded", "primary"), ("bounded", "mini", "primary"),
                               ("mem0", "bge", "primary"), ("mem0", "mini", "primary"),
                               ("mini", "bge", "primary"), ("bge", "lex", "primary"),
                               *((m, "none", "primary") for m in table if m != "none")]:
        if a in table and b in table and groups[group]:
            comparisons[f"{a}-{b}-{group}"] = compare(table[a], table[b], groups[group])
    names = ["-".join(key) for key in main]
    holm = (adjust({k: comparisons[k]["paired"]["block_sign"]["p_two_sided"] for k in names})
            if set(names) <= comparisons.keys() else None)
    return dict(arms=by_arm, comparisons=comparisons, holm_block_sign=holm)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config, links, generated = audited(args.data, args.runs, args.source)
    table = measurements(args.data, links, generated)
    rows = report(table)
    rows["config"] = config
    rows["scoring"] = file_sha(Path(__file__))
    rows["observed"] = dict(unique=len(generated), logical=len(links), upstream_agreement=len(links),
                            input=sum(g["call"]["input"] for g in generated.values()),
                            output=sum(g["call"]["output"] for g in generated.values()),
                            wall_ms=sum(g["wall_ms"] for g in generated.values()),
                            complete_receipt=file_sha(args.source / "complete.json"), metrics=digest(table))
    truth = [t for _, _, gold in groups("locomo", args.data) for t in gold]
    rows["constant_no_evidence"] = {split: statistics.mean(locomo_metric(NOT_GIVEN, t.response, t.kind)
                                                            for t in subset)
                                     for split, subset in (("all", truth),
                                                           ("primary", [t for t in truth if not t.abstain]))}
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        raise ValueError("Use a fresh output path")
    save(args.out / "summary.json", rows)
    # Numeric diagnostics only. No public text, answer options or model completions in the export.
    save(args.out / "numeric.json", table)
    print(json.dumps({k: [arm["primary"]["score"], arm["all"]["score"]] for k, arm in rows["arms"].items()}))


if __name__ == "__main__":
    main()
