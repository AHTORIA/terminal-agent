"""Export compact public receipts from finalized research runs. No text or secret fields."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import json

from local_endpoint import file_sha

BASE = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(output, path, value):
    dest = output / path
    dest.parent.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    if dest.exists():
        if dest.read_text(encoding="utf8") != blob:
            raise ValueError(f"Mismatched output at {dest}. Use a new directory.")
        return
    with dest.open("x", encoding="utf8", newline="\n") as handle:
        handle.write(blob)


def full_chat(source, data):
    import dialogue_score
    score = dialogue_score.score(data, source)
    if score != read(source / "score.json"):
        raise ValueError("Recomputed scores do not match")
    missing, causes = Counter(), Counter()
    evidence, query = 0, 0
    http = Counter()
    for _, _, t, row in dialogue_score.cases(data, source):
        if not row.get("reply"):
            if row.get("error"):
                missing[row["error"]] += 1
                causes[row["calls"][-1]["schema"] if row["calls"] else "before_HTTP"] += 1
            else:
                missing[f"not_approved_after_{len(row['drafts'])}_drafts"] += 1
        if t["task"] in {"recall", "trend"}:
            import re
            query += 1
            present = " ".join(m["value"] for m in row["retrieved"])
            anchors = [a for a in t.get("anchor", "").split("&&") if a]
            evidence += int(bool(anchors) and all(re.search(a, present, re.I) for a in anchors))
        http.update(c.get("http") for c in row["calls"])
    return dict(inputs=read(source / "config.json"), completion=read(source / "complete.json"),
                errors_by_step=causes, not_delivered=missing, transport=http,
                retrieval_anchor=dict(queries=query, all_present=evidence), metrics=score["metrics"],
                files={f.name: file_sha(f) for f in sorted(source.glob("*.json"))})


def source_selection(source):
    result = read(source / "scored" / "summary.json")
    if file_sha(source / "panels.jsonl") != result["panel_sha"]:
        raise ValueError("Panel digest mismatch")
    for seed, row in result.pop("by_seed").items():
        yield f"seed-{seed}.json", row
    result["decisions"] = file_sha(source / "scored/decisions.jsonl")
    encoders = {}
    for f in source.glob("*.json"):
        if f.name != "config.json":
            encoders[f.stem] = {k: v for k, v in read(f).items() if k != "scores"}
    yield "manifest.json", dict(result, encoders=encoders)


def public_retrieval(source, track, data):
    from protocol_metrics import evaluate, summary
    from public_data import groups
    from paired import paired
    result = read(source / "summary.json")
    if result["settings"]["track"] != track:
        raise ValueError("Unexpected task")
    if (source / "rankings.json").is_file():
        result["rankings_sha"] = file_sha(source / "rankings.json")
        return result
    values, hashes = {}, {}
    for ix, (_, _, targets) in enumerate(groups(track, data)):
        path = source / f"group-{ix:04d}.json"
        hashes[path.name] = file_sha(path)
        raw = read(path)
        for name, orders in raw["rankings"].items():
            bank = values.setdefault(name, [])
            for target, order in zip(targets, orders, strict=True):
                row = evaluate(target, order, locomo=track == "locomo", ks=(1, 5, 10, 50))
                bank.append(row)
    sides = {}
    main = "recall5" if track == "locomo" else "all5"
    for name, rows in values.items():
        if summary(rows) != result["metrics"][name]["overall"]:
            raise ValueError("Offline rank verification failed")
        if name != "lex":
            sides[name] = paired([r[main] for r in rows if r["included"]],
                                 [r[main] for r in values["lex"] if r["included"]],
                                 [r["block"] for r in rows if r["included"]])
    result["contrasts_minus_lex"] = sides
    if track == "locomo":
        result["per_conversation"] = {m: {block: summary([r for r in rows if r["block"] == block])
                                         for block in sorted(set(r["block"] for r in rows))}
                                      for m, rows in values.items()}
        result["without_malformed"] = {m: summary([r for r in rows if not r["malformed"]])
                                       for m, rows in values.items()}
        result["hashes"] = hashes
    else:
        import hashlib
        result["hash_ordered_concatenation_sha256"] = hashlib.sha256("".join(hashes.values()).encode()).hexdigest()
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", required=True, type=Path, help="contains runs/ and public/")
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--chat", type=Path, default=BASE / "benchmarks/dialogue/dev.jsonl")
    cli.add_argument("names", nargs="+")
    opts = cli.parse_args()
    for name in opts.names:
        if Path(name).name != name or name in {".", ".."}:
            raise ValueError("Invalid name")
        source = opts.work / "runs" / name
        if name.startswith("r01-") or (source / "case-0000.json").is_file():
            value = full_chat(source, opts.chat)
        elif name == "r02":
            for key, value in source_selection(source):
                save(opts.out, Path("r02") / key, value)
            continue
        elif name.startswith("r03-"):
            value = public_retrieval(source, read(source / "settings.json")["track"], opts.work / "public")
        elif name == "r02c" or name.startswith("r04-"):
            location = source if name == "r02c" else source / "scored"
            value = read(location / "summary.json")
            field = "by_seed" if name == "r02c" else "bounded_minus"
            for key, obj in value.pop(field).items():
                save(opts.out, Path(name) / f"{field}-{key}.json", obj)
            value["pred_sha"] = file_sha(location / ("predictions.jsonl" if name == "r02c" else "predictions.json"))
        else:
            raise ValueError(f"Unrecognized run type: {name}")
        save(opts.out, Path(name) / "summary.json", value)
        print("Verified", name, flush=True)


if __name__ == "__main__":
    main()
