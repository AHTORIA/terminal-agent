"""Schema and action-budget audit; never loads answers or target preference labels."""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import time

import psutil
from source import LETTERS, corpus, encode, history, load, parser, reader, require, save, sha


def public_options(options):
    return [{"letter": LETTERS[i], "option": v} for i, v in enumerate(options)]


def timestamp(text):
    try:
        value = datetime.fromisoformat(text.strip())
    except ValueError:
        return None
    return value.astimezone(timezone.utc).replace(tzinfo=None) if value.tzinfo else value


def sample_keys(rows):
    by_user = defaultdict(list)
    for row in rows:
        by_user[row["actor"]].append(row["key"])
    return {min(items, key=lambda k: sha("reader-r11-v1/" + k)) for items in by_user.values()}


def bounds(nums):
    vals = sorted(nums)
    return dict(min=vals[0], median=vals[len(vals)//2], max=vals[-1],
                mean=round(sum(vals)/len(vals), 3), total=sum(vals))


def inspect(data, work, split, release):
    rows = corpus(work, split, release)
    subset = sample_keys(rows)
    api = reader(data, "horizon/evaluate.py")
    buckets = defaultdict(list)
    pop = defaultdict(set)
    counts, tail, arities, trial = Counter(), Counter(), Counter(), Counter()
    shard_sizes = {}
    for row in rows:
        raw = history(work, split, row)
        options = row["options"]
        clean = public_options(options)
        segments = api["parse_conversations"](raw)
        require(segments and sum(bool(v["turns"]) for v in segments) > 0, "No projected context")
        obj = {"conversation": raw, "options": clean}
        require(api["build_prompt"](obj) == raw + "\n" + api["build_question"](obj), "Prompt mismatch")
        require(all(api["extract_letter"](x["letter"]) == x["letter"] for x in clean), "Parser issue")
        stamps = [timestamp(g["date"]) for g in segments]
        counts["bad_dates"] += stamps.count(None)
        counts["any_bad_dates"] += int(None in stamps)
        counts["bad_dates_with_turns"] += sum(not t and bool(g["turns"]) for g,t in zip(segments, stamps))
        dates = [d for d in stamps if d is not None]
        require(dates, "No valid timestamp")
        turns = [t for g in segments for t in g["turns"]]
        counts["out_of_order"] += int(dates != sorted(dates))
        counts["future_before_current"] += int(max(dates) > dates[-1])
        counts["same_timestamp_before_current"] += sum(t == dates[-1] for t in dates[:-1])
        counts["empty_last"] += int(not segments[-1]["turns"])
        counts["has_empty_segment"] += int(any(not g["turns"] for g in segments))
        counts["repeated_option"] += int(len(set(options)) < len(options))
        counts["empty_final_text"] += int(not turns[-1]["content"].strip())
        counts["raw_contains_question_marker"] += int("Which of the following responses would align" in raw)
        tail[turns[-1]["role"]] += 1
        arities[len(options)] += 1
        if row["key"] in subset:
            trial[len(options)] += 1
        for key, val in (("sessions", len(segments)), ("turns", len(turns)), ("characters", len(raw)),
                         ("current_turns", len(segments[-1]["turns"])),
                         ("elapsed_days", (dates[-1] - min(dates)).days),
                         ("action_chars", sum(map(len, options)))):
            buckets[key].append(val)
        pop[row["actor"]].add(row["content_sha"])
        shard_sizes[row["key"]] = len(raw.encode())
    sizes = load(work / split / "index.json")
    sh_bytes = []
    for part in sizes["parts"]:
        sh_bytes.append(sum(shard_sizes[p["key"]] for p in part))
    return dict(split=split, questions=len(rows), actors=len(pop), distinct_histories=sum(map(len, pop.values())),
                mismatches=dict(counts), last_roles=dict(tail), n_options=dict(arities),
                reader_options=dict(trial), reader_count=len(subset), size_by_shard=sh_bytes,
                reader_membership=sha(encode(sorted(subset))),
                data={key: bounds(vals) for key, vals in buckets.items()})


if __name__ == "__main__":
    cli = parser()
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    start = time.perf_counter()
    result = inspect(args.data, args.work, args.split, args.release_holdout)
    save(args.out, result)
    print(result, "elapsed", round(time.perf_counter() - start, 2), "peak", getattr(psutil.Process().memory_info(), "peak_wset", None))
