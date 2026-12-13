"""R14_LOG development only. No network access, LLMs or non-development selector."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "procedure_replay")]
import interface as obs
import mempabench as mp
from logging_control import policy

ACTOR = "user_a"
ARCHIVE = "46267ef083392f5e0256efd80cd91a07af8a50e357ad51388ddf1041e6fbccc8"
CACHE = ROOT.parents[1] / "work/phase2/proc-public"
ARMS = policy.ARMS
VARIANTS = ("observed", "erase_reactions", "actions_only", "reverse_time", "rotate", "reverse_menu")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def stamp(obj):
    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(raw.encode("utf-8")).hexdigest()


def sources():
    files = [HERE / "PLAN.md", Path(__file__), Path(policy.__file__), Path(mp.__file__),
             Path(obs.__file__), HERE.parent / "procedure_public/baselines.py"]
    return {path.relative_to(ROOT).as_posix(): sha256(path.read_text("utf-8").encode()).hexdigest()
            for path in files}


def permutations(counts):
    """Count distinct orderings by the number of adjacent equal symbols."""
    @lru_cache(maxsize=None)
    def count(rest, prev):
        if not any(rest):
            return Counter({0: 1})
        result = Counter()
        for k, n in enumerate(rest):
            if n > 0:
                tail = rest[:k] + (n-1,) + rest[k+1:]
                for score, ways in count(tail, k).items():
                    result[score + int(prev == k)] += ways
        return result
    return count(tuple(counts), None)


def inertia(groups):
    total = Counter({0: 1})
    observed = transitions = constant = 0
    expected = 0.
    for values in groups.values():
        n = len(values)
        counts = tuple(Counter(values).values())
        constant += int(len(counts) == 1)
        transitions += n - 1
        observed += sum(a == b for a, b in zip(values, values[1:]))
        expected += sum(c * (c - 1) for c in counts) / n
        pmf = permutations(counts)
        require(sum(pmf.values()) == math.factorial(n) // math.prod(math.factorial(c) for c in counts),
                "Distinct order count mismatch")
        joint = Counter()
        for a, av in total.items():
            for b, bv in pmf.items():
                joint[a+b] += av * bv
        total = joint
    ways = sum(total.values())
    require(math.isclose(sum(score * n for score, n in total.items()) / ways, expected),
            "Conditional mean mismatch")
    upper = sum(n for score, n in total.items() if score >= observed)
    return dict(attributes=len(groups), constant_attributes=constant, transitions=transitions,
                repeats=observed, expected=expected, p_upper=upper / ways,
                upper_numerator=str(upper), distinct_orderings=str(ways))


def redact(view, all_text=False):
    rows = []
    first_seen = False
    for row in view.messages:
        marks = policy.ACTION.findall(row["content"]) if row["role"] == "assistant" else ()
        if marks:
            first_seen = True
            rows.append(dict(role="assistant", content="\n".join(f"[action: {k}={v}]" for k, v in marks)))
        elif not first_seen and not all_text:
            rows.append(row)
    result = mp.Session(tuple(rows))
    require(obs.actions(result) == obs.actions(view), "Redaction changed actions")
    return result


def rotate(views):
    """Shift the setting of each attribute by one within the supplied prefix."""
    queues = defaultdict(list)
    for v in views:
        for k, value in obs.actions(v):
            queues[k].append(value)
    positions = Counter()

    def shift(match):
        k = match[1]
        value = queues[k][positions[k] - 1]
        positions[k] += 1
        return f"[action: {k}={value}]"

    result = tuple(mp.Session(tuple(dict(role=m["role"], content=policy.ACTION.sub(shift, m["content"]))
                                    if m["role"] == "assistant" else m for m in v.messages))
                   for v in views)
    require(Counter(p for v in result for p in obs.actions(v)) == Counter(p for v in views for p in obs.actions(v)),
            "Changed action counts")
    return result


def interventions(q, prefix):
    yield "observed", q, prefix
    yield "erase_reactions", q, tuple(redact(s) for s in prefix)
    yield "actions_only", replace(q, opening=""), tuple(redact(s, all_text=True) for s in prefix)
    yield "reverse_time", q, prefix[::-1]
    yield "rotate", q, rotate(prefix)
    yield "reverse_menu", replace(q, options=q.options[::-1]), prefix


def predict(views, probes):
    predictions = {variant: {key: [] for key in ARMS} for variant in VARIANTS}
    guide_lengths = defaultdict(list)
    exposure = []
    for q in probes:
        prefix = views[:q.cutoff]
        exposure.append(len(policy.history(q, prefix)))
        guides = {}
        for variant, request, history in interventions(q, prefix):
            for key in ARMS:
                value = policy.decide(key, request, history)
                require(value in request.options, "Out-of-menu prediction")
                predictions[variant][key].append(value)
                text = policy.guide(key, request, history)
                table = {("any", request.attribute): value} if exposure[-1] else {}
                require(text == obs.guide(table) and obs.accepted(text), "Unrecognized guide")
                if variant == "observed":
                    guide_lengths[key].append(len(text))
                    guides[key] = text
                if variant in ("erase_reactions", "reverse_menu"):
                    require(text == guides[key], "Guide changed under a forbidden feature")
    for variant in ("erase_reactions", "reverse_menu"):
        require(predictions[variant] == predictions["observed"], "Forbidden feature changes predictions")
    for key in ("log_last", "log_majority", "log_ctw"):
        require(predictions["actions_only"][key] == predictions["observed"][key], "Action-only method used text")
    require(predictions["actions_only"]["log_bm25"] == predictions["observed"]["log_last"],
            "No-overlap fallback differs from last action")
    metadata = {"guide_chars": {k: [min(v), max(v)] for k, v in guide_lengths.items()},
                "past_actions_histogram": {str(k): v for k, v in sorted(Counter(exposure).items())},
                "forecast_digest": stamp(predictions)}
    return predictions, metadata


def next_action(views):
    """Logged behavior before this event. This is not a preference label."""
    summaries = {key: {group: [0, 0] for group in ("all", "cold", "warm", "repeat", "switch")} for key in ARMS}
    sequences = defaultdict(list)
    for t, current in enumerate(views):
        opening, actions = policy.before_actions(current)
        require(actions == obs.actions(current), "Marker projection changed")
        require(len(dict(actions)) == len(actions), "Ambiguous repeated attribute in session")
        prior = views[:t]
        for attribute, target in actions:
            q = mp.Probe(t, "environment_event" if opening.startswith("[environment event]") else "dialogue",
                         attribute, mp.SETTINGS[attribute], opening)
            rows = sequences[attribute]
            groups = ("all", "warm", "repeat" if target == rows[-1] else "switch") if rows else ("all", "cold")
            votes = {k: policy.decide(k, q, prior) for k in ARMS}
            for k, pred in votes.items():
                for bucket in groups:
                    sums = summaries[k][bucket]
                    sums[0] += int(pred == target)
                    sums[1] += 1
            rows.append(target)
    return dict(logged_actions=sum(map(len, sequences.values())), hit_total=summaries,
                conditional_repeats=inertia(sequences))


def score_fixed(root, predictions):
    """Only called after every baseline, intervention and intersection has been fixed."""
    main = predictions["observed"]
    lasts = main["log_last"]
    shared = {key: tuple(a if a == b else None for a, b in zip(seq, lasts, strict=True))
              for key, seq in main.items()}
    before = stamp(predictions)

    @lru_cache(maxsize=None)
    def scored(seq):
        return mp.score(root, seq, actor=ACTOR)

    reference = {}
    ablations = {}
    for variant in VARIANTS:
        ablations[variant] = {}
        for key in ARMS:
            seq = tuple(predictions[variant][key])
            result = scored(seq)
            require(result["invalid"] == 0, "Invalid prediction")
            if variant == "observed":
                reference[key] = result
            else:
                changes = [a != b for a, b in zip(seq, main[key], strict=True)]
                ablations[variant][key] = {"changed": sum(changes), "final_changed": sum(changes[len(mp.PRE):]),
                                          "counts": result["counts"]}
    n = len(mp.FINAL)
    intersection = {}
    for key, seq in shared.items():
        both = scored(seq)["counts"]["psa"][0]
        left = reference[key]["counts"]["psa"][0] - both
        right = reference["log_last"]["counts"]["psa"][0] - both
        intersection[key] = dict(both=both, only_method=left, only_last=right, neither=n - both - left - right,
                                 different=sum(x is None for x in seq[len(mp.PRE):]))
    require(before == stamp(predictions), "Scorer mutated frozen outputs")
    return {"preference": reference, "interventions": ablations, "final_against_last": intersection}


def evaluate(root=CACHE):
    require(mp.HASHES[ACTOR] == ARCHIVE, "Unexpected archive version")
    require((root / "user_a.tar.gz").resolve() == root.resolve() / "user_a.tar.gz", "Unexpected archive alias")
    sessions, probes = mp.load(root, actor=ACTOR)
    views = tuple(obs.compact(s) for s in sessions)
    require(len(probes) == 33 and len(views) == 99, "Unrecognized public structure")
    snapshot = stamp([s.messages for s in views])
    fixed, metadata = predict(views, probes)
    action = next_action(views)
    require(stamp([s.messages for s in views]) == snapshot, "Projection mutated")
    forecast = stamp(fixed)
    require(forecast == metadata["forecast_digest"], "Predictions changed")
    print("all forecasts fixed before scoring", forecast, flush=True)
    scores = score_fixed(root, fixed)
    return {"scope": "user_a", "archive_sha256": ARCHIVE, "code_sha256": sources(),
            "compact_digest": snapshot, "probes": len(probes), "sessions": len(views),
            "marked_sessions": sum(bool(obs.actions(v)) for v in views), "action_prediction": action,
            "no_reader_or_model": True, **metadata, **scores}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=CACHE, help="Cache that contains only the designated development file")
    cli.add_argument("--write-dev", action="store_true", help="Create the initial aggregate once")
    args = cli.parse_args()
    start, cpu = time.perf_counter(), time.process_time()
    results = evaluate(args.root)
    target = HERE / "dev.json"
    raw = (json.dumps(results, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    if args.write_dev:
        with target.open("xb") as stream:
            stream.write(raw)
    else:
        require(json.loads(target.read_text("utf-8")) == results, "Aggregate or source changed")
    print("aggregate", sha256(raw).hexdigest())
    print("inertia", json.dumps(results["action_prediction"]["conditional_repeats"]))
    for key in ARMS:
        s = results["preference"][key]["counts"]
        print(key, s, "warm", results["action_prediction"]["hit_total"][key]["warm"])
    print("elapsed_seconds", round(time.perf_counter() - start, 3), "cpu_seconds", round(time.process_time()-cpu, 3))


if __name__ == "__main__":
    main()
