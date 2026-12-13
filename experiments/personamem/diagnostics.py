"""Non-generative PersonaMem choice controls and dataset diagnostics."""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
from datetime import datetime, timezone
import os
from pathlib import Path
import sys
import time

for v in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "2"

from pm_data import FINGERPRINTS, REVISION, clip, fingerprint, load, read_plan, require, write_new
from score import score
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from encoders import BGE_EN, Encoder
from ranking import bm25, terms

READERS = ("recent", "bm25", "bge", "rrf")


def options(item):
    choices = ast.literal_eval(item.choices)
    require(len(choices) == 4 and [c[:3] for c in choices] == ["(a)", "(b)", "(c)", "(d)"],
            "Unexpected choice format")
    return [text[3:].strip() for text in choices]


def best(weights):
    return "abcd"[max(range(4), key=lambda i: weights[i])]


def lexical(query, choices, exclusive=False):
    if exclusive:
        token_lists = [terms(t) for t in choices]
        common = set.intersection(*map(set, token_lists))
        choices = [" ".join(t for t in tokens if t not in common) for tokens in token_lists]
        query = " ".join(t for t in terms(query) if t not in common)
    return best(bm25(query, choices))


def diagnostics(items, histories, labels, plan):
    dups = ambiguous = plen = 0
    reused = Counter()
    grouped = defaultdict(list)
    repeated = Counter()
    for key, item in items.items():
        alternatives = options(item)
        dups += len(set(alternatives)) != 4
        ambiguous += alternatives.count(alternatives["abcd".index(labels[key].gold)]) > 1
        history = histories[item.thread]
        plen += item.stop < len(history)
        signature = fingerprint([history[:item.stop], item.question, item.choices])
        grouped[signature].append(labels[key].gold)
        repeated[fingerprint([item.question, item.choices])] += 1
        for method in READERS:
            chosen = [clip(history[i]["content"]) for i in plan["selected"][key][method]]
            reused[method] += len(set(chosen)) < len(chosen)
    return {
        "n": len(labels), "contexts": len(histories), "actors": len({l.persona for l in labels.values()}),
        "distinct_question_strings": len({i.question for i in items.values()}),
        "choices_gold": dict(sorted(Counter(v.gold for v in labels.values()).items())),
        "repeated_choice_in_item_count": dups, "multiple_identical_gold_texts": ambiguous,
        "items_excluding_a_future_suffix": plen,
        "same_current_question_and_options_extra_rows": sum(v - 1 for v in repeated.values()),
        "same_prefix_and_current_question_and_options_extra_rows": sum(len(v) - 1 for v in grouped.values()),
        "identical_input_groups_with_conflicting_letter": sum(len(set(v)) > 1 for v in grouped.values()),
        "questions_with_duplicate_clipped_text_by_retriever": dict(sorted(reused.items())),
    }


def infer(items, histories, plans, enc):
    """Inputs do not carry gold options, categories, persona IDs or phase labels."""
    vectors = {}
    predictions = {}

    def vector(t, is_query=False):
        signature = (t, is_query)
        if signature not in vectors:
            vectors[signature] = enc.encode([t], query=is_query, batch=1)[0]
        return vectors[signature]

    for i, (key, item) in enumerate(items.items(), 1):
        choices = options(item)
        answers = [vector(t) for t in choices]
        row = {
            "position_a": "a", "longest": best(list(map(len, choices))),
            "question_words": lexical(item.question, choices),
            "question_vector": best([float(vector(item.question, True) @ a) for a in answers]),
        }
        for method in READERS:
            ids = plans["selected"][key][method]
            context = [clip(histories[item.thread][j]["content"]) for j in ids]
            query = " ".join(context)
            row[method + "_words"] = lexical(query, choices)
            row[method + "_distinctive"] = lexical(query, choices, exclusive=True)
            row[method + "_vector"] = best([sum(float(vector(c) @ a) for c in context) / len(context)
                                           for a in answers])
        predictions[key] = row
        if i % 100 == 0:
            print(i, "items evaluated", flush=True)
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--plans", type=Path, required=True)
    parser.add_argument("--encoders", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    require(not args.out.exists(), "New output path required")
    start = time.perf_counter()
    stamp = datetime.now(timezone.utc).isoformat()
    items, histories, labels = load(args.data)
    require(not labels, "Unexpected labels")
    plan = read_plan(args.plans, items, histories)
    encoder = Encoder(args.encoders, BGE_EN, threads=2)
    predictions = infer(items, histories, plan, encoder)
    methods = list(next(iter(predictions.values())))
    _, _, labels = load(args.data, with_labels=True)
    comparisons = [
        ("bge_vector", "bm25_vector"), ("bge_words", "bm25_words"),
        ("bge_vector", "question_vector"), ("bge_words", "question_words"),
        ("bge_vector", "recent_vector"), ("bge_distinctive", "bge_words"),
        ("rrf_vector", "bge_vector"), ("rrf_words", "bge_words"),
        ("bge_vector", "longest"), ("bge_words", "longest"),
    ]
    result = score(sorted(items), labels, predictions, methods, comparisons)
    result.update({
        "dataset":"PersonaMem-v1 32k", "revision": REVISION, "sha256": FINGERPRINTS,
        "encoder": BGE_EN, "threads": 2, "forward_batch": 1,
        "onnx_calls": encoder.calls, "truncation_count": encoder.truncated,
        "local_generative_calls": 0, "started_utc": stamp, "plan_sha256": plan["selection_sha256"],
        "diagnostics": diagnostics(items, histories, labels, plan), "methods": methods,
        "prediction_format": "One character per method, in methods order; anonymized question keys.",
        "predictions": {key: "".join(predictions[key][m] for m in methods) for key in sorted(items)},
    })
    result["wall_seconds"] = round(time.perf_counter() - start, 3)
    write_new(args.out, result)
    print(result["diagnostics"])
    for method in methods:
        print(method, result["condition_scores"][method]["correct"])


if __name__ == "__main__":
    main()
