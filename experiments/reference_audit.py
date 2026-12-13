"""Differential test against audited, pinned functions in the official evaluation clients.

Only includes the listed CPU metric, indexing and BM25 definitions after verifying upstream
Git blob digests. No global client initialization, model import, tokens, requests or raw
benchmark text in output. Get the files explicitly with --fetch on the first run.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import contextlib
import hashlib
import io
import json
from pathlib import Path
import string
import urllib.request

import ijson
from nltk.stem import PorterStemmer
import numpy as np
from rank_bm25 import BM25Okapi
import regex

from public_data import locomo, lme_item
from protocol_metrics import evaluate, locomo_metric
from fetch_public import verify

LME = "xiaowu0162/LongMemEval/9e0b455f4ef0e2ab8f2e582289761153549043fc/src/retrieval/"
LOCO = "snap-research/locomo/3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376/task_eval/"
PINS = {
    "run_retrieval.py": (LME, "48e615df943a329801c3703edf4f83dc0a18fe17",
                         {"process_item_flat_index", "run_flat_retrieval"}),
    "eval_utils.py": (LME, "9c43a835e7c41aff0eb3272c448f5cbe76bbbd45", {"dcg", "ndcg", "evaluate_retrieval"}),
    "evaluation.py": (LOCO, "8f597dd687e66832da1f6f04a169e05622049576",
                      {"normalize_answer", "f1_score", "f1", "eval_question_answering"}),
}


class NumpyCompat:
    """NumPy 2 removed asfarray. Upstream uses it on binary relevance indicators."""
    @staticmethod
    def asfarray(values):
        return np.asarray(values, dtype=float)

    def __getattr__(self, attr):
        return getattr(np, attr)


def official(directory, fetch=False):
    directory.mkdir(parents=True, exist_ok=True)
    env = dict(np=NumpyCompat(), ps=PorterStemmer(), regex=regex, string=string, Counter=Counter, BM25Okapi=BM25Okapi)
    for filename, (prefix, digest, names) in PINS.items():
        path = directory / filename
        if not path.is_file() and fetch:
            with urllib.request.urlopen(f"https://raw.githubusercontent.com/{prefix}{filename}", timeout=45) as response:
                raw = response.read(100_000)
        else:
            raw = path.read_bytes()
        if hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() != digest:
            raise ValueError("Official code drift")
        if not path.exists():
            path.write_bytes(raw)
        nodes = []
        for fn in ast.walk(ast.parse(raw)):
            if not isinstance(fn, ast.FunctionDef) or fn.name not in names:
                continue
            if fn.name == "run_flat_retrieval":
                # Include only the BM25 branch, not dense retrieval backends.
                if not isinstance(fn.body[0], ast.If) or "flat-bm25" not in ast.unparse(fn.body[0].test):
                    raise ValueError("Unexpected branch")
                fn.body = fn.body[0].body
            nodes.append(fn)
        if set(n.name for n in nodes) != names:
            raise ValueError("Missing pinned functions")
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), env)
    return env


def lme(directory, runs, namespace, track):
    filename = directory / "longmemeval_s_cleaned.json"
    verify(filename, "short")
    suffix = {"session": "lmes", "turn": "lmet"}[track]
    retained = 0
    values = []
    with filename.open("rb") as f:
        for i, item in enumerate(ijson.items(f, "item")):
            docs, labels = [], []
            for turns, sid, dt in zip(item["haystack_sessions"], item["haystack_session_ids"],
                                      item["haystack_dates"], strict=True):
                texts, ids, _ = namespace["process_item_flat_index"](turns, track, sid, dt)
                docs.extend(texts)
                labels.extend(ids)
            expected = namespace["run_flat_retrieval"](None, item["question"], "flat-bm25", docs).tolist()
            truth = set(i for i in labels if "answer" in i)
            history, _, targets = lme_item(item, track)
            target = targets[0]
            path = runs / f"r03-sparse-{suffix}" / f"group-{i:04d}.json"
            (actual,) = json.loads(path.read_text())["rankings"]["okapi"]
            if list(history.texts) != docs or list(target.identifiers) != labels or actual != expected[:50]:
                raise ValueError(f"Different candidate text, identity or ranking at {i}")
            scores = evaluate(target, actual, locomo=False, ks=(1, 5, 10, 50))
            include = ("_abs" not in item["question_id"] and
                       any(t.get("has_answer") for s in item["haystack_sessions"] for t in s if t["role"] == "user"))
            if scores["included"] != include:
                raise ValueError("Mask mismatch")
            if not include:
                continue
            retained += 1
            for k in (1, 5, 10, 50):
                ref = namespace["evaluate_retrieval"](expected, truth, labels, k)
                np.testing.assert_allclose([scores[f"{field}{k}"] for field in ("any", "all", "ndcg")],
                                           ref, atol=1e-12, rtol=0)
                if k == 5:
                    values.append(ref[1])
    return {"total": i + 1, "official_scope": retained, "exact_top50_matches": i + 1,
            "metric_matches": 12 * retained, "reference_all5": float(np.mean(values))}


def loco(directory, runs, namespace):
    total, nonempty, pairs = 0, 0, 0
    for i, (_, _, labels) in enumerate(locomo(directory / "locomo10.json")):
        path = runs / "r03-sparse-locomo" / f"group-{i:04d}.json"
        orders = json.loads(path.read_text())["rankings"]["lex"]
        probes, own, scores = [], [], []
        for label, ranking in zip(labels, orders, strict=True):
            context = [label.identifiers[j] for j in ranking[:5]]
            target = label.lure if label.kind == "5" else label.response
            for pred in ("", "not mentioned", "7 February, a red carton", target, target[:10]):
                probes.append(dict(answer=target, category=int(label.kind), evidence=list(label.evidence),
                                   prediction=pred, prediction_context=context))
                own.append(locomo_metric(pred, target, label.kind))
                metric = evaluate(label, ranking, locomo=True)
                scores.append(metric.get("recall5", 1))
            total += 1
            nonempty += int(bool(label.evidence))
        with contextlib.redirect_stdout(io.StringIO()):
            e, _, r = namespace["eval_question_answering"](probes)
        np.testing.assert_allclose(own, e, atol=1e-12, rtol=0)
        np.testing.assert_allclose(scores, r, atol=1e-12, rtol=0)
        pairs += len(e)
    return dict(questions=total, with_evidence=nonempty, f1_check_pairs=pairs, recall_check_pairs=pairs,
                purpose="Synthetic scorer test cases only. No model QA scores.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "runs", "official", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--fetch", action="store_true")
    args = p.parse_args()
    upstream = official(args.official, args.fetch)
    result = {"locomo": loco(args.data, args.runs, upstream)}
    print(result, flush=True)
    for track in ("session", "turn"):
        result[track] = lme(args.data, args.runs, upstream, track)
        print(result[track], flush=True)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
