"""R09 prediction writer. Offline only, no held-out annotations and no text on disk."""
from __future__ import annotations

import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
             "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import psutil
import scipy
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path[:0] = [str(EXP), str(EXP / "esmemeval")]
from encoders import BGE_EN, MINI, Encoder
from esm_data import SPLITS, gate, read_cache, require, sha, write_once
from local_support import History, order
from person_folds import combine, outer

PROTOCOL = "3118db7f6bd664913e10c536a0b7ad60022778d55dd81835a629c860658724fd"


def fingerprints():
    names = ["PROTOCOL.md", "person_folds.py", "predict.py", "local_support.py"]
    sources = {n: sha((HERE / n).read_text(encoding="utf8")) for n in names}
    require(sources["PROTOCOL.md"] == PROTOCOL, "Frozen protocol changed")
    return sources


def load(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def load_scores(data, split, plan, r04):
    original = data / split / "manifest.json"
    source = load(original)
    config = load(plan / "manifest.json")
    cfg = config["configuration"]
    require(cfg["public_sha256"] == source["queries_sha256"] and cfg["split"] == split
            and cfg["membership"] == SPLITS[split] and cfg["cutoff"] == 5 and cfg["encoder"] == BGE_EN,
            "Different ESM1 plan")
    arrays = {}
    for name in ("scores.json", "top5.json"):
        buf = (plan / name).read_bytes()
        require(sha(buf) == config["export_sha256"][name], "ESM1 scores changed")
        arrays[name] = json.loads(buf)
    done = load(r04 / "complete.json")
    settings = done["settings"]
    require(settings == load(r04 / "config.json") and settings["name"] == MINI
            and settings["track"] == "esm-" + split
            and settings["rankings"] == [config["export_sha256"]["scores.json"]]
            and settings["implementation"]["manifest.json"] == sha(original.read_bytes()),
            "R04 has different inputs")
    ce_panels, hashes, total = {}, {}, Counter()
    for f in sorted(r04.glob("part-*.json")):
        part = load(f)
        require(f.name == f"part-{len(ce_panels):05d}.json" and len(part["panels"]) == part["meta"]["queries"]
                and not set(part["panels"]).intersection(ce_panels), "Invalid R04 sequence")
        for key, block in part["panels"].items():
            logits, unary = block["logits"], block["unary"]
            require(len(logits) == block["n"] == 1 + len(unary) + len(block["edges"]) + 3 * len(block["swaps"])
                    and all(math.isfinite(x) for x in logits) and len(unary) == len(set(unary)),
                    "Malformed R04 panel")
            ce = dict(zip(unary, logits[1:1 + len(unary)], strict=True))
            ce_panels[key] = (block["top"], ce, logits[0])
        total.update(part["meta"])
        hashes[f.name] = sha(f.read_bytes())
    require(total == done["meta"] and total["queries"] == len(ce_panels)
            and arrays["scores.json"].keys() == arrays["top5.json"].keys() == ce_panels.keys(),
            "Mismatched question IDs or totals")
    provenance = dict(es_manifest=sha((plan / "manifest.json").read_bytes()),
                      r04_complete=sha((r04 / "complete.json").read_bytes()), r04_parts=hashes,
                      es_export=config["export_sha256"], public_input=cfg["public_sha256"],
                      upstream_r04=dict(total), upstream_esm=config["totals"])
    return arrays["scores.json"], arrays["top5.json"], ce_panels, provenance


def prepare(data, split, unlock, plan, r04, encoder):
    gate(split, unlock)
    start = perf_counter()
    before, n = encoder.truncated, encoder.calls
    groups = read_cache(data, split, "queries", unlock=unlock)
    scores, esm_top, panels, provenance = load_scores(data, split, plan, r04)
    features, frequent, drift, count = {}, {}, [], 0
    for group in groups:
        dates, texts = group["dates"], group["history"]
        who = sha("\n".join(sorted(group["queries"])))[:16]
        require(who not in features and len(dates) == len(texts), "Duplicate group")
        vectors = encoder.encode(texts, batch=1)
        h = History(texts, dates, vectors)
        count += len(texts)
        frequent[who] = h.frequent
        rows = {}
        for key, question in group["queries"].items():
            top, ce, blank = panels[key]
            require(top == order(dict(enumerate(scores[key]["rrf"])), k=20), "Mismatched shortlist")
            expanded = set(top)
            for i in top:
                expanded.update(j for j in (i - 1, i + 1)
                                if 0 <= j < len(texts) and dates[i] == dates[j])
            require(set(ce) == expanded, "Incorrect expanded pool")
            q = encoder.encode([question], query=True, batch=1)[0]
            features_one, error = h.features(question, q, scores[key], ce, blank)
            drift.append(error)
            require(all(features_one.ranking[m] == esm_top[key][m] for m in ("rrf", "bge", "bm25")),
                    "Changed ESM1 ranking")
            rows[key] = features_one
        features[who] = rows
    require(combine(features.values()).keys() == scores.keys() and len(groups) == (6 if split == "dev" else 12),
            "Coverage mismatch")
    msg = dict(persons=len(features), queries=len(scores), turns=count, calls=encoder.calls - n,
               clipped=encoder.truncated - before, largest_score_drift=max(drift))
    provenance.update(msg)
    print(split, msg, "feature seconds", round(perf_counter() - start, 3), flush=True)
    return features, frequent, provenance


def train_bits(data, allowed):
    # Development-only access. Send no annotation apart from binary answerability to the fit code.
    labels = read_cache(data, "dev", "annotations")
    require(set(allowed) <= labels.keys(), "Unknown training data")
    return {key: int(labels[key]["kind"] != "abstention") for key in allowed}


def predict(args):
    gate(args.split, args.release_holdout)
    versions = fingerprints()
    blind = args.split == "holdout"
    require(blind == bool(args.release_holdout), "Use release only for held-out inference")
    if blind:
        require(args.test_plan and args.test_r04 and args.development, "Need dev freeze and test caches")
        dev = load(args.development)
        require(dev["split"] == "dev" and dev["versions"] == versions, "Different development freeze")
    else:
        require(not any((args.test_plan, args.test_r04, args.development)), "Unexpected test inputs")
    encoder = Encoder(args.encoders, BGE_EN, threads=1, max_tokens=512)
    train, freq, upstream = prepare(args.data, "dev", False, args.plan, args.r04, encoder)
    sources = {"dev": upstream}
    if blind:
        require(dev["upstream"]["dev"] == upstream, "Changed training caches")
        test, freq, sources["holdout"] = prepare(args.data, "holdout", True, args.test_plan,
                                               args.test_r04, encoder)
        folds = [(train, test)]
    else:
        folds = [({j: rows for j, rows in train.items() if j != held}, {held: part})
                 for held, part in train.items()]
    del encoder
    levels, groups, rows = {}, {}, {}
    for j, (fit_groups, test_groups) in enumerate(folds):
        allowed = combine(fit_groups.values())
        thresholds, decisions = outer(fit_groups, train_bits(args.data, allowed), test_groups)
        fold_id = str(j)
        levels[fold_id] = dict(train_persons=len(fit_groups), train_n=len(allowed),
                               test_persons=len(test_groups), thresholds=thresholds)
        for group, part in test_groups.items():
            groups[group] = dict(fold=fold_id, frequent=freq[group])
            for key, record in part.items():
                require(key not in rows, "Duplicate prediction")
                rows[key] = dict(person=group, ranks=record.ranking, scores=decisions[key])
        print("completed fold", j + 1, "of", len(folds), flush=True)
    return dict(split=args.split, versions=versions, membership=SPLITS[args.split], upstream=sources,
                env=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                         threads=1), folds=levels, groups=groups, rows=rows,
                frozen_dev=sha(args.development.read_bytes()) if blind else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "plan", "r04", "encoders", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("test-plan", "test-r04", "development"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--split", choices=("dev", "holdout"), default="dev")
    parser.add_argument("--release-holdout", action="store_true")
    args = parser.parse_args()
    start = perf_counter()
    with threadpool_limits(limits=1):
        result = predict(args)
    digest = write_once(args.out, result)
    info = psutil.Process().memory_info()
    print("predictions", len(result["rows"]), "sha256", digest)
    print("elapsed seconds", round(perf_counter() - start, 3), "peak working set on Windows",
          getattr(info, "peak_wset", None), "bytes")


if __name__ == "__main__":
    main()
