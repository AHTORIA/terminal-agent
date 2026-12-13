"""Report R09R question recall and actor-paired differences on frozen rankings."""
from __future__ import annotations

import argparse
from collections import defaultdict
import importlib.util
from pathlib import Path
from statistics import mean

from predict import gate, load, np, read_cache, require, sha, threadpool_limits, write_once
from esm_score import NEG, evaluate
from rerank import HERE, group, versions

spec = importlib.util.spec_from_file_location("r09_scoring", HERE / "score.py")
primary = importlib.util.module_from_spec(spec)
spec.loader.exec_module(primary)


def score(data, path, split, unlock):
    gate(split, unlock)
    obj = load(path)
    require(obj["versions"] == versions() and obj["split"] == split, "Invalid rankings")
    groups = read_cache(data, split, "queries", unlock=unlock)
    lengths, positions, blocks = {}, {}, {}
    by_method, by_day = defaultdict(dict), defaultdict(dict)
    for item in groups:
        idx, dates, _ = group(item["history"], item["dates"])
        keys = sorted(item["queries"])
        tag = sha("\n".join(keys))[:16]
        blocks[tag] = keys
        for key in keys:
            positions[key] = idx
            lengths[key] = len(idx)
            for method, ordered in obj["rows"][key]["turns"].items():
                require(len(ordered) == 5, "Incorrect budget")
                by_method[method][key] = ordered
            for method, ordered in obj["rows"][key]["days"].items():
                require(len(set(ordered)) == len(ordered) == min(5, len(dates)) and
                        all(type(i) is int and 0 <= i < len(dates) for i in ordered), "Invalid day")
                by_day[method][key] = ordered
    require(lengths.keys() == obj["rows"].keys()
            and all(p.keys() == lengths.keys() for p in list(by_day.values()) + list(by_method.values())),
            "Incomplete prediction")
    labels = read_cache(data, split, "annotations", unlock=unlock)
    require(lengths.keys() == labels.keys(), "Wrong annotations")
    results, actors = {}, {}
    for name, pred in by_method.items():
        main = evaluate(labels, pred, lengths)
        results[name] = dict(all_positive=main["all_positive"], visible=main["fully_visible_positive"],
                             types={k: q["recall_at_5"] for k, q in main["per_kind"].items()})
        actors[name] = primary.by_actor(labels, pred, blocks)
    days = {key: {int(positions[key][i]) for i in v["indices"]} for key, v in labels.items()
            if v["kind"] != NEG and v["indices"]}
    day_result = {}
    for name, rank in by_day.items():
        day_result[name] = {
            "n": len(days), "hit1": sum(rank[k][0] in refs for k, refs in days.items()),
            "hit5": sum(bool(set(rank[k]) & refs) for k, refs in days.items()),
            "recall5": round(mean(len(set(rank[k]) & refs) / len(refs) for k, refs in days.items()), 8)}
    n = len(blocks)
    draws = np.random.default_rng(1729).integers(n, size=(10_000, n))
    deltas = {}
    for tag in ("ce", "full"):
        key = tag + "_I"
        for rival in results:
            if rival == key or not rival.startswith(tag + "_"):
                continue
            changes = primary.contrast(actors[key], actors[rival], draws)
            deltas[key + "_minus_" + rival] = {k: changes[k] for k in ("recall_at_5", "fully_visible_recall")}
    base = deltas["ce_I_minus_ce_base"]
    passes = (base["recall_at_5"]["difference"] >= .02 and base["recall_at_5"]["ci95"][0] > 0
              and base["fully_visible_recall"]["difference"] >= -.01
              and all(deltas["ce_I_minus_ce_" + k]["recall_at_5"]["difference"] > 0
                      for k in ("mean", "peak", "hybrid40", "hybrid50", "shift")))
    return dict(versions=obj["versions"], split=split, parent=sha(path.read_bytes()),
                score_source_lf=sha(Path(__file__).read_text(encoding="utf8")),
                contrast_source_lf=sha((HERE / "score.py").read_text(encoding="utf8")),
                esm_source_lf=sha((HERE.parent / "esmemeval/esm_score.py").read_text(encoding="utf8")),
                n=len(labels), people=list(blocks), seed=1729, draws=10_000, passes=passes,
                day_identification=day_result, rankings=results, contrasts=deltas)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "predictions", "out"):
        cli.add_argument("--" + arg, type=Path, required=True)
    cli.add_argument("--split", choices=("dev", "holdout"), default="dev")
    cli.add_argument("--release-holdout", action="store_true")
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        out = score(args.data, args.predictions, args.split, args.release_holdout)
    print(write_once(args.out, out), "pass", out["passes"])
    for m, r in sorted(out["rankings"].items()):
        if not m.startswith("only_"):
            print(m, r["all_positive"]["recall_at_5"], r["visible"]["recall_at_5"],
                  r["all_positive"]["any_hit"]["count"], r["all_positive"]["all_hit"]["count"])
    print(out["day_identification"])
