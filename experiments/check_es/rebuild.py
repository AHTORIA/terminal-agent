"""Reconstruct frozen retrieval orders from local public-projection scores. No inference."""
from __future__ import annotations

from collections import Counter, defaultdict
import math
import re

from integrity_es import MEMBERS, RESULTS, ROOT, SHAPE, digest, document, require, r09, sha


def tokens(text):
    for w in re.findall(r"[a-z]+(?:'[a-z]+)?|\d+|[\u3400-\u9fff]+", text.lower()):
        if w.isascii():
            yield w
        else:
            yield from w
            for i in range(1, len(w)):
                yield w[i-1:i+1]


class Lexicon:
    def __init__(self, texts):
        self.rows = [Counter(tokens(x)) for x in texts]
        self.df = Counter(t for row in self.rows for t in row)
        n = len(self.rows)
        average = sum(sum(row.values()) for row in self.rows) / n or 1.
        self.penalty = [1.2 * (.25 + .75*sum(row.values()) / average) for row in self.rows]

    def __call__(self, prompt):
        n = len(self.rows)
        q = list(tokens(prompt))
        weights = {w: math.log1p((n-self.df[w]+.5)/(self.df[w]+.5)) for w in q}
        return [sum(weights[w] * row[w] * 2.2 / (row[w]+p) for w in q if w in row)
                for row, p in zip(self.rows, self.penalty, strict=True)]


def z(x):
    center = math.fsum(x) / len(x)
    scale = math.sqrt(math.fsum((a-center)**2 for a in x) / len(x))
    return [(v-center) / scale if scale > 1e-12 else 0. for v in x]


def weighted(lex, dense):
    return [.4*x + .6*y for x, y in zip(z(lex), z(dense), strict=True)]


def reciprocal(scores):
    base = 61
    value = {}
    for score, count in sorted(Counter(scores).items(), reverse=True):
        value[score] = sum(1./i for i in range(base, base+count)) / count
        base += count
    return [value[s] for s in scores]


def blend(a, b):
    return [x + y for x, y in zip(reciprocal(a), reciprocal(b), strict=True)]


def top5(scores):
    return sorted(range(len(scores)), key=lambda i: (scores[i], i), reverse=True)[:5]


def rebuild(person, dense_scores, raw_top):
    dates = person["dates"]
    days = sorted(set(dates))
    per_day = defaultdict(list)
    for ix, date in enumerate(dates):
        per_day[date].append(ix)
    require(len(dates) == len(person["history"]) and dates == sorted(dates), "Unexpected calendar")
    bm_day = Lexicon(["\n".join(person["history"][i] for i in per_day[d]) for d in days])
    bm_line = Lexicon(person["history"])
    for key, question in person["queries"].items():
        scores = dense_scores[key]
        bge = scores["bge"]
        require(len(bge) == len(dates) and all(math.isfinite(s) for s in bge), "Dense axis")
        lexical = bm_line(question)
        require(scores["bm25"] == lexical and scores["rrf"] == blend(bge, lexical),
                "Different lexical score or tie rule")
        first = {m: top5(scores[m]) for m in ("rrf", "bge", "bm25")}
        require(all(v == raw_top[key][m] for m, v in first.items()), "ESM ranking drift")
        maxima = [max(bge[i] for i in per_day[d]) for d in days]
        day_scores = dict(zip(days, weighted(bm_day(question), maxima), strict=True))
        yield key, dict(first, weighted_turn=top5(weighted(lexical, bge)),
                        hybrid=top5(blend(bge, [day_scores[d] for d in dates])))


def collect(data, panels, split):
    original = document(r09(split, "-predictions"))
    ranked = document(r09(split, "-rank-predictions"))["rows"]
    alternative = document(r09(split, "-hybrid-predictions"))["rows"]
    folder = data / split
    meta = document(folder / "manifest.json")
    parents = original["upstream"][split]
    require(meta["release"] == "692624208acc077b8867698c1d6fcd998dee641a"
            and meta["source_sha256"] == "f30698e87fddaeff51270a666c654da604f487a3456ec60d2b6ae08a6fecd420"
            and meta["adapter_sha256"] == digest(ROOT / "experiments/esmemeval/esm_data.py")
            and parents["public_input"] == meta["queries_sha256"], "Projection provenance")
    require(meta["membership"] == original["membership"] == MEMBERS[split] and meta["split"] == split,
            "Wrong public projection")
    require(tuple(meta[k] for k in ("people", "queries", "sessions", "turns")) == SHAPE[split],
            "Unexpected cohort sizes")
    people = document(folder / "queries.json", meta["queries_sha256"])
    path = data / ("esm-" + split)
    report = document(path / "manifest.json", parents["es_manifest"], raw_bytes=True)
    require(report["export_sha256"] == parents["es_export"], "Different ESM1 score receipts")
    if split == "holdout":
        released = document(RESULTS / "esmemeval/holdout.json")
        require(released["dataset"] == meta and released["plan"] == report, "ESM1 receipt drift")
    require(report["configuration"]["public_sha256"] == meta["queries_sha256"], "Wrong source")
    raw = document(path / "scores.json", report["export_sha256"]["scores.json"])
    top = document(path / "top5.json", report["export_sha256"]["top5.json"])
    track = "r04-esm-" + split
    pair = document(RESULTS / track / "summary.json")
    require(pair["parts"] == parents["r04_parts"], "Different panel history")
    setup = pair["run"]["settings"]
    require(setup["track"] == "esm-" + split and setup["batch"] == 16 and setup["threads"] == 3, "R04 drift")
    upstream = document(panels / track / "scored/predictions.json", pair["pred_sha"], raw_bytes=True)
    predictions = defaultdict(dict)
    blocks = []
    actor_order = []
    metadata = {}
    for group in people:
        keys = sorted(group["queries"])
        block = sha("\n".join(keys).encode())[:16]
        actor_order.append(block)
        blocks.append(keys)
        day_index = sorted(set(group["dates"]))
        lookup = [day_index.index(day) for day in group["dates"]]
        sizes = Counter(lookup)
        char_count = Counter()
        for j, text in enumerate(group["history"]):
            char_count[lookup[j]] += len(text)
        for k, row in rebuild(group, raw, top):
            p = original["rows"][k]
            require(p["person"] == block and k not in metadata, "Query assigned twice or wrong person")
            require(row == alternative[k] and row["hybrid"] == ranked[k]["turns"]["full_hybrid40"],
                    "Independent no-CE reconstruction differs")
            require(all(row[m] == p["ranks"][m] for m in ("bge", "bm25", "rrf"))
                    and row["rrf"] == upstream["rrf"][k]
                    and p["ranks"]["ce"] == upstream["expanded"][k]
                    and p["ranks"]["ce+bge"] == ranked[k]["turns"]["ce_base"], "ESM1/R04/R09 drift")
            # Persist no text. Retain only a few in-memory, ephemeral style features.
            text = group["queries"][k]
            words = re.findall(r"\w+(?:['’]\w+)?", text.casefold())
            normalized = sha(" ".join(text.casefold().split()).encode())
            metadata[k] = (lookup, sizes, char_count, words, normalized)
            main = {**p["ranks"], **ranked[k]["turns"], **row,
                    **{"pair_" + name: orders[k] for name, orders in upstream.items()}}
            for name, selected in main.items():
                require(len(selected) == len(set(selected)) == 5
                        and all(type(i) is int and 0 <= i < len(lookup) for i in selected), "Bad five-slot order")
                predictions[name][k] = selected
    keys = set(metadata)
    require(keys == raw.keys() == original["rows"].keys() == alternative.keys() == ranked.keys() == top.keys()
            and all(orders.keys() == keys for orders in upstream.values()), "Incomplete predictions")
    require(len(actor_order) == len(set(actor_order)) == SHAPE[split][0], "Duplicate person")
    labels = document(folder / "annotations.json", meta["annotations_sha256"])
    require(keys == labels.keys() and len(keys) == SHAPE[split][1], "Label alignment")
    require(len({x["actor"] for x in labels.values()}) == len(blocks) and
            all(len({labels[k]["actor"] for k in b}) == 1 for b in blocks), "Person mixing")
    for k, row in labels.items():
        require(len(set(row["indices"])) == len(row["indices"])
                and all(0 <= i < len(metadata[k][0]) for i in row["indices"])
                and len(row["indices"]) + sum(row["invalid"].values()) == row["unique_count"] <= row["raw_count"],
                "Invalid annotation")
    return labels, predictions, original, blocks, metadata, pair
