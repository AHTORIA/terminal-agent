"""R09Q question-only perturbations. No other prompts or histories are inputs."""
from __future__ import annotations

import argparse
from pathlib import Path
import re
from time import perf_counter

from predict import (BGE_EN, Encoder, combine, fingerprints, gate, load, np, psutil, read_cache, require,
                     sha, threadpool_limits, train_bits, write_once)
from scipy.special import expit
from local_support import Feature, ngrams
from person_folds import count_kernel, solve

HERE = Path(__file__).resolve().parent
STYLE = "12b6559bcb1a8ac4da3fe62f1d8abe06b94b64b77df6c2beddd03904d6399b51"
NEG = set("no not never neither nor none nobody noone nothing without cannot".split())
DATE = set(("january february march april may june july august september october november december "
            "monday tuesday wednesday thursday friday saturday sunday "
            "today yesterday tomorrow last next ago when before after recently").split())
CUE = set(("ever mention mentions mentioned mentioning say says said saying tell tells told telling "
           "share shares shared sharing recall recalls recalled recalling remember remembers remembered "
           "remembering discuss discusses discussed discussing talk talks talked talking reveal reveals "
           "revealed revealing conversation conversations history record records recorded recording").split())
FUNCTION = set(("what who whom whose which where why how whether when can could do does did have has had "
                "will would shall should may might must am is are was were be been being i me my mine myself "
                "we us our ours you your yours he she it him her his its they them their theirs a an the this "
                "these those that to for from over of in on with under at by as between into during about and "
                "or but if because while so than then there here any some all").split())
TOKEN = re.compile(r"\w+(?:['’]\w+)?", re.UNICODE)
VARIANTS = ("neg", "lead", "date", "cue", "all", "prefix", "shape")


def versions():
    sources = {file: sha((HERE / file).read_text(encoding="utf8")) for file in ("STYLE.md", "style.py")}
    require(sources["STYLE.md"] == STYLE, "R09Q protocol changed")
    return sources


def variants(query):
    spans = list(TOKEN.finditer(query))
    words = [m.group().casefold() for m in spans]
    masks = {"neg": {i for i, w in enumerate(words) if w in NEG or w.endswith(("n't", "n’t"))},
             "lead": set(range(min(2, len(words)))),
             "date": {i for i, w in enumerate(words) if w in DATE or any(c.isdigit() for c in w)},
             "cue": {i for i, w in enumerate(words) if w in CUE}}
    masks["all"] = set.union(*masks.values())

    def remove(mask):
        if not mask:
            return query
        pos = 0
        pieces = []
        for i in sorted(mask):
            span = spans[i]
            pieces.append(query[pos:span.start()])
            pos = span.end()
        pieces.append(query[pos:])
        return re.sub(r"[ \t]+", " ", "".join(pieces)).strip()

    out = {"original": query, **{name: remove(mask) for name, mask in masks.items()}}
    out["prefix"] = " ".join(m.group() for m in spans[:2])
    out["shape"] = " ".join("time" if i in masks["date"] else
                            "not" if i in masks["neg"] else
                            w if w in FUNCTION or w in CUE else "x" for i, w in enumerate(words))
    return out, {m: len(sets) for m, sets in masks.items()}, words[:1], len(words)


def encode_groups(data, split, unlock, encoder):
    out = {}
    for group in read_cache(data, split, "queries", unlock=unlock):
        person = sha("\n".join(sorted(group["queries"])))[:16]
        require(person not in out, "Duplicate person")
        rows = {}
        for key, query in group["queries"].items():
            # No bank of queries and no shared tokenization or threshold statistics.
            texts = variants(query)[0]
            cache = {s: encoder.encode([s], query=True, batch=1)[0].astype(float)
                     for s in dict.fromkeys(texts.values())}
            rows[key] = {name: (text, cache[text]) for name, text in texts.items()}
        out[person] = rows
    return out


def view(groups, which):
    result = {}
    for person, group in groups.items():
        items = {}
        for key, edits in group.items():
            text, vec = edits[which]
            items[key] = Feature(vec, ngrams(text), {}, {}, {})
        result[person] = items
    return result


def components(train, test):
    a, b = [np.stack([r.question for r in rows]) for rows in (train, test)]
    return {"bge": (a @ a.T, b @ a.T),
            "words": count_kernel(train, test, 0), "chars": count_kernel(train, test, 1)}


def infer(train, test, y, separate):
    require(train.keys() == y.keys() and train.keys().isdisjoint(test), "Fold or label leakage")
    tk, vk = sorted(train), sorted(test)
    grams = components([train[k] for k in tk], [test[k] for k in vk])
    labs = np.array([y[k] for k in tk], dtype=float)
    res = {}
    sets = {"Qtext": tuple(grams)}
    if separate:
        sets.update({k: (k,) for k in grams})
        sets["lex"] = ("words", "chars")
    for name, keys in sets.items():
        k, b = (sum(grams[r][i] for r in keys) / len(keys) for i in (0, 1))
        coeff, intercept = solve(k, labs)
        res[name] = expit(b @ coeff + intercept)
    return {k: {name: float(v[i]) for name, v in res.items()} for i, k in enumerate(vk)}


def run(args):
    gate(args.split, args.release_holdout)
    lock = versions()
    old = load(args.predictions)
    require(old["split"] == args.split and old["versions"] == fingerprints(), "Need frozen R09 predictions")
    training = args.split == "dev"
    encoder = Encoder(args.encoders, BGE_EN, threads=1)
    dev = encode_groups(args.data, "dev", False, encoder)
    test = dev if training else encode_groups(args.data, args.split, True, encoder)
    require(set(test) == set(old["groups"]) and (training or set(dev).isdisjoint(test)),
            "Person assignment changed")
    info = dict(encoder_calls=encoder.calls, truncated=encoder.truncated)
    del encoder
    raw = view(dev, "original")
    output = {k: {} for k in old["rows"]}
    for variant in ("original",) + VARIANTS:
        train_variants = raw if variant == "original" else view(dev, variant)
        targets = train_variants if training else view(test, variant)
        chosen = [{t: rows} for t, rows in targets.items()] if training else [targets]
        for group in chosen:
            target = combine(group.values())
            base = combine(part for k, part in raw.items() if k not in group)
            labels = train_bits(args.data, base)
            same = infer(base, target, labels, variant == "original")
            if variant == "original":
                for k, row in same.items():
                    output[k].update(row)
            else:
                refit = combine(part for k, part in train_variants.items() if k not in group)
                updated = infer(refit, target, labels, False)
                for k, row in updated.items():
                    output[k]["test_" + variant] = same[k]["Qtext"]
                    output[k]["refit_" + variant] = row["Qtext"]
        print("processed", variant, flush=True)
    drift = max(abs(row["Qtext"] - old["rows"][k]["scores"]["Qtext"]) for k, row in output.items())
    require(drift < 1e-7, "Question-only reconstruction failed")
    return dict(versions=lock, split=args.split, parent=sha(args.predictions.read_bytes()),
                encoding=info, max_abs_error=drift, rows=output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "encoders", "predictions", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--split", choices=("dev", "holdout"), default="dev")
    cli.add_argument("--release-holdout", action="store_true")
    args = cli.parse_args()
    start = perf_counter()
    with threadpool_limits(limits=1):
        output = run(args)
    print(write_once(args.out, output), output["encoding"], "reconstruction", output["max_abs_error"])
    print("elapsed seconds", round(perf_counter() - start, 3), "peak working set on Windows",
          getattr(psutil.Process().memory_info(), "peak_wset", None), "bytes")
