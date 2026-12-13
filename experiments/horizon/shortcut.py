"""Independent option-only replication and post-hoc length controls for R11.
This auxiliary audit reads labels on a separate cursor after freezing the visible-only rankings.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import time
import psutil

from source import HERE, LETTERS, MEMBERSHIP, SHARDS, corpus, encode, ensure_private, gate, load, parquet, parser, pinned, require, save, sha
from score import Cluster, estimates, number, rate, dist, counts, SEED, B
import numpy as np

CONTRACT = "89166807377e91da7ad1aed2790b02acef0e569370a5ab56127547258279929b"


def alternative_allocation(data, split, release):
    """Rebuild the roster via batch iterators, without the source.py index or pre-split projections."""
    gate(split, release)
    population = defaultdict(set)
    physical = []
    for i, name in enumerate(SHARDS):
        pf = parquet(pinned(data, name))
        j = 0
        for meta in pf.iter_batches(batch_size=128, columns=["id", "generator", "user_id"], use_threads=False):
            for row in meta.to_pylist():
                population[row["generator"]].add(row["user_id"])
                physical.append((i, j, row["user_id"], row["generator"], row["id"]))
                j += 1
    selected = []
    for g in sorted(population):
        people = sorted(population[g], key=lambda p: sha256(b"history/r11/v1/" + p.encode()).digest())
        for j, p in enumerate(people):
            if (4*(j+1) <= len(people)) == (split == "dev"):
                selected.append(p)
    actors = set(selected)
    require(len(actors) == len(selected), "Repeated participant")
    keep = [(i,j,sha256(("horizon/actor/" + who).encode()).hexdigest()[:24],g,
             sha256(("horizon/item/" + item).encode()).hexdigest()[:24])
            for i,j,who,g,item in physical if who in actors]
    proof = sha256("".join(p + "\n" for p in selected).encode()).hexdigest()
    require((proof, len(actors), len(keep)) == MEMBERSHIP[split], "Allocation mismatch")
    return keep


def visible(texts):
    """All arguments are literal public candidate strings. No question, history or metadata."""
    require(len(texts) in range(2, 6) and all(isinstance(t, str) and t.strip() for t in texts), "Missing option")
    h = [sha256(t.encode()).digest() for t in texts]
    lengths = [len(t) for t in texts]
    ordered = sorted(range(len(texts)), key=lambda i: (lengths[i], h[i]))
    rank = [ordered.index(i) + 1 for i in range(len(texts))]
    def first(vals):
        return vals.index(min(vals)) + 1
    def pick(vals):
        return min(range(len(vals)), key=lambda i: (vals[i], h[i]))+1
    def tied(vals):
        return [i+1 for i, v in enumerate(vals) if v == min(vals)]
    chosen = dict(shortest=ordered[0]+1, first_min=first(lengths),
                  fewest_words=pick([len(t.split()) for t in texts]), fewest_bytes=pick([len(t.encode()) for t in texts]))
    ties = dict(tied_uniform=tied(lengths), preview500=tied([len(t[:500]) + (3 if len(t)>500 else 0)
                                                           for t in texts]))
    return dict(choices=chosen, ties=ties, rank=rank, lengths=lengths, clean=len(texts) == 5 == len(set(texts)))


def freeze_options(data, work, split, release):
    rows = alternative_allocation(data, split, release)
    columns = {}
    frozen = {}
    for part, pos, actor, gen, key in rows:
        if part not in columns:
            columns[part] = parquet(data/"horizon"/SHARDS[part]).read(columns=["options"],
                                                                       use_threads=False).column(0)
        raw = json.loads(columns[part][pos].as_py())
        require([x["letter"] for x in raw] == list("ABCDE"[:len(raw)]), "Noncanonical letter order")
        frozen[key] = visible([x["option"] for x in raw])
    digest = sha(encode(frozen))
    save(work / split / "length-lock.json", dict(forecasts=digest, n=len(rows), contract=CONTRACT))
    return rows, frozen, digest


def attach(data, work, split, release, person, frozen, local=None):
    """Independently align the original forecasts and per-position labels, with no free-text output."""
    from plan import collect
    prepared = corpus(work, split, release)
    require([r["key"] for r in prepared] == [r[-1] for r in person], "Physical projections disagree")
    forecasts = collect(work, prepared, split, bool(local))
    provenance = dict(forecasts=sha(encode(forecasts)))
    if local:
        from score import local as read_trial
        report = read_trial(forecasts, data, work, split, release, local)
        provenance["local"] = {k:v for k,v in report.items() if k != "resources"}
    labels = {}
    items = []
    for part, pos, actor, gen, key in person:
        if key not in forecasts:
            continue
        values = frozen[key]
        pred = forecasts[key]["choices"]
        if not local and forecasts[key]["status"] == "ok":
            require(pred["shortest"] == LETTERS[values["choices"]["shortest"]-1], "Shortest choice differs")
        if part not in labels:
            labels[part] = parquet(data/"horizon"/SHARDS[part]).read(
                columns=["correct_letter", "has_evolved", "distractor_letter"], use_threads=False)
        z = labels[part].slice(pos, 1).to_pylist()[0]
        n = len(values["lengths"])
        positions = {k: i+1 for i, k in enumerate(LETTERS[:n])}
        first, second, *tail = sorted(values["lengths"])
        rank = values["rank"]
        gold = positions.get(z["correct_letter"], 0)
        old = positions.get(z["distractor_letter"], 0)
        require(isinstance(z["has_evolved"], bool), "Invalid change label")
        evolved = z["has_evolved"]
        selected = values["choices"] | {"reader_" + k if local else "action_" + k: positions.get(v, 0)
                                        for k, v in pred.items() if k in
                                        ("contrast", "current", "bm25", "recent", "anti_current",
                                         "contrast_reverse", "no_age", "no_spread", "contrast_style", "longest")}
        items.append(dict(actor=actor, gen=gen, m=n, gold=gold, old=old, evolved=evolved,
                          earlier=bool(evolved and old and old != gold),
                          small=10*second <= 11*first, similar=2*max(values["lengths"]) <= 3*first,
                          clean=values["clean"], rank=rank, selected=selected, ties=values["ties"],
                          min_chars=first, gap=second-first, ratio=second/first,
                          length=values["lengths"][gold-1] if gold else None))
    return items, provenance


def equivocation(cluster, hit, mask, rank, method_rank):
    """Rank balanced accuracy and marginal length-rank agreement, on clean five-option items."""
    included = rank[mask]
    gold_n = np.bincount(included, minlength=6)[1:]
    m_n = np.bincount(method_rank[mask], minlength=6)[1:]
    n = int(mask.sum())
    ref = float(np.dot(gold_n, m_n) / n**2) if n else None
    res = dict(selected_ranks=m_n.tolist(), marginal_match=number(ref),
               raw_minus_marginal=number(hit[mask].mean()-ref) if n else None)
    bins = np.arange(1,6)
    den = np.column_stack([cluster.grouped(mask & (rank == k)) for k in bins])
    num = np.column_stack([cluster.grouped(hit*mask*(rank == k)) for k in bins])
    res["hit_by_gold_rank"] = [rate(x, y) for x, y in zip(num.sum(0), den.sum(0))]
    res["balanced"] = None if 0 in gold_n else number((num.sum(0)/gold_n).mean())
    dw = cluster.weight @ den
    nw = cluster.weight @ num
    valid = (dw > 0).all(axis=1)
    boot = np.full(len(valid), np.nan)
    boot[valid] = (nw[valid]/dw[valid]).mean(axis=1)
    res.update(balanced_ci95=estimates(boot), valid_bootstraps=int(valid.sum()))
    return res, boot


def summarize(samples, local=False, reps=B):
    cluster = Cluster(samples, reps)
    methods = sorted(set().union(*(r["selected"] for r in samples)))
    tie_methods = sorted(samples[0]["ties"])
    def col(name):
        return np.array([r[name] for r in samples])
    def get_rank(r, k):
        return r["rank"][k-1] if k else 0
    old, earlier = col("old"), col("earlier")
    clean, changed, source = col("clean"), col("evolved"), col("gen")
    gold, m = col("gold"), col("m")
    rank = np.array([get_rank(r, r["gold"]) for r in samples])
    ranks = {name: np.array([get_rank(r, r["selected"].get(name, 0)) for r in samples]) for name in methods}
    answers = {name: np.array([r["selected"].get(name, 0) for r in samples]) for name in methods}
    hit = {name: ((v == gold) & (gold != 0)).astype(float) for name, v in answers.items()}
    for name in tie_methods:
        hit[name] = np.asarray([(r["gold"] in r["ties"][name])/len(r["ties"][name]) for r in samples])
    all_items = np.ones(len(samples), dtype=bool)
    tied = np.asarray([len(r["ties"]["tied_uniform"]) > 1 for r in samples])
    strata = sorted(set(source.tolist()))
    masks = dict(all=all_items, evolved=changed, static=~changed, eligible=earlier,
                 clean5=clean, clean5_evolved=clean & changed, clean5_static=clean & ~changed,
                 similar_first_two=clean & col("small"), similar_all=clean & col("similar"),
                 similar_both=clean & col("small") & col("similar"))
    for g in strata:
        masks["gen/"+g] = source == g
        masks["evolved/"+g] = changed & (source == g)
    by = {}
    prefix = "reader_" if local else "action_"
    comparisons = [(prefix+"contrast", prefix+k) for k in ("bm25", "recent", "current")]
    comparisons += [(prefix+k, "shortest") for k in ("contrast", "bm25", "recent", "current")]
    info = {}
    for label, mask in masks.items():
        n = int(mask.sum())
        assessed = mask & clean & (gold > 0)
        summary = dict(n=n, people=int((cluster.grouped(mask) > 0).sum()),
                       uniform=rate(np.sum((gold[mask] > 0)/m[mask]), n),
                       positions=counts(gold[mask].tolist()), shortest_ties=int((mask & tied).sum()),
                       minimum=dist(col("min_chars")[mask]), gap=dist(col("gap")[mask]),
                       second_over_first=dist(col("ratio")[mask]),
                       rank_n=int(assessed.sum()), gold_ranks=counts(rank[assessed].tolist()),
                       methods={}, rank_comparison={})
        draw = {}
        for k, successful in hit.items():
            result = dict(correct=number(successful[mask].sum()), accuracy=rate(successful[mask].sum(), n))
            if k in ["shortest", "first_min", "tied_uniform", "preview500"]:
                out = cluster.interval(successful, mask)
                result.update(ci95=out["ci95"], actor_macro=out["macro"],
                              leave_person_out=out["leave_person_out"])
            if k in methods:
                ex = mask & earlier
                chose_old = int(((answers[k] == old) & ex).sum())
                result.update(eligible_n=int(ex.sum()), old=chose_old,
                              old_given_error=rate(chose_old, int(ex.sum()-successful[ex].sum())))
                # Balanced reports refer only to the clean five-option portion.
                extra, draw[k] = equivocation(cluster, successful, assessed, rank, ranks[k])
                result.update(extra)
            summary["methods"][k] = result
        for x,y in comparisons:
            lhs, rhs = [summary["methods"][k].get("balanced") for k in (x,y)]
            delta = draw[x]-draw[y]
            summary["rank_comparison"][x+" - "+y] = dict(
                balanced_delta=number(lhs-rhs) if None not in (lhs, rhs) else None,
                ci95=estimates(delta), raw_clean=cluster.interval(hit[x]-hit[y], assessed))
        by[label] = summary
    threshold = by["all"]["methods"]["shortest"]["ci95"][0]
    confirms = dict(lower_above_half=threshold is not None and threshold > .5,
                    above_random_in_each=all(by[k]["n"] and by[k]["methods"]["shortest"]["accuracy"] >
                                             by[k]["uniform"] for k in ["evolved","static"]+["gen/"+g for g in strata]))
    confirms["supported"] = all(confirms.values())
    return dict(n=len(samples), actors=cluster.k, draws=reps, seed=SEED, by=by,
                length_test=confirms if not local else None)


def audit(data, work, split, release, baseline, local=None):
    gate(split, release)
    ensure_private(work)
    require(sha((HERE / "LENGTH.md").read_text(encoding="utf8")) == CONTRACT, "Length protocol changed")
    rows, predicted, digest = freeze_options(data, work, split, release)
    samples, provenance = attach(data, work, split, release, rows, predicted, local)
    checked = load(baseline)
    require(checked["split"] == split and checked["provenance"]["forecasts"] == provenance["forecasts"],
            "Different partition or forecasts")
    if local:
        require(checked["provenance"]["local"]["requests_sha256"] == provenance["local"]["requests_sha256"],
                "Wrong local observations")
    result = summarize(samples, bool(local))
    require(checked["n"] == result["n"] and checked["actors"] == result["actors"], "Wrong denominator")
    for group in ("all", "evolved", "static"):
        a = checked["by"][group]
        b = result["by"][group]
        positions = {LETTERS[int(p)-1] if p!="0" else "!": n for p,n in b["positions"].items()}
        require(positions == a["gold_positions"], "Position totals disagree")
        for method in ("bm25", "contrast", "recent", "current"):
            other = ("reader_" if local else "action_") + method
            require(a["methods"][method]["correct"] == b["methods"][other]["correct"],
                    "Mismatched answer key")
        if not local:
            require(b["methods"]["shortest"]["correct"] == a["methods"]["shortest"]["correct"],
                    "Independent lengths disagree")
    provenance.update(baseline=sha(encode(checked)), length_digest=digest, protocol=CONTRACT,
                      script=sha(Path(__file__).read_text(encoding="utf8")))
    return dict(**result, split=split, experiment="R11b-reader" if local else "R11b-actions",
                prognosis="diagnostic" if split=="dev" or local else "confirmatory",
                provenance=provenance)


if __name__ == "__main__":
    cli = parser()
    cli.add_argument("--baseline", type=Path, required=True)
    cli.add_argument("--reader", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    before = time.perf_counter()
    results = audit(args.data, args.work, args.split, args.release_holdout, args.baseline, args.reader)
    save(args.out, results)
    print(args.split, results["n"], results["actors"], results["length_test"])
    print("shortest", results["by"]["all"]["methods"]["shortest"])
    print("aggregate digest", sha(encode(results)), "elapsed", round(time.perf_counter()-before, 3),
          "peak bytes", getattr(psutil.Process().memory_info(), "peak_wset", None))
