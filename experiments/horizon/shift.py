"""R11c. A within-person, within-item complete circular calendar ablation. CPU only."""
from __future__ import annotations

from pathlib import Path
import time

from source import HERE, LETTERS, corpus, encode, gate, history, load, parser, reader, require, save, sha
from actions import LIMIT, bm, canonical, clear, feedback, history_slice, lexical, profile, words
from plan import collect
import numpy as np
import psutil

CONTRACT = "c6c047e1a2681f088fb59943adf303b00484e6ee7a26542ef23797367f0137f4"


def panels(ages, base, days):
    """A within-day common multiplier cannot change which action wins within that day."""
    by_day = {}
    anchors = []
    for i, day in enumerate(days):
        by_day.setdefault(day, []).append(i)
    winners = []
    actual = base * np.exp2(-ages/30)
    for indices in by_day.values():
        anchors.append(min(ages[i] for i in indices))
        winners.append(max(indices, key=lambda i: (actual[i], i)))
    anchors = np.array(anchors)
    winners = np.asarray(winners)
    require((anchors > 0).all() and (np.diff(anchors) < 0).all(), "Calendar out of order")
    d = len(winners)
    # Relative time inside each block is held fixed, and every replacement anchor is positive.
    offset = ages[winners] - anchors
    shifts = np.arange(d)
    using = (shifts[None, :] - shifts[:, None]) % d
    replacement = anchors[using] + offset
    weights = base[winners] * np.exp2(-replacement/30)
    weights[0] = actual[winners]  # Avoid arithmetic cancellation in the exact reproduction arm.
    # Stable preference for the more recent action breaks an exact tie as in actions.select.
    take = (d-1) - np.argsort(-weights[:, ::-1], axis=1, kind="stable")[:, :LIMIT]
    take.sort(axis=1)
    return winners, weights, take


def shifts(units, query, options):
    """No identifiers, labels, dates from other histories, or generation metadata in the score."""
    order = canonical(options)
    acts = [profile(options[i]) for i in order]
    past = [profile(u.reply) for u in units]
    sim_words = np.array([[lexical(x,y) for y in acts] for x in past])
    p = np.array([x[0] for x in past])
    q = np.array([x[0] for x in acts])
    sim_form = 1 - np.mean(abs(p[:, None, :]-q[None, :, :]), axis=-1)
    sim = .5 * sim_words + .5 * sim_form
    centered = sim - sim.mean(1, keepdims=True)
    cue = np.asarray([feedback(x.next_user) for x in units])
    topical = bm(query, [words(u.ask) for u in units])
    base = (.1 + topical)*(.03 + sim.std(1))*(1 + np.abs(cue))
    winners, weights, chosen = panels(np.asarray([x.age for x in units]), base,
                                      [u.date[:10] for u in units])
    signs = np.where(cue == 0, .3, cue)[winners]
    centered = centered[winners]
    d = len(winners)

    def action(step, adjusted):
        rows = chosen[step if adjusted else 0]
        w = weights[step, rows].copy()
        if w.sum() < 1e-12:
            w[:] = 1
        result = (w*signs[rows]) @ centered[rows]
        return LETTERS[order[int(result.argmax())]]
    first = action(0, True)
    def distribution(full):
        choices = [action(t, full) for t in range(1, d)] or [first]
        return {k: choices.count(k) for k in LETTERS[:len(options)]}
    return dict(true=first, rotations=d-1, full=distribution(True), fixed=distribution(False),
                changed_sets=int(np.any(chosen[1:] != chosen[0], axis=1).sum()))


def describe(work, split):
    require(sha((HERE/"TIME.md").read_text(encoding="utf8")) == CONTRACT, "Calendar protocol changed")
    return dict(algorithm=sha(Path(__file__).read_text(encoding="utf8")), contract=CONTRACT,
                main=load(work / split / "all.json"))


def calculate(data, work, split, release):
    rows = corpus(work, split, release)
    forecasts = collect(work, rows, split)
    api = reader(data, "horizon/evaluate.py")
    setup = describe(work, split)
    folder = work/split/"shift"
    save(folder/"settings.json", setup)
    before = time.perf_counter()
    observed = {}
    last = None
    for i, row in enumerate(sorted(rows, key=lambda x: (x["actor"], x["key"])), 1):
        if last != row["actor"]:
            clear()
            last = row["actor"]
        key = row["key"]
        output = folder / (key+".json")
        if not output.exists():
            sections = api["parse_conversations"](history(work, split, row))
            units, query, _, _ = history_slice(sections)
            obs = shifts(units, query, row["options"]) if units and query else dict(
                true="", rotations=0, full={}, fixed={}, changed_sets=0)
            save(output, dict(key=key, **obs))
        obs = load(output)
        require(obs["key"] == key and forecasts[key]["choices"].get("contrast","") == obs["true"],
                "Zero displacement is not the registered action")
        observed[key] = obs
        if i % 100 == 0:
            print(i, "elapsed", round(time.perf_counter()-before, 2), flush=True)
    save(folder/"done.json", dict(**setup, forecasts=sha(encode(observed)), n=len(rows)))
    print("exact replays", len(rows), "elapsed", round(time.perf_counter()-before, 3),
          "peak bytes", getattr(psutil.Process().memory_info(), "peak_wset", None), flush=True)


def paired(data, work, split, release):
    from score import Cluster, B, SEED, dist, label_rows, number
    rows = corpus(work, split, release)
    forecasts = collect(work, rows, split)
    folder = work/split/"shift"
    observed = {r["key"]: load(folder/(r["key"]+".json")) for r in rows}
    setup = describe(work, split)
    proof = load(folder/"done.json")
    require(proof == dict(**setup, forecasts=sha(encode(observed)), n=len(rows)), "Changed shift input")
    for k, obs in observed.items():
        require(obs["key"] == k and obs["true"] == forecasts[k]["choices"].get("contrast",""),
                "Missing replay")
    # Only after every condition and the baseline reproduction have been verified.
    labels = label_rows(data, work, split, release, rows, forecasts)
    actual = list(observed.values())
    require(len(labels) == len(actual) and all(
        row["actor"] == lab["actor"] and obs["true"] == lab["pred"].get("contrast","")
        for row, lab, obs in zip(rows, labels, actual, strict=True)), "Order changed")
    cluster = Cluster(labels)
    changed = np.array([r["evolved"] for r in labels])
    eligible = np.array([r["evolved"] and r["present"] and r["gold"] != "!" and r["old"] != r["gold"]
                         for r in labels])
    n = np.array([max(1, x["rotations"]) for x in actual])
    set_change = np.array([x["changed_sets"] for x in actual])/n
    def choices(method, name):
        values = []
        for lab, obs in zip(labels, actual):
            seek = obs["true"] if name=="true" else lab[name]
            if method=="true":
                values.append(float(obs["true"] == seek))
            else:
                require(sum(obs[method].values()) == (max(1, obs["rotations"]) if obs["true"] else 0),
                        "Wrong shift count")
                values.append(obs[method].get(seek, int(not seek))/max(1, obs["rotations"]))
        return np.array(values)
    fresh = choices("true", "gold")
    old = choices("true", "old")
    by = {}
    masks = dict(all=np.ones(len(labels), dtype=bool), evolved=changed, static=~changed, eligible=eligible)
    for g in sorted({x["gen"] for x in labels}):
        masks["evolved/"+g] = changed & np.array([x["gen"] == g for x in labels])
    for name, mask in masks.items():
        def mean(x):
            return number(x[mask].mean()) if mask.any() else None
        stats = dict(n=int(mask.sum()), people=int((cluster.grouped(mask) > 0).sum()), actual=mean(fresh),
                     actual_old=mean(old) if name=="eligible" else None, changed_dates=mean(set_change))
        for method in ("full", "fixed"):
            counterfactual = choices(method, "gold")
            historic = choices(method, "old")
            stats[method] = dict(expected=mean(counterfactual), changed_letter=mean(1-choices(method, "true")),
                                 paired=cluster.interval(fresh-counterfactual, mask))
            if name=="eligible":
                stats[method].update(old=mean(historic), paired_old=cluster.interval(old-historic, mask))
        by[name] = stats
    e = by["evolved"]["full"]["paired"]
    s = by["static"]["full"]["paired"]
    o = by["eligible"]["full"]["paired_old"]
    rule = dict(gain=e["diff"] is not None and e["diff"] >= .03,
                lower=e["ci95"][0] is not None and e["ci95"][0] > 0,
                static=s["diff"] is not None and s["diff"] >= -.02,
                old=o["diff"] is not None and o["diff"] <= 0)
    rule["supported"] = all(rule.values())
    return dict(split=split, experiment="R11c-calendar", preregistered_after_main=rule, by=by,
                seed=SEED, bootstraps=B, projection=load(work/split/"source.json")["projection"],
                provenance=proof, anchors=dist([x["rotations"] for x in actual]),
                n=len(rows), exact_replays=len(labels), actors=cluster.k)


if __name__ == "__main__":
    cli = parser()
    cli.add_argument("--out", type=Path, help="Only score a fully frozen forecast when supplied")
    args = cli.parse_args()
    gate(args.split, args.release_holdout)
    if args.out is None:
        calculate(args.data, args.work, args.split, args.release_holdout)
    else:
        result = paired(args.data, args.work, args.split, args.release_holdout)
        save(args.out, result)
        print("evolved", result["by"]["evolved"], "digest", sha(encode(result)))
