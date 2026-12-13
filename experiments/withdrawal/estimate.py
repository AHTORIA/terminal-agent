"""Fixed estimands. All primary comparisons use people, not arms or queries, as units."""
from __future__ import annotations

from collections import Counter
import math
from random import Random
from statistics import fmean

from dev import DESIGN, require


def pooled(records):
    acc = Counter()
    for record in records:
        acc.update(record)
    return dict(acc)


def summarize(trials):
    actors = [item["stress"] for item in trials]
    expected = set(actors[0])
    require(all(set(person) == expected for person in actors), "Incomplete design")
    counts = pooled(x["coverage"] for x in actors)
    row = {}
    for key in sorted(expected - {"coverage"}):
        by_person = [x[key] for x in actors]
        require(all(x["n"] > 0 for x in by_person), "Empty cluster")
        total = pooled(by_person)
        require(total["n"] == counts["eligible"], "Unequal arm denominators")
        total["macro"] = round(fmean(x["both"] / x["n"] for x in by_person), 9)
        total["macro_exposed"] = round(fmean(x["exposed"] / (2*x["n"]) for x in by_person), 9)
        total["macro_kept"] = round(fmean(x["kept"] / (2*x["n"]) for x in by_person), 9)
        row[key] = total
    natural = [item["natural"] for item in trials]
    labels = pooled(x["info"] for x in natural)
    require(labels["rows"] == counts.get("ineligible", 0) + counts["eligible"], "Lost questions")
    method = {k: pooled(x["methods"][k] for x in natural) for k in natural[0]["methods"]}
    return dict(people=len(trials), coverage=counts, stress=row, audit=labels, natural=method)


def choose(pilot):
    return max(DESIGN["methods"], key=lambda name: pilot["stress"][f"noisy/correct/{name}/bound"]["macro"])


def contrast(person_deltas):
    """Only release unordered counts of paired numerator changes by cluster size."""
    vector = [num / den for num, den, repetitions in person_deltas for _ in range(repetitions)]
    positive = sum(v > 0 for v in vector)
    negative = sum(v < 0 for v in vector)
    n = positive + negative
    p = min(1., 2 * sum(math.comb(n, k) for k in range(min(positive, negative) + 1)) / (2 ** n))
    rng = Random(DESIGN["seed"])
    reps = DESIGN["resamples"]
    shifts = sorted(fmean(rng.choices(vector, k=len(vector))) for _ in range(reps))
    return dict(delta=round(fmean(vector), 9), lo=round(shifts[math.ceil(.025*reps) - 1], 9),
                hi=round(shifts[math.ceil(.975*reps) - 1], 9), p_sign=p, wins=positive,
                ties=len(vector)-n, losses=negative, counts=person_deltas)


def correct_holm(items):
    value = 0.
    for i, row in enumerate(sorted(items, key=lambda x: x["p_sign"])):
        value = max(value, row["p_sign"] * (len(items) - i))
        row["p_holm"] = min(1., value)
    return items


def contrasts(trials, binder):
    out = []
    for test, candidate, control in DESIGN["contrasts"]:
        histogram = Counter()
        for trial in trials:
            first = "noisy/correct" if test == "noisy-minus-offpair" else test
            a = trial["stress"][f"{first}/{binder}/{candidate}"]
            b = trial["stress"][f"{first}/{binder}/{control}"]
            require(a["n"] == b["n"], "Mismatched controls")
            delta = a["both"] - b["both"]
            if test == "noisy-minus-offpair":
                c = trial["stress"][f"offpair/correct/{binder}/{candidate}"]
                d = trial["stress"][f"offpair/correct/{binder}/{control}"]
                require(c["n"] == d["n"] == a["n"], "Mismatched corruption controls")
                delta -= c["both"] - d["both"]
            histogram[delta, a["n"]] += 1
        counts = [[num, den, freq] for (num, den), freq in sorted(histogram.items())]
        out.append(dict(test=test, candidate=candidate, control=control, **contrast(counts)))
    return correct_holm(out)
