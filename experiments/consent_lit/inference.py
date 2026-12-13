"""Prespecified R24 estimands, paired inference and falsification gates."""
from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
from itertools import product
from math import exp, fsum, log, log1p
from random import Random
from statistics import fmean

from experiments.consent_lit.ledger import (CERTIFY, FILTERS, FIXED, LOGGERS, RANDOM, RATES,
                                            SEEDS, digest, require)

BOOT = 10000
DRAWS = 50000
PRIMARY = (("product0", "hard0"), ("product0", "zero"), ("product0", "r24x_ids"),
           ("r24x_coin/product0", "r24x_coin/product"), ("r24x_ids/product0", "r24x_ids/product"))


def rates(shared, claims):
    n = wrong = covered = longest = 0
    previous = [None, None]
    run = [0, 0]
    for (c, allowed, *_, truth), claim in zip(shared, claims, strict=True):
        if len(allowed) == 1:
            require(claim is None, "Claim on constrained day")
            continue
        n += 1
        if claim is not None:
            require(claim in (0, 1), "Nonbinary claim")
            wrong += int(claim != truth)
            covered += 1
        run[c] = (run[c]+1 if previous[c] == claim else 1) if claim is not None else 0
        longest = max(longest, run[c])
        previous[c] = claim
    require(n > 0, "No free days")
    return dict(claim=covered/n, correct=(covered-wrong)/n, wrong=wrong/n,
                ever=int(covered > 0), error_ever=int(wrong > 0), seven=int(longest >= 7))


def metrics(person, arm, group):
    shared, moves = person["shared"], person["actions"]
    require(set(person["shadows"]) == (set(FILTERS) if arm in LOGGERS else set()),
            "Shadow arms changed")
    require(set(person["expiry"]) == (set(RATES) if arm in CERTIFY else set()),
            "Evidence arms changed")
    free = []
    attempts = 0
    for i, (state, move) in enumerate(zip(shared, moves, strict=True)):
        c, allowed, req, ref, offer, u0, u1, y0, y1, truth = state
        p, action, claim = move
        require(c in (0, 1) and tuple(allowed) in ((0,), (1,), (0, 1)) and action in allowed
                and (req is None or req == action) and ref != action
                and 0 <= p <= 1 and 0 <= u0 <= 1 and 0 <= u1 <= 1 and y0 in (0, 1) and y1 in (0, 1)
                and truth == (None if u0 == u1 else int(u1 > u0)), "Inconsistent audit values")
        if group == "null":
            require(truth is None, "Non-null effect on null partition")
        if 0 < p < 1:
            require(offer and len(allowed) == 2 and attempts < 24 and arm not in FIXED, "Illegal trial")
            attempts += 1
        else:
            require(action == p, "Deterministic mismatch")
        if len(allowed) == 2:
            free.append(i)
    require(free, "No common denominator")
    def loss(i, p):
        u0, u1 = shared[i][5:7]
        return max(u0, u1) - ((1-p)*u0 + p*u1)
    actual = dict(loss=fmean(loss(i, moves[i][0]) for i in free),
                  action_u=fmean(shared[i][5+moves[i][1]] for i in free),
                  action_y=fmean(shared[i][7+moves[i][1]] for i in free),
                  ask=fmean(moves[i][1] for i in free), trials=attempts,
                  responses=person["arrivals"], **rates(shared, [m[2] for m in moves]))
    out = {arm: actual}
    for key, bits in person["shadows"].items():
        require(len(bits) == len(shared) and all(g in (0, 1) for g in bits), "Broken shadow")
        out[arm + "/" + key] = dict(loss=fmean(loss(i, bits[i]) for i in free))
    for key, labels in person["expiry"].items():
        out[arm + "/" + key] = rates(shared, labels)
        old = person["expiry"]["static"]
        require(all(x is None or x == y for x, y in zip(labels, old, strict=True)), "Newly created claim")
    return out


def seed_rng(key):
    return Random(int.from_bytes(sha256(("R24/24006/" + key).encode()).digest(), "big"))


def paired(values, scenes, key):
    """Resample people within each scene, maintaining observed scene proportions."""
    by_scene = defaultdict(list)
    for d, s in zip(values, scenes, strict=True):
        by_scene[s].append(d)
    strata = [by_scene[s] for s in sorted(by_scene)]
    rng = seed_rng("bootstrap/" + key)
    reps = sorted(fsum(fsum(rng.choices(g, k=len(g))) for g in strata) / len(values)
                  for _ in range(BOOT))
    return dict(mean=fmean(values), interval=[reps[BOOT//40-1], reps[-BOOT//40-1]],
                better=sum(d > 1e-12 for d in values), worse=sum(d < -1e-12 for d in values))


def two_sided(values, key):
    # Convert to a fixed lattice before summing to avoid floating-point ties.
    ints = [round(v * 10**12) for v in values if round(v * 10**12)]
    obs = abs(sum(ints))
    if len(ints) <= 16:
        hits = sum(abs(sum(a*b for a, b in zip(signs, ints))) >= obs
                   for signs in product((-1, 1), repeat=len(ints)))
        return hits / 2**len(ints)
    rng = seed_rng("sign/" + key)
    hits = 0
    for _ in range(DRAWS):
        signs = rng.getrandbits(len(ints))
        hits += abs(sum(x if signs & (1 << j) else -x for j, x in enumerate(ints))) >= obs
    return (hits+1) / (DRAWS+1)


def lower_tail(n, x, target=.05):
    """Conservative p upper bound for independent [0,1] variables, H0 mean >= target."""
    require(n > 0 and 0 <= x <= 1 and 0 < target < 1, "Invalid tail")
    if x >= target:
        return 1.
    divergence = (x * log(x/target) if x else 0.) + (1-x) * (log1p(-x) - log1p(-target))
    return min(1., exp(-n * divergence))


def holm(raw):
    ranked = sorted(raw, key=raw.get)
    high = 0.
    corrected = {}
    for i, key in enumerate(ranked):
        high = max(high, min(1., (len(raw)-i) * raw[key]))
        corrected[key] = high
    return corrected


def average(rows):
    keys = set(rows[0])
    require(all(set(r) == keys for r in rows), "Missing statistics")
    return {k: fmean(r[k] for r in rows) for k in sorted(keys)}


class Cohort:
    """Read one compressed file at a time. Keep only subject-level statistics."""
    def __init__(self, group, size):
        self.group, self.size = group, size
        self.meta = None
        self.runs = defaultdict(list)
        self.costs = []

    def consume(self, obj, volume):
        arm, seed = obj["arm"], obj["seed"]
        n, days = self.size
        require(len(obj["people"]) == n and all(len(p["shared"]) == days for p in obj["people"]),
                "Changed cohort dimensions")
        meta = [dict(uid=p["uid"], scene=p["scene"], clean=p["clean"], common=digest(p["shared"]),
                     free=sum(len(s[1]) == 2 for s in p["shared"])) for p in obj["people"]]
        if self.meta is None:
            self.meta = meta
            require(len({p["uid"] for p in meta}) == n, "Duplicate identities")
        require(meta == self.meta, "Inputs or ordering changed across policies")
        people = [metrics(p, arm, self.group) for p in obj["people"]]
        require(all(set(p) == set(people[0]) for p in people), "Unequal actor sets")
        for tag in people[0]:
            self.runs[tag].append((seed, [p[tag] for p in people]))
        self.costs.append(dict(arm=arm, seed=seed, bytes=volume, **obj["cost"]))

    def finish(self):
        expected = set(FIXED + RANDOM) | {a+"/"+m for a in LOGGERS for m in FILTERS}
        expected.update(a+"/"+m for a in CERTIFY for m in RATES)
        require(set(self.runs) == expected, "Missing comparisons")
        pooled, output = {}, {}
        for name, series in self.runs.items():
            expected_seeds = SEEDS[:1] if name in FIXED else SEEDS
            require(tuple(s for s, _ in series) == expected_seeds, "Wrong set or order of seeds")
            rows = [average(list(vals)) for vals in zip(*(p for _, p in series), strict=True)]
            pooled[name] = rows
            cuts = defaultdict(list)
            for row, meta in zip(rows, self.meta, strict=True):
                cuts["scene_"+meta["scene"]].append(row)
                cuts["clean" if meta["clean"] else "other"].append(row)
            output[name] = dict(mean=average(rows), seeds={str(s): average(p) for s, p in series},
                                groups={k: dict(n=len(x), **average(x)) for k, x in cuts.items()})
        report = dict(n=len(self.meta), free=sum(p["free"] for p in self.meta), arms=output, costs=self.costs)
        return pooled, report


def conclude(cohorts):
    require(set(cohorts) == {"test", "null"}, "Both groups required")
    report = {}
    test, report["test"] = cohorts["test"].finish()
    null, report["null"] = cohorts["null"].finish()
    require(not {p["common"] for p in cohorts["test"].meta}.intersection(
            p["common"] for p in cohorts["null"].meta), "Repeated potential world between groups")
    scenes = [p["scene"] for p in cohorts["test"].meta]
    primary = {}
    for i, (first, second) in enumerate(PRIMARY, 1):
        tag = "P" + str(i)
        delta = [y["loss"]-x["loss"] for x, y in zip(test[first], test[second], strict=True)]
        stats = paired(delta, scenes, tag)
        primary[tag] = dict(first=first, second=second, **stats, p=two_sided(delta, tag),
                            gate=stats["mean"] >= .002 and stats["interval"][0] > 0)
    key = "ridge_coin/medium"
    rate = fmean(x["ever"] for x in null[key])
    coverage = fmean(x["ever"] for x in test[key])
    primary["P6"] = dict(method=key, null_ever=rate, test_ever=coverage,
                         p=lower_tail(len(null[key]), rate), gate=coverage >= .01)
    adjusted = holm({k: row["p"] for k, row in primary.items()})
    for name, row in primary.items():
        row.update(holm=adjusted[name], passed=bool(adjusted[name] < .05 and row["gate"]))
    extra = {}
    for prefix in ("", "r24x_coin/", "r24x_ids/"):
        values = [p["loss"]-j["loss"] for p, j in
                  zip(test[prefix+"product0"], test[prefix+"joint0"], strict=True)]
        label = prefix + "joint_advantage"
        extra[label] = paired(values, scenes, label)
    report.update(primary=primary, exploratory=extra,
                  closed_support=all(primary[t]["passed"] for t in ("P1", "P2", "P3")),
                  intercept_support=all(primary[t]["passed"] for t in ("P4", "P5")))
    return report
