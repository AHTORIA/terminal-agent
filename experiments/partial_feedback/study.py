"""R31 fixed one-batch runner, frozen comparisons and independent archive rescoring."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import UTC, datetime
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
import re
import sys
import time

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_key] = "1"

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import scipy
from benchmarks.observability import api
from experiments.partial_feedback.methods import METHODS

Q = api.BUDGETS
TARGET = "capacity"
SEED = 914031
BOOT = 9999
FLIPS = 49999
# Positive gain = comparator minus target interval score. No alternative
# method can be substituted for the designated primary after viewing output.
FAMILY = (
    ("A", "vexact", (0.,), .10),
    ("B", "vexact", (.125,), .03),
    ("C", "vexact", (.375,), .01),
    ("D", "relaxed", Q, .01),
    ("E", "no_sign", (.125, .375), .005),
    ("F", "linkbayes", Q, .02),
    ("G", "switch", (.125, .375), .01),
)
METRICS = ("covered", "width", "interval_score", "declared", "wrong", "correct",
           "absolute_error", "squared_error", "failed", "usable_coverage",
           "miss_distance", "signed_utility", "n_verified")
FILES = (
    "benchmarks/observability/PROTOCOL.md", "benchmarks/observability/api.py",
    "benchmarks/observability/example.py", "benchmarks/observability/world.py",
    "benchmarks/observability/test_world.py", "benchmarks/observability/witness.py",
    "research/R31_WORLD.md", "research/R31_CONTROLS.md", "research/R31_METHOD.md",
    "research/PRE_RELEASE_R31.md", "experiments/observability_controls/methods.py",
    "experiments/partial_feedback/frontier.py", "experiments/partial_feedback/envelope.py",
    "experiments/partial_feedback/methods.py", "experiments/partial_feedback/study.py",
    "experiments/partial_feedback/test_frontier.py", "experiments/partial_feedback/test_study.py",
)
WORLD = {
    "benchmarks/observability/PROTOCOL.md":"70dc0830a5e15656f3a4b7332a9c6ce9fffcb3cb7630dcd0ef1fbfa902edcf8c",
    "benchmarks/observability/api.py":"783f77d3683eb18d5a2d7adc7d69cd47f1654e14db0d10bad4544331eb47b650",
    "benchmarks/observability/example.py":"d9eaefa56241dd81464017f547943cd53b546af232c09b78dee250e3cf4eca2a",
    "benchmarks/observability/world.py":"856b1a16ae8e899531a14ccc1622ec3c1655ca116a801a0bd9f52ecb6c01f4f6",
    "benchmarks/observability/test_world.py":"8b05639dae718e0dd7d5c39a49075918d74d3714b00f9f48967d298cf4989730",
    "benchmarks/observability/witness.py":"8a08c2f2d1b9e49c42213aa3fed53d08d45e4420a790d2317d90616de61f74e0",
    "research/R31_WORLD.md":"695bd53a04ba619d9d40460f2199a07817c1d992520496b6baff950c7923086a",
}


def identity():
    digests = {name: sha256((ROOT/name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
               for name in FILES}
    if any(digests[name] != h for name, h in WORLD.items()):
        raise ValueError("generator or public contract differs from precommitment")
    return dict(files=digests, methods=list(METHODS), family=FAMILY, metrics=METRICS,
                alpha=api.ALPHA, seed=SEED, bootstrap=BOOT, paired_flips=FLIPS)


def digest(x):
    return sha256(api.encode(x)).hexdigest()


def save(path, obj):
    with path.open("xb") as f:
        f.write(api.encode(obj) + b"\n")


def read(path):
    return json.loads(path.read_bytes())


def date():
    return datetime.now(UTC).isoformat()


def start(folder, split, lock, receipt):
    if split == "test":
        if not receipt or not re.fullmatch("[0-9a-f]{40}", receipt):
            raise ValueError("need the public research registration commit")
        if lock != digest(identity()):
            raise ValueError("need externally frozen plan hash")
    folder.mkdir(exist_ok=False, parents=True)
    meta = dict(split=split, methods=list(METHODS), started=date(), lock=lock, receipt=receipt,
                numpy=np.__version__, scipy=scipy.__version__, python=platform.python_version(),
                os=platform.system(), machine=platform.machine())
    save(folder/"started.json", meta)
    duration = {}
    then = time.perf_counter()
    rows = api.evaluate(split, METHODS, preregistered=(split == "test"), timings=duration)
    seconds = time.perf_counter() - then
    save(folder/"predictions.json", rows)
    save(folder/"timings.json", duration)
    save(folder/"completed.json", dict(ended=date(), rows=len(rows), seconds=seconds,
                                     started=digest(meta), predictions=digest(rows),
                                     timings=digest(duration)))
    print("archive written", split, len(rows), digest(rows), round(seconds, 2), "s", flush=True)


def verify(rows, split):
    seen, groups, counts = {}, {}, Counter()
    copies = defaultdict(list)
    clusters = defaultdict(set)
    by_uid = defaultdict(list)
    for row in rows:
        uid, c, q = row["uid"], row["cluster"], row["budget"]
        if q not in Q or (uid,q) in seen or row["valid"] not in (True, False):
            raise ValueError("duplicate or invalid design")
        if not 0 <= row["n_verified"] <= row["n_eligible"] <= api.QUERY:
            raise ValueError("inconsistent audit count")
        if not 0 <= row["n_reports"] <= api.QUERY or q == 0 and row["n_verified"]:
            raise ValueError("inconsistent report or audit count")
        seen[uid,q] = row
        groups.setdefault(c, (row["scene"],row["valid"]))
        if groups[c] != (row["scene"],row["valid"]):
            raise ValueError("cluster crosses the sampling stratum")
        if row["delta"] != row["u1"] - row["u0"] or set(row["predictions"]) != set(METHODS):
            raise ValueError("inconsistent target or missing methods")
        if any((not p["failed"] and api.normalize(p) != p) or
               (p["failed"] and (p["lo"],p["hi"],p["estimate"]) != (-1.,1.,0.))
               for p in row["predictions"].values()):
            raise ValueError("invalid archived normalization")
        clusters[c].add(uid)
        by_uid[uid].append(row)
        counts[q] += 1
        copies[row["obs_sha256"]].append(row)
    for same in by_uid.values():
        if len(same) != len(Q) or any(len({r[k] for r in same}) != 1
                                     for k in ("cluster","delta","u0","u1","n_reports","n_eligible")):
            raise ValueError("incomplete paired panel")
        x = [r["n_verified"] for r in sorted(same,key=lambda z:z["budget"])]
        if x != sorted(x):
            raise ValueError("verification not nested")
    if {len(v) for v in clusters.values()} - {1,2} or len(groups) != {"dev":32,"test":240}[split]:
        raise ValueError("wrong cluster panel")
    pairs = [g for g in copies.values() if len(g)>1]
    opposite = [g for g in pairs if min(r["delta"] for r in g)<0<max(r["delta"] for r in g)]
    disagree = {m:sum(len({digest(x["predictions"][m]) for x in pair})>1 for pair in pairs)
                for m in METHODS}
    return dict(clusters=len(groups), people=len(by_uid), rows=len(rows),
                by_budget={str(q):counts[q] for q in Q}, identical_groups=len(pairs),
                opposite_groups=len(opposite), disagreement=disagree,
                strata=dict(Counter(scene for scene,_ in groups.values())))


def scored(r, m):
    z = api.score(r["predictions"][m], r["delta"])
    z.update(usable_coverage=z["covered"]*(1-z["failed"]),
             miss_distance=(z["interval_score"]-z["width"])/20,
             signed_utility=z["correct"]-9*z["wrong"], n_verified=r["n_verified"])
    return z


def panel(rows, budgets):
    cells = defaultdict(list)
    scene = {}
    for row in rows:
        if row["budget"] not in budgets:
            continue
        c = row["cluster"]
        scene[c] = row["scene"]
        values = []
        for m in METHODS:
            z = scored(row,m)
            values.append([z[k] for k in METRICS])
        cells[c].append(values)
    ids = sorted(cells)
    cube = np.asarray([np.mean(cells[c],axis=0) for c in ids])
    return ids,[scene[c] for c in ids],cube


def draws(strata, n_draws=BOOT):
    """Stratified resampling of whole clusters, preserving stratum and budget composition."""
    rng = np.random.default_rng(SEED)
    counts = np.zeros((n_draws,len(strata)),dtype=np.int32)
    for s in sorted(set(strata)):
        idx = np.flatnonzero(np.asarray(strata) == s)
        counts[:,idx] = rng.multinomial(len(idx), np.full(len(idx),1/len(idx)), size=n_draws)
    return counts/len(strata)


def summary(rows, budgets, *, bootstrap=True):
    unit = [x for x in rows if x["budget"] in budgets]
    ids, strata, cube = panel(unit,budgets)
    avg = cube.mean(axis=0)
    intervals = None
    if bootstrap:
        reps = draws(strata) @ cube.reshape(len(ids),-1)
        intervals = np.quantile(reps,[.025,.975],axis=0).reshape(2,*avg.shape)
    result = {}
    for j,m in enumerate(METHODS):
        raw = [scored(x,m) for x in unit]
        point = dict(zip(METRICS, avg[j].tolist()))
        cnt = {k:sum(x[k] for x in raw) for k in ("wrong","correct","declared","failed","covered")}
        cnt["n"] = len(raw)
        cnt["wrong_given_assertion"] = cnt["wrong"]/cnt["declared"] if cnt["declared"] else None
        point["wrong_given_assertion"] = point["wrong"]/point["declared"] if point["declared"] else None
        point["rmse"] = math.sqrt(point["squared_error"])
        entry = dict(cluster_mean=point,raw=cnt)
        if bootstrap:
            entry["percentile95"] = {k:intervals[:,j,i].tolist() for i,k in enumerate(METRICS)}
        result[m] = entry
    return dict(budgets=budgets, rows=len(unit), clusters=len(ids), methods=result)


def sign_flip(x):
    """Monte Carlo paired randomization reference under joint sign symmetry."""
    observed = abs(x.sum())
    rng = np.random.default_rng(SEED+1)
    n = 0
    for off in range(0, FLIPS, 1024):
        signs = 2*rng.integers(0,2,(min(FLIPS-off,1024),len(x)),dtype=np.int8)-1
        n += int((abs(signs @ x) >= observed-1e-12).sum())
    return (n+1)/(FLIPS+1)


def holm(raw):
    ranked = sorted(raw,key=raw.get)
    out = {}
    high = 0.
    for i,key in enumerate(ranked):
        high = min(1.,max(high,(len(raw)-i)*raw[key]))
        out[key] = high
    return out


def compare(valid, audit):
    contrasts = {}
    names = list(METHODS)
    si = METRICS.index("interval_score")
    for code, base, budgets, threshold in FAMILY:
        ids, strata, cube = panel(valid,budgets)
        a,b = names.index(base),names.index(TARGET)
        diff = cube[:,a] - cube[:,b]
        x = diff[:,si]
        reps = draws(strata) @ diff
        bounds = np.quantile(reps,[.025,.975],axis=0)
        gaps = {k:dict(mean=float(v), percentile95=bounds[:,j].tolist())
                for j,(k,v) in enumerate(zip(METRICS,diff.mean(axis=0)))}
        z = cube[:,b].mean(axis=0)
        h = {k:float(z[METRICS.index(k)]) for k in ("usable_coverage","wrong","failed")}
        any_failure = int((cube[:,[a,b],METRICS.index("failed")]>0).any(axis=1).sum())
        gate = (h["usable_coverage"] >= .90 and h["wrong"] <= .05 and any_failure == 0
                and audit["disagreement"][base] == audit["disagreement"][TARGET] == 0)
        sd = float(x.std(ddof=1))
        contrasts[code] = dict(comparator=base, budgets=budgets, clusters=len(x), gain=gaps,
                               practical=threshold, p_flip=sign_flip(x), target=h,
                               win_tie_loss=[int((x>1e-12).sum()), int((abs(x)<=1e-12).sum()),
                                             int((x< -1e-12).sum())],
                               paired_d=float(x.mean()/sd) if sd else None,
                               gate=gate, failed_clusters=any_failure)
    adj = holm({k:v["p_flip"] for k,v in contrasts.items()})
    for k,x in contrasts.items():
        x["holm"] = adj[k]
        g = x["gain"]["interval_score"]
        x["passed"] = (x["gate"] and adj[k] <= .05 and g["mean"] >= x["practical"]
                       and g["percentile95"][0] > 0)
    return contrasts


def timing_stats(duration):
    out = {}
    for m,d in duration.items():
        v = np.asarray(d)/1.e6
        out[m] = dict(n=len(v), mean_ms=float(v.mean()), median_ms=float(np.median(v)),
                      max_ms=float(v.max()), p95_ms=float(np.quantile(v,.95)), sum_s=float(v.sum()/1000))
    return out


def analyze(rows, split):
    audit = verify(rows,split)
    reports = {}
    for key,flag in (("valid",True),("stress",False)):
        sub = [r for r in rows if r["valid"] == flag]
        if not sub:
            raise ValueError("no %s records"%key)
        reports[key] = {str(q):summary(sub,[q]) for q in Q}
        reports[key]["pooled"] = summary(sub,Q)
    scenarios = {}
    for s in sorted({r["scene"] for r in rows}):
        sub = [r for r in rows if r["scene"] == s]
        scenarios[s] = {str(q):summary(sub,[q],bootstrap=False) for q in Q}
    tests = compare([r for r in rows if r["valid"]],audit)
    return dict(split=split, predictions=digest(rows), audit=audit, reports=reports,
                contrasts=tests, scenarios=scenarios,
                all_seven=all(x["passed"] for x in tests.values()))


def rescore(folder, publish=False):
    started, complete, rows, duration = (read(folder/(k+".json")) for k in
                                        ("started","completed","predictions","timings"))
    if not (complete["started"] == digest(started) and complete["predictions"] == digest(rows)
            and complete["timings"] == digest(duration) and complete["rows"] == len(rows)
            and set(duration)==set(METHODS) and all(len(d)==len(rows) for d in duration.values())):
        raise ValueError("broken audit chain")
    if started["split"] == "test" and started["lock"] != digest(identity()):
        raise ValueError("restore the frozen analysis before scoring")
    result = analyze(rows,started["split"])
    times = timing_stats(duration)
    for name, item in (("analysis.json",result), ("runtime.json",times)):
        path = folder/name
        if path.exists():
            if digest(read(path)) != digest(item):
                raise ValueError("rescoring mismatch in " + name)
        elif publish:
            save(path,item)
        else:
            raise FileNotFoundError(path)
    print("analysis digest", digest(result), result["audit"])
    for key,z in result["contrasts"].items():
        print(key,z["comparator"],z["gain"]["interval_score"],z["holm"],z["passed"])


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["lock","dev","test","score","check"])
    p.add_argument("--folder",type=Path)
    p.add_argument("--hash")
    p.add_argument("--receipt")
    a = p.parse_args()
    if a.action == "lock":
        manifest = identity()
        if a.folder:
            save(a.folder/"registration.json",manifest)
        print(digest(manifest))
        return
    if not a.folder:
        p.error("--folder is required")
    if a.action in ("dev","test"):
        start(a.folder,a.action,a.hash,a.receipt)
    rescore(a.folder,publish=a.action!="check")


if __name__ == "__main__":
    cli()
