"""Third synthetic-dev experiment. Same 64 people, repeated action assignments."""
from __future__ import annotations

from argparse import ArgumentParser
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import fmean
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from experiments.consent_lit import coupled
from experiments.consent_lit import score_filter as sf
from experiments.consent import decision
from experiments.consent_world.api import run

SEEDS = (31415, 27182, 16180, 14142, 17320)
MODELS = {key + suffix: coupled.Model(method=key, beta=b)
          for key in sf.MECHANISMS for suffix, b in (("", .25), ("0", 0.))}
GREEDY = ("joint0", "product0", "hard0", "zero_greedy", "ridge_greedy")
RANDOM = ("r24x_ids", "r24x_request", "zero")
LOGGED = (*MODELS, "r24x_ids", "zero")
SAVED = sf.ROOT / "results/r24-dev/no_base.json"


def sources():
    return {**sf.files(), **{p.relative_to(sf.ROOT).as_posix():
            sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in (Path(__file__), HERE / "NO_BASE_DEV.md")}}


def details():
    """Two independent sign priors and one exclusive ambiguous positive vote."""
    m, n, g = Fraction(-4, 25), Fraction(4, 5), Fraction(7, 20)
    def posterior(w):
        z = 1 + g * (w * m + (1 - w) * n)
        joint = (m + g * w + (1 - w) * g * m * n) / z
        separate = (m + w * g) / (1 + m * w * g)
        exact = -g * g * w * (1 - w) * (1 - m * m) * n / (z * (1 + m * w * g))
        assert joint - separate == exact
        return joint, separate
    first, second = posterior(Fraction(1, 2))
    correct, _ = posterior(Fraction(9, 10))
    assert first < 0 < second and correct > 0
    return dict(prior_m=str(m), prior_n=str(n), gamma=str(g), equal_joint=str(first),
                equal_product=str(second), alternative_joint=str(correct))


def make(name):
    if name in MODELS:
        return coupled.Policy(MODELS[name])
    if name == "zero_greedy":
        return decision.Policy(decision.Spec(strategy="greedy", intercept=None))
    return sf.build(name)


def gather(logger, arms, seed):
    """Run each logger exactly once and score multiple shadow forecasts in parallel.

    Only one CPU thread is used. 'Parallel' means same unmodified public view.
    """
    ledger = []
    def factory():
        source = sf.controls.FACTORIES[logger]() if logger else None
        learners = {n: make(n) for n in arms}
        data = {n: [] for n in arms}
        ledger.append(data)
        def policy(view):
            for n, learner in learners.items():
                choice = learner(view)
                gap = (learner.spec.gamma * learner.moments[2 << view.context]
                       if n in MODELS else None)
                data[n].append((learner.greedy, gap))
            return source(view) if source else choice
        return policy

    if not logger and len(arms) != 1:
        raise ValueError("Only one actor in closed loop")
    users = run("dev", factory, random_seed=seed)
    if len(users) != 64 or any(len(u.days) != 128 for u in users):
        raise ValueError("Unexpected split")
    inputs = [(u.uid, u.clean, [(x.y0, x.y1, x.u0, x.u1, x.move.context, x.move.allowed,
                                 x.move.request, x.move.refusal, x.offer) for x in u.days]) for u in users]
    history = sf.digest([[(x.move, x.arrivals) for x in u.days] for u in users])
    summaries = {}
    for arm in arms:
        people = []
        for u, forecasts in zip(users, ledger, strict=True):
            free = [(d, g, gap) for d, (g, gap) in zip(u.days, forecasts[arm], strict=True)
                    if len(d.move.allowed) == 2]
            loss = fmean(max(d.u0, d.u1) - d.u1 * p - d.u0 * (1-p)
                         for d, g, _ in free for p in [(g if logger else d.move.p_ask)])
            record = [loss, sf.packed(g for _, g, _ in free)]
            if logger:
                record.extend([sum(d.truth is not None and d.truth != g for d, g, _ in free),
                               fmean((q - (d.u1 - d.u0))**2 for d, _, q in free)
                               if arm in MODELS else None])
            else:
                trials = sum(d.move.explore for d in u.days)
                if trials > 24 or trials and arm in GREEDY:
                    raise ValueError("Randomization budget mismatch")
                record.extend([trials, sum(d.move.claim is not None for d in u.days),
                               sum(d.move.claim is not None and d.move.claim != d.truth for d in u.days)])
            people.append(record)
        if sum(len([d for d in u.days if len(d.move.allowed) == 2]) for u in users) != 5626:
            raise ValueError("Incorrect free day count")
        summaries[arm] = dict(loss=fmean(x[0] for x in people), records=people,
                              history=history, proposals=sf.digest([r[arm] for r in ledger]))
    return sf.digest(inputs), [u.uid for u in users], summaries


def paired(lhs, rhs):
    delta = [b-a for a, b in zip(lhs, rhs, strict=True)]
    rng = Random(2403)
    values = sorted(fmean(rng.choices(delta, k=len(delta))) for _ in range(10000))
    return dict(advantage=fmean(delta), percentile_95=[values[249], values[9749]],
                better=sum(x > 1e-12 for x in delta), worse=sum(x < -1e-12 for x in delta))


def summarize(arms, logged):
    avg = {}
    for arm, runs in arms.items():
        people = [fmean(r["records"][i][0] for r in runs) for i in range(64)]
        avg[arm] = dict(loss=fmean(people), by_user=people)
        if logged:
            avg[arm]["mean_errors_per_run"] = fmean(sum(x[2] for x in r["records"]) for r in runs)
            if arm in MODELS:
                avg[arm]["gap_mse"] = fmean(x[3] for r in runs for x in r["records"])
        else:
            for col, metric in enumerate(("trials", "claims", "wrong"), 2):
                avg[arm][metric] = fmean(x[col] for r in runs for x in r["records"])
    if logged:
        pairs = [(m + "0", m) for m in sf.MECHANISMS] + [("joint0", "product0")]
    else:
        pairs = [("joint0", m) for m in arms if m != "joint0"]
    comparisons = {}
    for a, b in pairs:
        case = paired(avg[a]["by_user"], avg[b]["by_user"])
        if logged:
            case["seeds_better"] = sum(x["loss"] < y["loss"] for x, y in
                                       zip(arms[a], arms[b], strict=True))
        comparisons[a + "_vs_" + b] = case
    return dict(arms=avg, contrasts=comparisons)


def experiment():
    src = sources()
    elapsed = {}
    table = {}
    summaries = {}
    check = set()
    for logger in (*sf.LOGGERS, None):
        name = logger or "closed"
        elapsed[name] = []
        rows = {n: [] for n in (LOGGED if logger else GREEDY + RANDOM)}
        table[name] = rows
        runs = ([(LOGGED, seed) for seed in SEEDS] if logger else
                [((n,), seed) for n in rows for seed in (SEEDS[:1] if n in GREEDY else SEEDS)])
        for arms, seed in runs:
            start = perf_counter()
            world, ids, reports = gather(logger, arms, seed)
            elapsed[name].append(perf_counter() - start)
            check.add(world)
            for arm, item in reports.items():
                rows[arm].append(dict(seed=seed, **item))
            print(name, seed, {arm: round(r["loss"], 6) for arm, r in reports.items()}, flush=True)
        summaries[name] = summarize(rows, bool(logger))
    if len(check) != 1 or sources() != src:
        raise RuntimeError("World or source drift")
    criteria = {}
    for contrast in summaries[sf.LOGGERS[0]]["contrasts"]:
        items = [summaries[name]["contrasts"][contrast] for name in sf.LOGGERS]
        criteria[contrast] = dict(stable=all(x["advantage"] > 0 and x["seeds_better"] >= 4 for x in items),
                                  practical=all(x["advantage"] >= .002 for x in items))
    criteria["closed"] = all(c["advantage"] > 0 for c in summaries["closed"]["contrasts"].values())
    return dict(scope="R24 development only, same people, alternative assignment seeds",
                source=src, world=check.pop(), uids=ids, seeds=list(SEEDS), seconds=elapsed,
                rows=table, summary=summaries, criteria=criteria, algebra=details(),
                fields={"logged": ["loss", "greedy_hex", "direction_errors", "gap_mse"],
                        "closed": ["loss", "greedy_hex", "trials", "claims", "wrong"]})


def main():
    if not __debug__:
        raise RuntimeError("Checks require enabled assertions")
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--create", action="store_true")
    args = parser.parse_args()
    if args.create == SAVED.exists():
        parser.error("Use --create only for a new record")
    output = experiment()
    if args.create:
        SAVED.parent.mkdir(exist_ok=True, parents=True)
        with SAVED.open("x", encoding="utf8", newline="\n") as f:
            json.dump(output, f, sort_keys=True, allow_nan=False, separators=(",", ":"))
            f.write("\n")
    saved = json.loads(SAVED.read_text(encoding="utf8"))
    for obj in (saved, output):
        times = obj.pop("seconds")
        if any(len(times[k]) != (20 if k == "closed" else 5) or min(times[k]) <= 0
               for k in (*sf.LOGGERS, "closed")):
            raise ValueError("Inconsistent timing ledger")
    if output != saved:
        raise ValueError("Verification failed")
    print("Verified third-round experiment", output["criteria"])


if __name__ == "__main__":
    main()
