"""Recalculate the R24 post hoc audit. Use --run PATH for full trace verification."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import fmean
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from experiments.consent_lit.ledger import LOGGERS
from experiments.consent_post.frozen import Frozen, SUMMARY
from experiments.consent_post.mechanisms import expiry, worlds
from experiments.consent_post.replay import STEPS, table

PAIRED = HERE / "paired.json"
SAVED = HERE / "analysis.json"
REPS = 5000


def observations(record):
    base = record["product0"]
    contrasts = {arm: record[arm]-base for arm in ("zero_greedy", "joint")}
    for key, arm in zip(("P1", "P2", "P3"), ("hard0", "zero", "r24x_ids"), strict=True):
        r = record[arm]
        contrasts[key] = r["action"]-base
        contrasts[key+"_immediate"] = r["action"]-r["own"]
        contrasts[key+"_common"] = r["own"]-r["candidate"]
        contrasts[key+"_history"] = r["candidate"]-base
        assert abs(contrasts[key] - sum(contrasts[key+"_"+term]
                   for term in ("immediate", "common", "history"))) < 1e-12
    for key, arm in zip(("P4", "P5"), LOGGERS, strict=True):
        r = record[arm]
        contrasts[key] = r["intercept"]-r["candidate"]
    for label in ("both", *LOGGERS):
        roles = LOGGERS if label == "both" else [label]
        values = {s: fmean(record[arm][s] for arm in roles) for s in (*STEPS, "candidate")}
        for name, value in values.items():
            contrasts[label+"_"+name] = value
        for prior, after in (*zip(STEPS, STEPS[1:]), ("hard", "candidate")):
            contrasts[label+"_gain_"+after] = values[prior]-values[after]
    return contrasts


def interval(x, strata):
    rng = Random(24007)
    draws = []
    for _ in range(REPS):
        draws.append(fmean(x[i] for g in strata for i in rng.choices(g, k=len(g))))
    draws.sort()
    return [draws[REPS//40-1], draws[REPS*39//40-1]]


def calculate(people):
    report = {}
    rows = [dict(scene=p["scene"], channel=p["channel"], stats=observations(p))
            for _, p in sorted(people.items())]
    assert len(rows) == 240
    scenes = sorted({r["scene"] for r in rows})
    assert all(sum(r["scene"] == s for r in rows) == 24 for s in scenes)
    cuts = {"all": rows, **{c: [r for r in rows if r["channel"] == c]
                            for c in ("clear", "delayed", "select", "shadow")},
            **{s: [r for r in rows if r["scene"] == s] for s in scenes}}
    for name, group in cuts.items():
        buckets = defaultdict(list)
        for i, row in enumerate(group):
            buckets[row["scene"]].append(i)
        output = {}
        for key in rows[0]["stats"]:
            x = [r["stats"][key] for r in group]
            result = dict(mean=fmean(x))
            if key in ("P1", "P2", "P3", "P4", "P5", "zero_greedy", "joint") or "_gain_" in key:
                result.update(positive=sum(v>1e-12 for v in x), negative=sum(v < -1e-12 for v in x))
            if name not in scenes and (key.startswith("P") or key in ("zero_greedy", "joint")
                                       or key.startswith("both_gain_")):
                result["paired_percentile_95"] = (interval(x, list(buckets.values())) if min(x)!=max(x)
                                                  else [min(x), max(x)])
            output[key] = result
        report[name] = dict(n=len(group), stats=output)
    omitted = {s: {k: fmean(r["stats"][k] for r in rows if r["scene"] != s)
                  for k in ("P1", "P2", "P3", "P4", "P5")} for s in scenes}
    return dict(groups=report, leave_one_scene_out=omitted)


def stamps():
    names = [HERE / s for s in ("check.py", "replay.py", "mechanisms.py", "frozen.py", "PLAN.md", "paired.json")]
    names.extend(ROOT / s for s in ("experiments/consent_lit/score_filter.py", "experiments/consent_lit/ledger.py",
                                     "experiments/consent_world/api.py"))
    return {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in names}


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, help="directory containing all 126 released jobs and summary.json")
    cli.add_argument("--create", action="store_true")
    args = cli.parse_args()
    if args.create and (not args.run or SAVED.exists()):
        cli.error("Creating a record requires the original logs and a fresh output")
    original = json.loads(PAIRED.read_bytes())
    if args.run:
        db = Frozen(args.run)
        db.materialize()
        current = table(db)
        assert current == original["people"] and dict(db.verified) == original["verified"]
        results, examples = worlds(db)
        sensitivity = {k: expiry(db, k) for k in ("test", "null")}
        extra = dict(worlds=results, examples=examples, sensitivity=sensitivity)
    else:
        extra = json.loads(SAVED.read_bytes())["from_run"]
    post = calculate(original["people"])
    checked = dict(scope="R24 descriptive post-release analysis", source=stamps(), summary=SUMMARY,
                   verified=original["verified"], post=post, from_run=extra)
    if args.run:
        for k in ("P1", "P2", "P3", "P4", "P5"):
            assert abs(post["groups"]["all"]["stats"][k]["mean"] - db.summary["primary"][k]["mean"]) < 1e-12
    if args.create:
        with SAVED.open("x", encoding="utf8", newline="\n") as f:
            json.dump(checked, f, sort_keys=True, allow_nan=False, separators=(",", ":"))
            f.write("\n")
    assert checked == json.loads(SAVED.read_bytes())
    print("Reproduced paired contrasts and bootstrap intervals.")
    print("Verified archive, worlds, audit hashes and examples." if args.run else
          "No archive provided. World and example fields loaded, not independently verified.")


if __name__ == "__main__":
    main()
