"""R16 prospective synthetic replay. Forecast two decisions before each day."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np

from players import ROOT, predict, THRESHOLDS
import world

HERE = Path(__file__).resolve().parent
EXTERNAL = HERE.parent / "feedback_external"
MAIN = ("joint_delete", "joint", "joint_repair")
RATIOS = {
    "match": ("correct", "cases"),
    "harm": ("harmful", "eligible"),
    "harm_per_day": ("harmful", "eligible_edits"),
    "precision": ("helpful", "changed"),
    "edit_rate": ("changed", "eligible_edits"),
    "retention": ("retained", "absence"),
    "delay": ("wait", "shifts"),
    "persist_error": ("stuck", "shifts"),
    "disagree": ("diff_ok", "diff_total"),
}


def dumps(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(obj):
    return sha256(dumps(obj).encode()).hexdigest()


def sha(file):
    return sha256(file.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def sources():
    files = [ROOT/"examples/emotional-companion/core/credit.py", EXTERNAL/"stream.py"]
    files += sorted((HERE.parent/"procedure_b5").rglob("*.py"))
    files += sorted(HERE.glob("*.py"))
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in files}


def save(path, obj):
    body = (dumps(obj) + "\n").encode()
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        if path.read_bytes() != body:
            raise ValueError(f"Different result exists at {path}")
        return
    with path.open("xb") as f:
        f.write(body)


def eligible(days):
    mask = []
    truth = [v for _, _, v in days]
    for t in range(len(days)):
        for c in (0, 1):
            # Stable target after four full days with no observed moves of
            # this context. Report this slice independent of model behavior.
            absent = t >= 4 and all(
                truth[i][c] == truth[t][c] and all(other != c for other, _ in days[i][0])
                for i in range(t - 4, t))
            # Require an observable fixed seven-day window. No credit for
            # changes in the last six days or censored by a second change.
            shift = (0 < t <= len(days) - 7 and truth[t - 1][c] != truth[t][c]
                     and all(truth[t + i][c] == truth[t][c] for i in range(7)))
            mask.append((t, c, truth[t][c], absent, shift, truth[t][0] != truth[t][1]))
    return mask


def counts(mask, predictions):
    if len(predictions) * 2 != len(mask):
        raise ValueError("Missing decisions")
    out = dict.fromkeys("correct cases harmful eligible eligible_edits helpful changed retained "
                        "absence wait shifts stuck diff_ok diff_total".split(), 0)
    for t, c, truth, absent, shift, diff in mask:
        val = predictions[t][c]
        if type(val) is not int or val not in (0, 1):
            raise ValueError("Invalid action")
        ok = val == truth
        out["cases"] += 1
        out["correct"] += ok
        if t:
            old = predictions[t-1][c]
            out["eligible_edits"] += 1
            out["eligible"] += old == truth
            out["changed"] += old != val
            out["harmful"] += old == truth and not ok
            out["helpful"] += old != truth and ok
        if absent:
            out["absence"] += 1
            out["retained"] += ok
        if shift:
            wait = next((i for i in range(7) if predictions[t+i][c] == truth), 7)
            out["wait"] += wait
            out["stuck"] += wait == 7
            out["shifts"] += 1
        if diff:
            out["diff_total"] += 1
            out["diff_ok"] += ok
    if out["harmful"] + out["helpful"] != out["changed"]:
        raise ValueError("Binary edit accounting failed")
    return out


def aggregate(rows):
    totals = Counter()
    for row in rows:
        totals.update(row)
    result = {key: round(totals[n]/totals[d], 7) if totals[d] else None
              for key, (n, d) in RATIOS.items()}
    return dict(**result, counts=dict(totals))


def contrast(a, b, *, seed=1729, draws=10000):
    """Paired whole-user percentile intervals with two-sided sign permutations."""
    rng = np.random.default_rng(seed)
    k = len(a)
    if not k or k != len(b):
        raise ValueError("Unequal populations")
    idx = rng.integers(0, k, (draws, k), dtype=np.int32)
    negate = 2*rng.integers(0, 2, (draws, k), dtype=np.int8)-1
    report = {}
    for key, (n, d) in RATIOS.items():
        nums = np.asarray([(u[n], v[n]) for u, v in zip(a, b)])
        dens = np.asarray([(u[d], v[d]) for u, v in zip(a, b)])
        if not np.all(dens.sum(axis=0)):
            report[key] = None
            continue
        value = nums.sum(axis=0) / dens.sum(axis=0)
        # Sample each person once per bootstrap position, retaining all of their days.
        def vector(matrix):
            return np.column_stack([matrix[:, i][idx].sum(axis=1) for i in (0, 1)])
        sd = vector(dens)
        valid = (sd > 0).all(axis=1)
        draws_ok = vector(nums)[valid] / sd[valid]
        ci = np.quantile(draws_ok[:, 0] - draws_ok[:, 1], [.025, .975])
        diff = value[0] - value[1]
        # A common denominator permits an exact statistic under random swaps.
        p = None
        if np.array_equal(dens[:, 0], dens[:, 1]):
            dv = nums[:, 0] - nums[:, 1]
            perm = (negate * dv).sum(axis=1)
            p = round((1 + int((abs(perm) >= abs(dv.sum())).sum())) / (draws + 1), 7)
        report[key] = dict(delta=round(float(diff), 7), ci=[round(float(z), 7) for z in ci],
                           missing=draws-len(draws_ok), permutation_p=p)
    return report


def pairs(match, competitor):
    return tuple(dict.fromkeys([
        ("joint", "latest"), ("joint", "independent"), ("joint", "separate"), ("joint", "global"),
        ("joint", "hint"), ("joint_delete", "joint"), ("joint_delete", match),
        ("joint_delete", competitor), ("joint_repair", "joint_delete"),
        ("joint_cue", "joint_day"), ("joint_delete", "independent_delete")]))


def experiment(users, out, *, name, select=None, thresholds=THRESHOLDS, comparisons=True,
               algorithm=predict):
    grouped = defaultdict(lambda: defaultdict(list))
    all_rows = defaultdict(list)
    times = []
    ids = set()
    for index, (actor, kind, days) in enumerate(users):
        if actor in ids:
            raise ValueError("Duplicate actor")
        ids.add(actor)
        observed = tuple((m, c) for m, c, _ in days)
        started = perf_counter()
        # No hidden labels, actor ids or generator parameters cross this line.
        choices = algorithm(observed, thresholds=thresholds)
        times.append(perf_counter() - started)
        save(out/"predictions"/f"{index:04}.json", dict(idx=actor, visible_sha=digest(observed),
                                                     choices={k: "".join(str(2*x+y) for x,y in v)
                                                              for k,v in choices.items()}))
        mask = eligible(days)
        rows = {k: counts(mask, v) for k,v in choices.items()}
        save(out/"scored"/f"{index:04}.json", dict(idx=actor, kind=kind, sha=digest(days), scores=rows))
        for key, row in rows.items():
            all_rows[key].append(row)
            grouped[kind][key].append(row)
        if (index + 1) % 25 == 0:
            print("processed", index + 1, "inference seconds", round(sum(times), 2), flush=True)
    summary = {k: aggregate(v) for k,v in all_rows.items()}
    if not summary or any(len(v) != len(ids) for v in all_rows.values()):
        raise ValueError("Incomplete method")
    if select is None:
        goal = summary["joint_delete"]["counts"]["changed"]
        match = min((k for k in summary if k.startswith("point")),
                    key=lambda k: (abs(summary[k]["counts"]["changed"]-goal), k))
        external = [k for k in ("context_decay", "ema", "cusum", "inferred_I", "inferred_D",
                                "per_day", "batch4", "majority", "soft_vote", "two", "pooled")]
        competitor = max(external, key=lambda k: (summary[k]["match"], k))
        select = dict(match=match, competitor=competitor)
    tests = {}
    if comparisons:
        for a,b in pairs(**select):
            tests[f"{a}-{b}"] = contrast(all_rows[a], all_rows[b])
    by_kind = {z: {k: aggregate(v) for k,v in group.items()} for z,group in grouped.items()}
    result = dict(track=name, people=len(ids), population="synthetic logged actions, no model",
                  totals=summary, selection=select, scenarios=by_kind, comparisons=tests,
                  predictions=digest([sha(p) for p in sorted((out/"predictions").glob("*.json"))]),
                  observations=digest([sha(p) for p in sorted((out/"scored").glob("*.json"))]))
    save(out/"summary.json", result)
    print(name, len(ids), len(summary), select, "inference_s", round(sum(times), 3))
    for key in dict.fromkeys((*MAIN, *select.values(), "independent", "hint", "latest")):
        print(key, {k: summary[key][k] for k in ("match", "harm", "precision", "edit_rate", "delay")})
    return result


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--split", required=True, choices=("dev", "validation", "test", "external", "ood"))
    cli.add_argument("--freeze", type=Path)
    cli.add_argument("--release", action="store_true")
    args = cli.parse_args()
    if args.split in ("test", "ood") and (not args.release or args.freeze is None):
        cli.error("Require an independent freeze and --release before generating test")
    if args.out.resolve().is_relative_to(ROOT):
        cli.error("Keep detailed runs outside the repository")
    spec = sources()
    selection, grid = None, THRESHOLDS
    if args.freeze:
        fixed = json.loads(args.freeze.read_bytes())
        if fixed["sources"] != spec:
            raise ValueError("Source changed after freeze")
        selection = fixed["selection"]
        grid = (int(selection["match"][5:]),)
    save(args.out/"definition.json", dict(split=args.split, sources=spec, selection=selection,
                                         python=platform.python_version(), numpy=np.__version__))
    if args.split in ("external", "ood"):
        from feedback_external.stream import users
        population = users("dev" if args.split == "external" else "ood")
    else:
        population = world.users(args.split)
    experiment(population, args.out, name=args.split, select=selection, thresholds=grid,
               comparisons=args.split not in ("dev", "external"))


if __name__ == "__main__":
    main()
