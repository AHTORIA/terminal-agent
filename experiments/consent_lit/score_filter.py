"""R24 synthetic dev evaluation only. Check saved outputs by default.

python -I -B -S experiments/consent_lit/score_filter.py
"""
from __future__ import annotations

from argparse import ArgumentParser
from dataclasses import asdict
from functools import partial
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from random import Random
from statistics import fmean
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SAVED = ROOT / "results/r24-dev/filter.json"
sys.path.insert(0, str(ROOT))
from experiments.consent import decision
from experiments.consent_controls import policy as controls
from experiments.consent_lit import coupled
from experiments.consent_world.api import run

BASE = {"ridge": decision.Spec(), "zero": decision.Spec(intercept=None),
        "ridge_greedy": decision.Spec(strategy="greedy")}
LOGGERS = ("r24x_coin", "r24x_ids")
CONTROLS = ("r24x_ids", "r24x_request", "r24x_window")
MECHANISMS = ("joint", "hard", "product")
MODELS = {method + "_" + strategy: coupled.Model(method, strategy)
          for method in MECHANISMS for strategy in ("greedy", "ids", "coin")}
SENSITIVITY = {"joint_slow": coupled.Model(hazard=1/128),
               "joint_fast": coupled.Model(hazard=1/8),
               "joint_no_base": coupled.Model(beta=0.)}
ARMS = {**MODELS, **SENSITIVITY}
SEED = 2026


def files():
    paths = [Path(__file__), HERE / "COUPLED_DEV.md", HERE / "coupled.py", HERE / "test_coupled.py",
             HERE.parent / "consent/FILTER.md", HERE.parent / "consent/decision.py",
             HERE.parent / "consent_world/PROTOCOL.md", HERE.parent / "consent_world/api.py",
             HERE.parent / "consent_controls/policy.py",
             ROOT / "examples/emotional-companion/core/source_flow.py"]
    return {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in paths}


def digest(x):
    return sha256(json.dumps(x, ensure_ascii=True, sort_keys=True, allow_nan=False,
                             separators=(",", ":")).encode()).hexdigest()


class Remember(controls.Filter):
    """Observe the independent policy's belief before allocation without modifying it."""
    def revise(self, view, tally):
        self.last_belief = super().revise(view, tally)
        return self.last_belief


class Control:
    def __init__(self, name):
        self.model = controls.FACTORIES[name]()
        if self.model.model is not None:
            self.model.model = Remember(self.model.setting)

    def __call__(self, view):
        move = self.model(view)
        if len(view.allowed) == 1 or not move.explore:
            self.greedy = int(move.p_ask)
            return move
        c = view.context
        if self.model.model is None:
            observations = ((view.history[k], int(z > 0)) for k, z in self.model.tally.items()
                            if z and view.history[k].context == c)
            gap, _, _ = controls.estimate(self.model.kind, observations, view.day, self.model.setting)
        else:
            b = self.model.model.last_belief
            if self.model.kind == "request":
                b = controls.cue_adjust(b, view.history, c, view.day)
            a, b = controls.regrets(b)
            gap = a - b
        self.greedy = int(gap > controls.EPS)
        return move


def build(name):
    if name in BASE:
        return decision.Policy(BASE[name])
    if name in ARMS:
        return coupled.Policy(ARMS[name])
    if name in CONTROLS:
        return Control(name)
    raise ValueError("Unknown arm")


def packed(values):
    return format(sum(int(x) << i for i, x in enumerate(values)), "x")


def person(user, outputs, shadow):
    if len(outputs) != len(user.days):
        raise ValueError("Incomplete trajectory")
    free = []
    for day, record in zip(user.days, outputs, strict=True):
        m = day.move
        choice, greedy = record[:2]
        if m.action not in m.allowed or m.explore and (not m.can_randomize or not m.remaining):
            raise ValueError("Illegal move")
        if not shadow and tuple(choice) != (m.p_ask, m.explore, m.claim):
            raise ValueError("Action ledger mismatch")
        if len(m.allowed) == 1:
            if choice != (m.allowed[0], False, None):
                raise ValueError("Missed constraint")
        else:
            if greedy not in (0, 1):
                raise ValueError("Invalid prediction")
            free.append((day, choice, greedy))

    def loss(d, p):
        return max(d.u0, d.u1) - d.u1 * p - d.u0 * (1 - p)

    def avg(f):
        return fmean(f(d, choice, g) for d, choice, g in free)

    def count(f):
        return sum(f(d, choice, g) for d, choice, g in free)

    # In shadow mode no logged actions, claims or trials are ascribed to
    # the candidate. Its predicted action under the logger is scored instead.
    record = dict(greedy=avg(lambda d, _, g: loss(d, g)),
                  bits=packed(g for _, _, g in free),
                  proposed=digest(outputs),
                  peak=max(r[2] for r in outputs))
    if not shadow:
        record.update(loss=avg(lambda d, ch, _: loss(d, ch.p_ask)),
                      realized_u=avg(lambda d, *_: (d.u0, d.u1)[d.move.action]),
                      realized_y=avg(lambda d, *_: (d.y0, d.y1)[d.move.action]),
                      trials=count(lambda d, *_: d.move.explore),
                      claims=count(lambda _, ch, __: ch.claim is not None),
                      wrong=count(lambda d, ch, _: ch.claim is not None and ch.claim != d.truth),
                      after_budget_wrong=count(lambda d, ch, _: ch.claim is not None
                                               and ch.claim != d.truth and not d.move.remaining))
    return record


def summarize(people, meta, shadow):
    def cut(rows):
        if not rows:
            return None
        out = dict(n=len(rows), greedy=fmean(r["greedy"] for r in rows),
                   peak=max(r["peak"] for r in rows))
        if not shadow:
            for k in ("loss", "realized_u", "realized_y", "trials"):
                out[k] = fmean(r[k] for r in rows)
            for k in ("claims", "wrong", "after_budget_wrong"):
                out[k] = sum(r[k] for r in rows)
                out[k + "_users"] = sum(r[k] > 0 for r in rows)
        return out

    check = dict(all=lambda _: True, clean=lambda x: x["clean"],
                 other=lambda x: not x["clean"], target=lambda x: x["target"],
                 no_direction=lambda x: not x["target"])
    return {k: cut([r for r, u in zip(people, meta, strict=True) if take(u)])
            for k, take in check.items()}


def study(name, logger, seed=SEED):
    ledgers = []
    wall = 0.
    def factory():
        learner = build(name)
        independent = controls.FACTORIES[logger]() if logger else None
        rows = []
        ledgers.append(rows)
        def policy(view):
            nonlocal wall
            start = perf_counter()
            choice = learner(view)
            wall += perf_counter() - start
            graph = getattr(learner, "audit", getattr(learner, "flow", None))
            rows.append((choice, learner.greedy, graph.peak if graph is not None else 0))
            return independent(view) if independent else choice
        return policy

    users = run("dev", factory, random_seed=seed)
    if len(users) != 64 or any(len(u.days) != 128 for u in users):
        raise ValueError("Incorrect split")
    meta, people = [], []
    for u, ledger in zip(users, ledgers, strict=True):
        free = [d for d in u.days if len(d.move.allowed) == 2]
        meta.append(dict(uid=u.uid, clean=u.clean, target=any(d.truth is not None for d in free),
                         free=len(free), truth=packed(d.truth == 1 for d in free),
                         nonnull=packed(d.truth is not None for d in free),
                         inputs=digest([(d.move.day, d.move.context, d.move.allowed, d.move.request,
                                         d.move.refusal, d.y0, d.y1, d.u0, d.u1, d.offer) for d in u.days])))
        people.append(person(u, ledger, bool(logger)))
    if sum(x["free"] for x in meta) != 5626:
        raise ValueError("Incorrect free day count")
    movement = digest([[(d.move, d.arrivals) for d in u.days] for u in users])
    report = dict(people=people, history=movement, summary=summarize(people, meta, bool(logger)))
    return meta, report, wall


def compare(rows, name, control, meta, key):
    left, right = rows[name]["people"], rows[control]["people"]
    delta = [r[key] - l[key] for l, r in zip(left, right, strict=True)]
    rng = Random(2402)
    distribution = sorted(fmean(rng.choices(delta, k=len(delta))) for _ in range(10000))
    out = dict(advantage=fmean(delta), paired_percentile_95=[distribution[249], distribution[9749]],
               better=sum(x > 1e-12 for x in delta), worse=sum(x < -1e-12 for x in delta))
    if key == "greedy":
        flips = wins = ties = clean = 0
        for a, b, u in zip(left, right, meta, strict=True):
            diff = int(a["bits"], 16) ^ int(b["bits"], 16)
            wins += (diff & (int(b["bits"], 16) ^ int(u["truth"], 16))
                     & int(u["nonnull"], 16)).bit_count()
            flips += diff.bit_count()
            clean += u["clean"] * diff.bit_count()
            ties += (diff & ~int(u["nonnull"], 16)).bit_count()
        out.update(changed=flips, changed_clean=clean, correct_changes=wins,
                   incorrect_changes=flips - wins - ties, null_changes=ties)
    return out


def analyze():
    stamps = files()
    common = None
    results, costs = {}, {}
    for logger in (*LOGGERS, None):
        tag = logger or "closed"
        rows, costs[tag] = {}, {}
        arms = (["joint_greedy", "hard_greedy", "product_greedy", *SENSITIVITY,
                 "ridge", "zero", *CONTROLS] if logger else [*MODELS, *BASE, *CONTROLS])
        key = "greedy" if logger else "loss"
        for arm in arms:
            cohort, row, elapsed = study(arm, logger)
            if common is None:
                common = cohort
            if common != cohort:
                raise ValueError("Potential worlds changed across methods")
            rows[arm] = row
            costs[tag][arm] = elapsed
            print(tag, arm, "%.8f" % row["summary"]["all"][key], "%.2fs" % elapsed, flush=True)
        if logger:
            if len({r["history"] for r in rows.values()}) != 1:
                raise ValueError("Unequal history for shadow methods")
            expected = {"ridge": (.07380842755847314, .07305089485373234)[LOGGERS.index(logger)]}
            contrasts = {c: compare(rows, "joint_greedy", c, common, key)
                         for c in ("hard_greedy", "product_greedy", "ridge", "zero", "r24x_ids")}
            if any(contrasts[c]["changed_clean"] for c in ("hard_greedy", "product_greedy")):
                raise ValueError("Unambiguous feedback should give identical decisions")
        else:
            expected = dict(ridge=.07032353165893444, zero=.0679333216715384,
                            ridge_greedy=.06863129259685881)
            contrasts = {strategy: {c: compare(rows, "joint_" + strategy, c, common, key)
                                    for c in ("hard_" + strategy, "product_" + strategy, "ridge",
                                              "r24x_ids", "r24x_request", "r24x_window", "zero")}
                         for strategy in ("greedy", "ids", "coin")}
        for arm, old in expected.items():
            if not isclose(rows[arm]["summary"]["all"][key], old, abs_tol=1e-12, rel_tol=0.):
                raise ValueError("First-round anchor failed")
        results[tag] = dict(metric=key, rows=rows, joint_vs=contrasts)
    primary = [results[logger]["joint_vs"][c]["advantage"] for logger in LOGGERS
               for c in ("hard_greedy", "product_greedy", "ridge")]
    if stamps != files():
        raise RuntimeError("Source changed while running")
    return dict(scope="R24 synthetic dev only", seed=SEED, source=stamps, people=common,
                settings={name: asdict(spec) for name, spec in {**BASE, **ARMS}.items()},
                analyses=results, primary=dict(all_positive=min(primary) > 0,
                                              all_at_least_002=min(primary) >= .002),
                callback_seconds=costs)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--create", action="store_true")
    cli.add_argument("--path", type=Path, default=SAVED)
    args = cli.parse_args()
    if args.create == args.path.exists():
        cli.error("Use --create only with an unused path. Verification requires an existing record.")
    got = analyze()
    if args.create:
        args.path.parent.mkdir(exist_ok=True, parents=True)
        with args.path.open("x", encoding="utf8", newline="\n") as f:
            json.dump(got, f, sort_keys=True, allow_nan=False, separators=(",", ":"))
            f.write("\n")
    saved = json.loads(args.path.read_text(encoding="utf8"))
    for obj in (saved, got):
        times = obj.pop("callback_seconds")
        if set(times) != set(obj["analyses"]):
            raise ValueError("Missing timings")
        for tag, rows in times.items():
            if set(rows) != set(obj["analyses"][tag]["rows"]) or not all(t > 0 for t in rows.values()):
                raise ValueError("Invalid timings")
    if saved != got:
        raise ValueError("Failed to reproduce saved experiment")
    print("R24 development results verified", got["primary"])


if __name__ == "__main__":
    main()
