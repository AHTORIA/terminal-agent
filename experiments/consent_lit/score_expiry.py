"""Exact expiry diagnostics on the R24 development history and idealized trials."""
from argparse import ArgumentParser
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SAVED = ROOT / "results/r24-dev/expiry.json"
sys.path.insert(0, str(ROOT))
from experiments.consent.decision import Exposure, Policy, Reaction, Spec
from experiments.consent_lit.expiry import Expiry
from experiments.consent_lit.prefix import Prefix
from experiments.consent_world.api import run

SETTINGS = dict(static=(0, 0), slow=(F(1, 10000), 0), medium=(F(1, 1000), 0),
                fast=(F(1, 100), 0), bias=(0, F(1, 4)))
K = F("80.000000001")


def files():
    paths = [Path(__file__), HERE / "EXPIRY_DEV.md", HERE / "expiry.py", HERE / "test_expiry.py",
             HERE / "prefix.py", HERE.parent / "consent/decision.py",
             ROOT / "examples/emotional-companion/core/source_flow.py",
             HERE.parent / "consent_world/PROTOCOL.md", HERE.parent / "consent_world/api.py"]
    return {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in paths}


def toy():
    """Closed-form check. Enumerate every sign vector independently of Expiry."""
    days = (16, 30, 60, 100)
    probs = (F(1, 2), F(4, 5), F(9, 10))
    table = {}
    for name, (v, delta) in SETTINGS.items():
        limits = {}
        counts = {}
        for day in days:
            charge = K
            limits[day] = []
            counts[day] = [0] * 13
            for i in range(12):
                charge *= 1 + F(3, 10) * min(2, delta + 2 * v * (day - i))
                limits[day].append(charge)
        for signs in product((0, 1), repeat=12):
            wealth = F(1)
            prefixes = []
            for value in signs:
                wealth *= F(8 if value else 2, 5)
                prefixes.append(wealth)
            for day in days:
                if any(a > b for a, b in zip(prefixes, limits[day])):
                    counts[day][sum(signs)] += 1
        table[name] = {}
        for day in days:
            row = {str(q): str(sum(n * q**k * (1-q)**(12-k) for k, n in enumerate(counts[day])))
                   for q in probs}
            if name == "static":
                assert all(F(row[str(q)]) == q**10 for q in probs)
            table[name][str(day)] = dict(count_by_favorable=counts[day], probabilities=row)
    return table


def simulate(strategy):
    rows, costs = [], {k: 0. for k in SETTINGS}
    def factory():
        actor = Policy(Spec(strategy=strategy))
        old = Prefix()
        learners = {k: Expiry(horizon=128, velocity=v, bias=delta, threshold=K)
                    for k, (v, delta) in SETTINGS.items()}
        log = []
        rows.append(log)

        def observe(view):
            choice = actor(view)
            direction = actor.greedy if abs(actor.margin) > 1e-12 and len(view.allowed) == 2 else None
            channels = {}
            if view.day:
                m = view.history[-1]
                x = Exposure(m.day, m.context, m.action, m.p_ask, m.can_randomize)
                events = tuple(Reaction(r.sign, r.sources, r.hint) for r in view.arrivals)
                old.advance(x, events)
                for k, learner in learners.items():
                    begin = perf_counter()
                    learner.advance(x, events)
                    costs[k] += perf_counter() - begin
                    assert old.states == learner.states and old.peak == learner.peak
                assert learners["static"].flags == old.crossings
            for k, learner in learners.items():
                assert all(not now or had for now, had in zip(learner.flags, old.crossings))
                channels[k] = learner.flags, learner.width, learner.peak
            for slow, fast in (("slow", "medium"), ("medium", "fast")):
                assert all(not right or left for left, right in zip(learners[slow].flags, learners[fast].flags))
            log.append((direction, channels))
            return choice
        return observe

    users = run("dev", factory, random_seed=2026)
    assert len(users) == 64 and all(len(u.days) == 128 for u in users)
    assert sum(len(d.move.allowed) == 2 for u in users for d in u.days) == 5626
    out = {}
    for key in SETTINGS:
        people, peak, width = [], 1, 1
        for u, records in zip(users, rows, strict=True):
            counts = dict(alarm_days=0, claims=0, wrong=0, old_correct=0, old_wrong=0,
                          wrong_after_budget=0, disappeared=0, reappeared=0)
            before = [False] * 4
            ever = before[:]
            for d, (direction, channels) in zip(u.days, records, strict=True):
                flags, w, b = channels[key]
                peak, width = max(peak, b), max(width, w)
                counts["alarm_days"] += any(flags)
                for i, now in enumerate(flags):
                    counts["disappeared"] += before[i] and not now
                    counts["reappeared"] += ever[i] and not before[i] and now
                    ever[i] |= now
                before = flags
                if direction is None:
                    continue
                idx = 2 * d.move.context + direction
                wrong = direction != d.truth
                if flags[idx]:
                    counts["claims"] += 1
                    counts["wrong"] += wrong
                    counts["wrong_after_budget"] += wrong and not d.move.remaining
                if channels["static"][0][idx] and not flags[idx]:
                    counts["old_wrong" if wrong else "old_correct"] += 1
            people.append(dict(uid=u.uid, **counts))
        totals = {k: sum(r[k] for r in people) for k in counts}
        totals.update({k + "_users": sum(r[k] > 0 for r in people) for k in ("alarm_days", "claims", "wrong")})
        out[key] = dict(peak=peak, width=width, total=totals, people=people)
        print(strategy, key, "width", width, totals, flush=True)
    assert (out["static"]["total"]["claims"], out["static"]["total"]["wrong"]) == (
        (88, 57) if strategy == "coin" else (0, 0))
    digest = lambda obj: sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return dict(audit_digest=digest(users), flags_digest=digest(rows), results=out), costs


def main():
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--create", action="store_true")
    args = parser.parse_args()
    if args.create == SAVED.exists():
        parser.error("Use --create only for a new result")
    sources = files()
    times = {}
    result = dict(scope="synthetic R24 development only, plus mathematical examples", seed=2026,
                  source=sources, settings={k: [str(x), str(y)] for k, (x, y) in SETTINGS.items()},
                  closed_toy=toy(), seconds=times)
    for name in ("coin", "active"):
        result[name], times[name] = simulate(name)
    if sources != files():
        raise RuntimeError("Changed files during execution")
    if args.create:
        SAVED.parent.mkdir(exist_ok=True, parents=True)
        with SAVED.open("x", encoding="utf8", newline="\n") as f:
            json.dump(result, f, sort_keys=True, allow_nan=False, separators=(",", ":"))
            f.write("\n")
    saved = json.loads(SAVED.read_text(encoding="utf8"))
    for obj in (saved, result):
        times = obj.pop("seconds")
        for tag in ("coin", "active"):
            assert set(times[tag]) == set(SETTINGS) and min(times[tag].values()) > 0
    if saved != result:
        raise RuntimeError("Saved sensitivity study differs")
    print("Verified R24 expiry diagnostics")


if __name__ == "__main__":
    main()
