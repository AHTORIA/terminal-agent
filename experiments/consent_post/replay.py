"""Frozen-action replay and ordered shadow interventions. No new policy rollouts."""
from collections import defaultdict
from statistics import fmean

from experiments.consent_lit import coupled, ledger
from experiments.consent_lit.score_filter import Control
from experiments.consent_post.frozen import avg, views
from experiments.consent_world.api import Reaction

STEPS = ("hard", "origin", "truth_sign", "early", "complete")


def bits(f, view):
    return int(f.observe(view)[2 << view.context] * f.spec.gamma > coupled.EPS)


def direct(audit, now, complete):
    if not now:
        return ()
    last = audit.days[now-1]
    if not complete and not last.emitted:
        return ()
    truth = (last.y0, last.y1)[last.move.action]
    return (Reaction(now, bool(truth), (now-1,), now-1),)


def row(db, arm, seed, record):
    audit = db.restore(record, seed, arm)
    logger = arm in ledger.LOGGERS
    # Never feed a shadow prediction back to the engine. The fully logged
    # action and p are the only source of later decisions and measurements.
    if arm == "zero":
        controller = ledger.new_actor("zero")
    elif arm in ledger.LOGGERS:
        controller = Control(arm)
    else:
        controller = None
    product = coupled.Filter(ledger.FILTERS["product0"]) if not logger else None
    experts = {k: coupled.Filter(ledger.FILTERS["hard0"]) for k in STEPS} if logger else {}
    votes = defaultdict(list)
    for i, (day, v) in enumerate(zip(audit.days, views(audit), strict=True)):
        v = ledger.admissible(v)
        if controller is not None:
            action = controller(v)
            assert action == (day.move.p_ask, day.move.explore, day.move.claim)
            votes["own"].append(controller.greedy)
        else:
            votes["own"].append(day.move.action)
        if product is not None:
            votes["candidate"].append(bits(product, v))
        if logger:
            votes["candidate"].append(record["shadows"]["product0"][i])
            votes["intercept"].append(record["shadows"]["product"][i])
            origin, true_sign = [], []
            for r, s in zip(v.arrivals, day.origins, strict=True):
                assert s in r.sources and 1 <= i-s <= 6
                origin.append(Reaction(i, r.sign, (s,), s))
                d = audit.days[s]
                y = (d.y0, d.y1)[d.move.action]
                true_sign.append(Reaction(i, bool(y), (s,), s))
            arrivals = (v.arrivals, tuple(origin), tuple(true_sign),
                        direct(audit, i, False), direct(audit, i, True))
            for key, signals in zip(STEPS, arrivals, strict=True):
                votes[key].append(bits(experts[key], v._replace(arrivals=signals)))
    if logger:
        assert votes["hard"] == record["shadows"]["hard0"]
        if audit.clean:
            assert all(votes[k] == votes["candidate"] for k in STEPS)
    lost = {k: avg(record, v) for k, v in votes.items()}
    lost["action"] = avg(record)
    return lost


def table(db):
    output = {}
    candidate = db.read("test", "product0")
    for r in candidate:
        uid = r["uid"]
        db.restore(r, ledger.SEEDS[0], "product0")
        output[uid] = dict(scene=r["scene"], channel=db.specs[r["scene"]].channel,
                           product0=avg(r), zero_greedy=None, joint=None)
    for arm in ("zero_greedy", "joint"):
        for r in db.read("test", arm):
            output[r["uid"]][arm] = avg(r)
    for arm in ("hard0", "zero", *ledger.LOGGERS):
        batches = defaultdict(list)
        for seed in ledger.SEEDS[:1] if arm == "hard0" else ledger.SEEDS:
            for r in db.read("test", arm, seed):
                losses = row(db, arm, seed, r)
                batches[r["uid"]].append(losses)
            print("Restored", arm, seed, flush=True)
        for uid, records in batches.items():
            assert all(set(r) == set(records[0]) for r in records)
            output[uid][arm] = {k: fmean(r[k] for r in records) for k in records[0]}
    for arm in ("zero_greedy", "joint", "product0", "hard0", "zero", *ledger.LOGGERS):
        saved = db.summary["test"]["arms"][arm]["mean"]["loss"]
        got = fmean(r[arm] if isinstance(r[arm], float) else r[arm]["action"] for r in output.values())
        assert abs(saved - got) < 1e-12
    for arm in ledger.LOGGERS:
        for name, key in (("hard0", "hard"), ("product0", "candidate"), ("product", "intercept")):
            saved = db.summary["test"]["arms"][arm+"/"+name]["mean"]["loss"]
            got = fmean(r[arm][key] for r in output.values())
            assert abs(saved - got) < 1e-12
    return output
