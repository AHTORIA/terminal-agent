"""Collect one job without scoring. Public views in, per-person decision logs out."""
from __future__ import annotations

from dataclasses import asdict
from fractions import Fraction
from hashlib import sha256
import json
from time import perf_counter, process_time

from experiments.consent import decision
from experiments.consent_controls import policy as control
from experiments.consent_lit import coupled
from experiments.consent_lit.expiry import Expiry
from experiments.consent_world.api import MAX_DELAY

SEEDS = (24001, 24002, 24003, 24004, 24005)
SPLITS = {"test": (240, 144), "null": (192, 144)}
FILTERS = {kind + suffix: coupled.Model(method=kind, beta=beta)
           for suffix, beta in (("0", 0.), ("", .25)) for kind in ("product", "joint", "hard")}
RIDGES = {"ridge_greedy": decision.Spec(strategy="greedy"),
          "zero_greedy": decision.Spec(strategy="greedy", intercept=None),
          "ridge": decision.Spec(), "zero": decision.Spec(intercept=None),
          "ridge_coin": decision.Spec(strategy="coin")}
FIXED = (*FILTERS, "zero_greedy", "ridge_greedy")
RANDOM = ("zero", "ridge", "ridge_coin", "r24x_ids", "r24x_coin", "r24x_request",
          "r24x_window", "r24x_acts", "r24x_beta", "r24x_discount", "r24x_latent")
LOGGERS = ("r24x_coin", "r24x_ids")
CERTIFY = ("ridge_coin", "ridge")
RATES = {"static": ("0", "0"), "slow": ("1/10000", "0"), "medium": ("1/1000", "0"),
         "fast": ("1/100", "0"), "bias": ("0", "1/4")}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def digest(value):
    return sha256(encode(value)).hexdigest()


def jobs():
    for split in SPLITS:
        for arm in FIXED + RANDOM:
            for seed in (SEEDS[:1] if arm in FIXED else SEEDS):
                yield split, arm, seed


def plan():
    return dict(splits=SPLITS, jobs=list(jobs()), seeds=SEEDS, deterministic=FIXED,
                randomized=RANDOM, loggers=LOGGERS, expiry_logs=CERTIFY, sensitivity=RATES,
                filters={k: asdict(v) for k, v in FILTERS.items()},
                ridges={k: asdict(v) for k, v in RIDGES.items()}, controls=control.SETTINGS)


def new_actor(arm):
    if arm in FILTERS:
        return coupled.Policy(FILTERS[arm])
    if arm in RIDGES:
        return decision.Policy(RIDGES[arm])
    return control.FACTORIES[arm]()


def admissible(view):
    """Remove impossible stale references uniformly, before any policy sees the view."""
    if not any(r.sources[0] < view.day-MAX_DELAY for r in view.arrivals):
        return view
    events = []
    for r in view.arrivals:
        refs = tuple(i for i in r.sources if view.day-MAX_DELAY <= i < view.day)
        require(refs, "All sources expired")
        events.append(r._replace(sources=refs, hint=r.hint if r.hint in refs else None))
    return view._replace(arrivals=tuple(events))


def observe_actor(arm, days, journal, cost):
    actor = new_actor(arm)
    # For shadow estimates only the public-view greedy prediction is needed.
    # No attribution of the independent logger's policy or claims to a shadow.
    shadows = {k: coupled.Filter(v) for k, v in FILTERS.items()} if arm in LOGGERS else {}
    tariffs = {k: Expiry(horizon=days, velocity=Fraction(v), bias=Fraction(d))
               for k, (v, d) in RATES.items()} if arm in CERTIFY else {}
    row = {"shadows": {k: [] for k in shadows}, "expiry": {k: [] for k in tariffs},
           "proposals": []}
    journal.append(row)

    def predict(view):
        start = perf_counter()
        old = view
        view = admissible(old)
        cost["days_with_expired_refs"] += view is not old
        result = actor(view)
        cost["actor_s"] += perf_counter() - start
        row["proposals"].append(result)
        graph = getattr(actor, "audit", getattr(actor, "flow", None))
        if graph is not None:
            cost["peak_patterns"] = max(cost["peak_patterns"], graph.peak)
        if shadows:
            begin = perf_counter()
            for name, f in shadows.items():
                bits = f.observe(view)
                row["shadows"][name].append(int(f.spec.gamma * bits[2 << view.context] > coupled.EPS))
            cost["shadow_s"] += perf_counter() - begin
        if tariffs:
            begin = perf_counter()
            if view.day:
                m = view.history[-1]
                x = decision.Exposure(m.day, m.context, m.action, m.p_ask, m.can_randomize)
                arrivals = tuple(decision.Reaction(r.sign, r.sources, r.hint) for r in view.arrivals)
                for dp in tariffs.values():
                    dp.advance(x, arrivals)
                    cost["width"] = max(cost["width"], dp.width)
                    require(dp.states == graph.snapshot.states, "Unequal feasible attribution support")
            for name, dp in tariffs.items():
                claim = None
                if (len(view.allowed) == 2 and abs(actor.margin) > 1e-12
                        and dp.flags[2 * view.context + actor.greedy]):
                    claim = actor.greedy
                row["expiry"][name].append(claim)
            cost["expiry_s"] += perf_counter() - begin
        return result
    return predict


def collect(play, arm, seed, size):
    """The caller supplies a bound public run function. No partition selector here."""
    started, cpu = perf_counter(), process_time()
    n, days = size
    logs = []
    cost = dict(actor_s=0., shadow_s=0., expiry_s=0., peak_patterns=0, width=0, days_with_expired_refs=0)
    users = play(lambda: observe_actor(arm, days, logs, cost), random_seed=seed)
    require(len(users) == n == len(logs), "Missing or extra participants")
    people = []
    for u, row in zip(users, logs, strict=True):
        require(len(u.days) == days, "Horizon mismatch")
        proposals = row.pop("proposals")
        remaining = 24
        for i, a in enumerate(u.days):
            m = a.move
            require(m.day == i and m.remaining == remaining
                    and m.can_randomize == (a.offer and remaining > 0)
                    and m.explore == (0 < m.p_ask < 1)
                    and (m.can_randomize or not m.explore)
                    and m.action in m.allowed, "Inconsistent action ledger")
            remaining -= int(m.explore)
        require(all(tuple(p) == (a.move.p_ask, a.move.explore, a.move.claim)
                    for p, a in zip(proposals, u.days, strict=True)), "Proposal differs from assigned policy")
        # Includes the audit information only after all the people have finished.
        # SHA of native rows captures the omitted reactions, origins and censoring.
        shared = [(a.move.context, a.move.allowed, a.move.request, a.move.refusal,
                   a.offer, a.u0, a.u1, a.y0, a.y1, a.truth) for a in u.days]
        actions = [(a.move.p_ask, a.move.action, a.move.claim) for a in u.days]
        people.append(dict(uid=u.uid, scene=u.scene, clean=u.clean, shared=shared, actions=actions,
                           full_sha256=digest(u.days), arrivals=sum(len(d.arrivals) for d in u.days),
                           **row))
    cost.update(wall_s=perf_counter()-started, cpu_s=process_time()-cpu, decisions=n*days)
    return dict(arm=arm, seed=seed, people=people, cost=cost)
