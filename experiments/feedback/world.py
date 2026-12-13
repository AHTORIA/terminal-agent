"""Synthetic logged actions, exogenous reactions, and hidden support preferences.

Only evaluation code sees the hidden variables. There are no user messages or
models in this benchmark. The public data replay is a separate study.
"""
from hashlib import sha256
import random

SCENARIOS = ("constant", "one-off", "contradiction", "sparse", "delayed",
             "noisy", "gradual", "reversal", "separate", "return", "competition")
SPLITS = {"dev": (3, 44), "validation": (5, 56), "test": (18, 64)}
SEEDS = (811, 1229, 2111)


def seed(split, scenario, user):
    source = f"R16-v1-{SEEDS[user % len(SEEDS)]}-{split}-{scenario}-{user}"
    return int(sha256(source.encode()).hexdigest()[:16], 16)


def hidden(scenario, first, day, pivot, rng):
    """Return modal target, transient reaction tendency, chance to observe the old context."""
    old = (first, first)
    if scenario == "gradual":
        p = min(1., max(0., .5 + (day - pivot) / 24.))
        new = tuple(i ^ int(p >= .5) for i in old)
        return new, tuple(i ^ int(rng.random() < p) for i in old), .55
    if scenario == "reversal" and day >= pivot:
        old = tuple(1-i for i in old)
    if scenario in ("separate", "return"):
        old = (first, 1-first)
        if scenario == "return":
            # The other context goes missing for an extended period.
            if day >= pivot:
                old = (1-first, 1-first)
            return old, old, 1. if pivot - 7 <= day < pivot + 11 else .4
    if scenario == "one-off" and day == pivot:
        return old, tuple(1-i for i in old), .55
    if scenario == "contradiction" and (day % 5 in (0, 1)):
        return old, (first, 1-first), .35
    return old, old, .55


def simulate(scenario, user, split):
    _, horizon = SPLITS[split]
    rng = random.Random(seed(split, scenario, user))
    pivot = horizon // 2 + rng.randrange(-4, 5)
    first = rng.randrange(2)
    actor_bias = rng.uniform(.15, .85)
    days = []
    for t in range(horizon):
        target, behavior, context_p = hidden(scenario, first, t, pivot, rng)
        m = rng.randint(3, 5) if scenario in ("competition", "delayed") else rng.choice((1, 1, 2, 2, 3))
        moves = tuple((int(rng.random() >= context_p), int(rng.random() < actor_bias)) for _ in range(m))
        base_error = .38 if scenario == "noisy" else .13
        p = .115 if scenario == "sparse" else .67
        if scenario == "one-off" and t == pivot:
            p, base_error = 1., .02
        cues = []
        for i, (c, a) in enumerate(moves):
            if rng.random() > p:
                continue
            approve = (behavior[c] == a) ^ (rng.random() < base_error)
            # The actual source can be well before the last move. Hints are
            # imperfect. Their frequency and quality are unknown to algorithms.
            delayed = scenario in ("delayed", "competition") or rng.random() < .18
            end = m if delayed else i + 1
            arrivals = tuple(range(max(0, i-rng.randrange(1, 5)), end))
            hint = None
            if rng.random() < (.72 if scenario == "competition" else .49):
                hint = i if rng.random() < .85 else rng.choice(arrivals)
            cues.append((end, rng.random(), (approve, arrivals, hint)))
            repeats = 4 if scenario == "one-off" and t == pivot else int(rng.random() < .08)
            for _ in range(repeats):
                cues.append((end, rng.random(), (approve, arrivals, hint)))
        if rng.random() < (.46 if scenario in ("noisy", "competition") else .09):
            # Sometimes the user is reacting to unrelated news, with no proper
            # source among the observed actions. The player does not know this.
            cues.append((m, rng.random(), (rng.random() < actor_bias, tuple(range(m)), None)))
        cues.sort()
        days.append((moves, tuple(v for _, _, v in cues[:8]), target))
    return tuple(days)


def users(split):
    n, _ = SPLITS[split]
    for index, scenario in enumerate(SCENARIOS):
        for i in range(n):
            pid = sha256(f"R16-{index}-{i}-{split}".encode()).hexdigest()[:16]
            yield pid, scenario, simulate(scenario, i, split)
