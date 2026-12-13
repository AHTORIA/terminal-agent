"""Synthetic, causal stress tests only. No models, files, network or label inputs.

Use: python -I -B stress.py > stress.csv
CSV includes all budgets, editors and noise conditions. The independent units
are simulated streams. All schedulers in a block receive the same exogenous
noise and missingness, not necessarily the same acceptance decisions.
"""

from __future__ import annotations

import csv
import math
import random
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev

if not __package__:
    _root = Path(__file__).resolve().parent
    sys.path.insert(0, str(_root.parent))
    __package__ = _root.name

from . import DerivativeGate, IntegralGate, Observation, Procedure
from .upstream.gates import DerivativeGate as AuthorD


@dataclass(frozen=True)
class Scenario:
    name: str
    period: int = 30
    noise: float = .10
    missing: float = 0.
    burst: bool = False
    logged: bool = False
    staggered: bool = False


SCENARIOS = (
    Scenario("stable", period=120),
    Scenario("clean", noise=0),
    Scenario("drift"),
    Scenario("heavy", noise=.20),
    Scenario("bursts", burst=True),
    Scenario("sparse", missing=.50),
    Scenario("fast", period=6),
    Scenario("logged", logged=True),
    # Sensitivity check added after inspecting batch15 / period-30 alignment.
    Scenario("staggered", staggered=True),
)
STEPS, STREAMS = 120, 64
METHODS = ("static", "every", "batch15", "error", "two_errors", "cusum",
           "integral", "paper_d", "published_d_diagnostic", "batch8")
OPTIONS = ("short", "long")
OTHER = dict(zip(OPTIONS, reversed(OPTIONS)))
INC, DEC, LIMIT = math.log(.6 / .1), math.log(.4 / .9), math.log(20)


def stream(case, seed):
    """Scorer-private. Separate draws for corruption, missingness and logged actions."""
    rng = random.Random(261016129 + seed)
    starts = [30 * j + rng.randrange(28) for j in range(4)]
    phase = (seed // 2) % case.period if case.staggered else 0
    for t in range(STEPS):
        truth = (seed % 2) ^ (((t + phase) // case.period) % 2)
        flip = rng.random() < case.noise
        if case.burst:
            flip = 0 <= t - starts[t // 30] < 3
        missing = rng.random() < case.missing
        logged = rng.choice(OPTIONS)
        yield OPTIONS[truth], None if missing else OPTIONS[truth ^ flip], logged


def editor(decay):
    """Only for an exhaustive two-action simulation. Never generalize rejection."""

    def choose(old, recent):
        score = 0.
        for obs in recent:
            inferred = obs.action if obs.accepted else OTHER[obs.action]
            score = decay * score + (1 if inferred == OPTIONS[1] else -1)
        return old if score == 0 else OPTIONS[int(score > 0)]

    return choose


class Control:
    """Simple comparators plus a separate trace of the upstream D behavior."""

    def __init__(self, method, budget, edit):
        if method not in METHODS:
            raise ValueError(method)
        self.method, self.edit, self.budget = method, edit, budget
        self.instruction, self.history = OPTIONS[0], deque(maxlen=8)
        self.calls = self.count = self.errors = 0
        self.stat = 0.
        self.snapshots = []
        self.upstream = AuthorD() if method == "published_d_diagnostic" else None

    def observe(self, action, accepted):
        if accepted is None or self.method == "static":
            return "skip"
        self.history.append(Observation(action, accepted, "", ""))
        self.count += 1
        error = int(not accepted)
        if self.upstream:
            self.upstream.observe(float(error))
            if self.upstream.should_rollback() and self.snapshots:
                self.instruction = self.snapshots.pop()
                self.upstream.on_rollback()
                return "rollback"
            fire = self.upstream.should_fire()
        elif self.method == "every":
            fire = True
        elif self.method == "batch15":
            fire = self.count % 15 == 0
        elif self.method == "batch8":
            fire = self.count % 8 == 0
        elif self.method == "error":
            fire = bool(error)
        elif self.method == "two_errors":
            self.errors += error
            fire = self.errors >= 2
        elif self.method == "cusum":
            self.stat = max(0., self.stat + (INC if error else DEC))
            fire = self.stat >= LIMIT
        else:
            raise ValueError(self.method)

        if not fire or self.calls >= self.budget:
            return "skip"
        self.calls += 1
        self.stat, self.errors = 0., 0
        proposal = self.edit(self.instruction, tuple(self.history))
        if self.upstream:
            self.upstream.on_edit()
            if proposal != self.instruction:
                self.snapshots.append(self.instruction)
        self.instruction = proposal
        return "edit"


@dataclass(frozen=True)
class Outcome:
    correct: int
    attempts: int
    changes: int
    restores: int


def run(events, method, budget, decay, *, logged=False):
    """Score the candidate before releasing response to the executed action."""
    edit = editor(decay)
    cls = {"integral": IntegralGate, "paper_d": DerivativeGate}.get(method)
    system = (Procedure(OPTIONS[0], cls(budget=budget), edit) if cls else
              Control(method, budget, edit))
    correct = attempts = changes = restores = 0
    for truth, sensor, historical in events:
        before = system.instruction
        correct += before == truth
        action = historical if logged else before
        accepted = None if sensor is None else action == sensor
        result = system.observe(action, accepted)
        reason = result.reason if cls else result
        attempts += reason == "edit"
        changes += reason == "edit" and before != system.instruction
        restores += reason == "rollback"
    actual = system.gate.calls if cls else system.calls
    if attempts != actual or not (changes <= actual <= budget):
        raise AssertionError("attempt accounting")
    return Outcome(correct, attempts, changes, restores)


def rows():
    for case in SCENARIOS:
        data = [tuple(stream(case, seed)) for seed in range(STREAMS)]
        for budget in (180, 8):
            for decay in (.7, 1.):
                groups = {m: [run(events, m, budget, decay, logged=case.logged)
                              for events in data] for m in METHODS}
                for m, results in groups.items():
                    delta = [(a.correct - b.correct) * 100 / STEPS
                             for a, b in zip(groups["integral"], results)]
                    stats = [100 * mean(r.correct for r in results) / STEPS,
                             mean(r.attempts for r in results), mean(r.changes for r in results),
                             mean(r.restores for r in results), mean(delta), stdev(delta)]
                    yield [case.name, budget, decay, m, *(f"{x:.4f}" for x in stats),
                           sum(x > 0 for x in delta), sum(x == 0 for x in delta),
                           sum(x < 0 for x in delta)]


if __name__ == "__main__":
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["scenario", "cap", "decay", "method", "accuracy_pct", "attempts",
                  "changes", "rollbacks", "i_minus_method_pp", "paired_sd_pp",
                  "i_wins", "ties", "i_losses"])
    out.writerows(rows())
