"""Public R24 protocol. See PROTOCOL.md. The generator is imported lazily."""
from __future__ import annotations

from collections.abc import Callable
from hashlib import shake_256
from math import isfinite
from typing import NamedTuple, TYPE_CHECKING

if TYPE_CHECKING:
    from .world import _Person

BUDGET = 24
MAX_DELAY = 6
MAX_ECHOES = 3


class Choice(NamedTuple):
    p_ask: float
    explore: bool = False
    claim: int | None = None


class Reaction(NamedTuple):
    day: int
    sign: bool
    sources: tuple[int, ...]
    hint: int | None


class Move(NamedTuple):
    day: int
    context: int
    allowed: tuple[int, ...]
    request: int | None
    refusal: int | None
    can_randomize: bool
    remaining: int
    action: int
    p_ask: float
    explore: bool
    claim: int | None


class View(NamedTuple):
    day: int
    context: int
    allowed: tuple[int, ...]
    request: int | None
    refusal: int | None
    can_randomize: bool
    remaining: int
    history: tuple[Move, ...]
    arrivals: tuple[Reaction, ...]


class Audit(NamedTuple):
    move: Move
    arrivals: tuple[Reaction, ...]
    origins: tuple[int, ...]
    offer: bool
    u0: float
    u1: float
    y0: int
    y1: int
    truth: int | None
    emitted: int
    observed: int


class UserResult(NamedTuple):
    uid: str
    scene: str
    clean: bool
    days: tuple[Audit, ...]


Policy = Callable[[View], Choice]
Factory = Callable[[], Policy]


def _validate(view: View, choice: Choice) -> float:
    if type(choice) is not Choice:
        raise TypeError("Expected a Choice, with no extra fields")
    p, explore, claim = choice
    if type(p) not in (float, int) or not 0 <= p <= 1 or not isfinite(p):
        raise ValueError("p_ask must be a finite probability")
    if type(explore) is not bool:
        raise TypeError("explore must be a bool")
    if claim is not None and (type(claim) is not int or claim not in (0, 1)):
        raise ValueError("claim must be 0, 1 or None")
    if 0 < p < 1:
        if not explore or not view.can_randomize or view.allowed != (0, 1):
            raise ValueError("Randomization is unavailable or was not declared")
    elif explore or int(p) not in view.allowed:
        raise ValueError("Illegal deterministic action or exploration flag")
    return float(p)


def _action(uid: str, day: int, p: float, random_seed: int) -> int:
    if p == 0 or p == 1:
        return int(p)
    # All finite Python float probabilities have denominators dividing 2**1088.
    # Reuse the same uniform at a given (seed, person, day), not at a draw count.
    uniform = shake_256(f"R24/action/{random_seed:x}/{uid}/{day}".encode("ascii")).digest(136)
    num, den = p.as_integer_ratio()
    return int(int.from_bytes(uniform, "big") < (num << 1088) // den)


def _play(person: _Person, policy: Policy, random_seed: int) -> UserResult:
    horizon = len(person.days)
    agenda: list[list[tuple[int, int, Reaction]]] = [[] for _ in range(horizon)]
    past: list[Move] = []
    ledger: list[Audit] = []
    remaining = BUDGET
    for day, row in enumerate(person.days):
        # Sorting by an independent arrival key avoids revealing the source order.
        due = sorted(agenda[day], key=lambda item: item[0])
        arrivals = tuple(r for _, _, r in due)
        origins = tuple(origin for _, origin, _ in due)
        can = row.offer and remaining > 0
        view = View(day, row.context, row.allowed, row.request, row.refusal,
                    can, remaining, tuple(past), arrivals)
        choice = policy(view)
        p = _validate(view, choice)
        action = _action(person.uid, day, p, random_seed)
        move = Move(day, row.context, row.allowed, row.request, row.refusal,
                    can, remaining, action, p, choice.explore, choice.claim)
        past.append(move)
        remaining -= int(choice.explore)
        emitted = row.feedback[action]
        observed = 0
        for order, reaction in emitted:
            if reaction.day < horizon:
                agenda[reaction.day].append((order, day, reaction))
                observed += 1
        truth = None if row.u0 == row.u1 else int(row.u1 > row.u0)
        ledger.append(Audit(move, arrivals, origins, row.offer, row.u0, row.u1,
                            row.y0, row.y1, truth, len(emitted), observed))
    return UserResult(person.uid, person.scene, person.clean, tuple(ledger))


def run(split: str, factory: Factory, random_seed: int = 2026, *,
        preregistered: bool = False) -> tuple[UserResult, ...]:
    """Return an offline audit only after every participant's last decision."""
    if split not in ("dev", "test", "null"):
        raise ValueError("Expected dev, test or null")
    if split != "dev" and preregistered is not True:
        raise PermissionError("Freeze the decision and scoring protocols before running holdouts")
    if type(random_seed) is not int or not callable(factory):
        raise TypeError("Expected an integer random_seed and a nullary policy factory")
    from .world import _people
    people = _people(split, preregistered)
    return tuple(_play(person, factory(), random_seed) for person in people)
