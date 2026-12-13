"""Private R24 design. Do not inspect until the comparison is preregistered.

All potential events are fixed before the first choice. A world has no stream
of random draws whose offset can be advanced by one policy but not another.
"""
from __future__ import annotations

import hashlib
import struct
from functools import lru_cache
from typing import NamedTuple

from .api import MAX_DELAY, MAX_ECHOES, Reaction


class _Case(NamedTuple):
    code: str
    channel: str
    change: str
    gap: int
    forced: int
    offer: int
    skew: int
    persist: int
    keep: int
    flip: int


# Probabilities and effects are specified in 1/1024 units.
def _catalog(split: str) -> tuple[bytes, int, int, tuple[_Case, ...]]:
    if split == "dev":
        return b"R24.A.942b7c1e13f0", 8, 128, (
            _Case("a0", "clear",   "fixed",  336,  50, 780, 540, 380, 1024,   0),
            _Case("a1", "clear",   "step",   400, 100, 615, 695, 460, 1024,   0),
            _Case("a2", "delayed", "fixed",  312, 155, 540, 720, 420,  465,  95),
            _Case("a3", "delayed", "return", 376, 115, 630, 600, 510,  390, 127),
            _Case("a4", "select",  "fixed",  284, 385, 485, 625, 390,  850,  60),
            _Case("a5", "shadow",  "fixed",  236, 560, 740, 625, 535,  730,  74),
            _Case("a6", "clear",   "fixed",    0, 135, 545, 690, 435, 1024,   0),
            _Case("a7", "select",  "fixed",    0, 445, 460, 570, 585,  885,  66),
        )
    if split == "test":
        return b"R24.B.6de3215a0bf7", 24, 144, (
            _Case("b0", "clear",   "fixed",  222, 130, 730, 798, 530, 1024,   0),
            _Case("b1", "clear",   "fixed",  452,  86, 805, 582, 225, 1024,   0),
            _Case("b2", "clear",   "step",   362, 130, 590, 745, 500, 1024,   0),
            _Case("b3", "clear",   "fade",   286, 204, 535, 635, 655, 1024,   0),
            _Case("b4", "delayed", "fixed",  318, 135, 385, 805, 600,  310, 110),
            _Case("b5", "delayed", "step",   400, 215, 645, 720, 440,  560, 155),
            _Case("b6", "delayed", "fade",   300,  84, 510, 600, 650,  215,  72),
            _Case("b7", "select",  "return", 270, 505, 450, 670, 595,  896,  88),
            _Case("b8", "select",  "fixed",  410, 330, 412, 550, 385,  784,  52),
            _Case("b9", "shadow",  "fixed",  244, 585, 725, 690, 520,  835,  54),
        )
    if split == "null":
        return b"R24.C.e8ad59427433", 24, 144, (
            _Case("c0", "clear",   "fixed", 0,  46, 775, 525, 370, 1024,   0),
            _Case("c1", "clear",   "fixed", 0, 185, 575, 795, 620, 1024,   0),
            _Case("c2", "delayed", "fixed", 0, 144, 515, 745, 630,  245,  84),
            _Case("c3", "delayed", "fixed", 0, 225, 345, 555, 440,  665, 152),
            _Case("c4", "select",  "fixed", 0, 538, 558, 565, 390,  830,  55),
            _Case("c5", "select",  "fixed", 0, 398, 394, 680, 595,  913,  81),
            _Case("c6", "shadow",  "fixed", 0, 610, 710, 635, 415,  825,  97),
            _Case("c7", "shadow",  "fixed", 0, 330, 485, 755, 640,  615,  36),
        )
    raise ValueError("Unknown world")


_Emission = tuple[tuple[int, Reaction], ...]


class _Day(NamedTuple):
    context: int
    allowed: tuple[int, ...]
    request: int | None
    refusal: int | None
    offer: bool
    u0: float
    u1: float
    y0: int
    y1: int
    feedback: tuple[_Emission, _Emission]


class _Person(NamedTuple):
    uid: str
    scene: str
    clean: bool
    days: tuple[_Day, ...]


def _block(key: bytes, label: bytes, day: int, n: int) -> tuple[int, ...]:
    """Uniform 10-bit words, split by person, domain and date."""
    raw = hashlib.shake_256(key + label + day.to_bytes(4, "big")).digest(n * 2)
    return tuple(x >> 6 for x in struct.unpack(f">{n}H", raw))


def _notice(source: int, sign: bool, r: tuple[int, ...]) -> Reaction:
    # Candidate dates depend only on the arrival clock, never on future choices.
    day = source + 1 + (MAX_DELAY * r[0] // 1024)
    pool = [d for d in range(max(0, day - MAX_DELAY), day) if d != source]
    pool.sort(key=lambda d: (r[4 + day - 1 - d], d))
    n_other = int(r[1] >= 195) + int(r[1] >= 636)
    decoys = pool[:n_other]
    sources = tuple(sorted([source, *decoys]))
    hint = None if r[2] < 480 else source
    if r[2] >= 785 and decoys:
        hint = decoys[r[3] * len(decoys) // 1024]
    return Reaction(day, sign, sources, hint)


def _feedback(key: bytes, t: int, case: _Case, ys: tuple[int, int],
              mood: int, favored: int, forced: bool) -> tuple[_Emission, _Emission]:
    if case.channel == "clear":
        return tuple(((0, Reaction(t + 1, bool(y), (t,), t)),) for y in ys)
    if case.channel == "shadow" and not forced:
        return (), ()
    # A common retention uniform, echo count, sign error and template per source.
    r = _block(key, b"measurement", t, 5)
    copies = 1 + int(r[2] < 390) + int(r[2] < 156)
    assert copies <= MAX_ECHOES
    templates = []
    for j in range(copies):
        offset = t * MAX_ECHOES + j
        words = _block(key, b"notice", offset, 12)
        order = hashlib.blake2b(key + b"arrival" + offset.to_bytes(4, "big"),
                                digest_size=16).digest()
        templates.append((int.from_bytes(order, "big"), words))

    def possible(action: int) -> _Emission:
        y = bool(ys[action])
        keep = case.keep
        if case.channel == "select":
            # In truly neutral worlds even the reporting channel is invariant
            # under intervention. Mood can still confound a passive log.
            liked_signal = (action == favored) if case.gap else (mood > 0)
            if y != liked_signal:
                keep //= 5
        if r[0] >= keep:
            return ()
        shared_sign = y ^ (r[1] < case.flip)
        return tuple((order, _notice(t, shared_sign ^ (j > 0 and words[-1] < 64), words))
                     for j, (order, words) in enumerate(templates))

    return possible(0), possible(1)


def _difference(case: _Case, t: int, context: int, person: tuple[int, ...],
                horizon: int, multiplier: int) -> int:
    if case.gap == 0 or multiplier == 0:
        return 0
    sign = 1 if person[0] < 512 else -1
    if context and person[1] < 600:
        sign *= -1
    pivot = 3 * horizon // 8 + (person[7] * horizon // 5120) + context * (person[9] % 9 - 4)
    again = 3 * horizon // 4 + (person[8] * horizon // 8192)
    if (case.change in {"step", "fade"} and t >= pivot) or (
            case.change == "return" and pivot <= t < again):
        sign *= -1
    gap = case.gap
    if case.change == "fade":
        amplitude = min(31, abs(2 * (t - pivot) + 1))
        gap = 2 * max(1, (gap // 2) * amplitude // 31)
    return multiplier * sign * gap


def _person(domain: bytes, case: _Case, index: int, horizon: int, *,
            multiplier: int = 1) -> _Person:
    # multiplier is a developer-only identifiability witness, never a policy input.
    key = hashlib.sha256(domain + b"/" + case.code.encode("ascii")
                         + index.to_bytes(4, "big")).digest()
    uid = hashlib.sha256(b"R24/alias/" + key).hexdigest()[:24]
    p = _block(key, b"persona", 0, 10)
    bias = (p[2] >> 4) - 32
    chance_one = case.skew if p[3] < 512 else 1024 - case.skew
    context = int(p[4] < chance_one)
    mood = 1 if p[5] < 512 else -1
    favored = int(p[6] < 512)
    rows = []
    for t in range(horizon):
        x = _block(key, b"daily", t, 10)
        if t > 0 and x[0] >= case.persist:
            context = int(x[1] < chance_one)
        if t > 0 and x[2] < 146:
            mood *= -1
        correlated = case.channel in ("select", "shadow")
        b = int(mood > 0) ^ favored if correlated else int(x[3] < 512)
        declared = x[4] < 105
        forced = declared or x[5] < case.forced
        request = b if declared and x[6] < 512 else None
        refusal = 1 - b if declared and request is None else None
        allowed = (b,) if forced else (0, 1)
        threshold = case.offer + (mood * 175 if case.channel == "select" else 0)
        offer = not forced and x[7] < threshold
        center = 512 + bias + mood * (164 if correlated else 114) + (x[8] >> 4) - 32
        effect = _difference(case, t, context, p, horizon, multiplier)
        if case.channel == "shadow":
            # E[Y(B)] = center/1024 under *both* signs. Flexible days have no
            # measured response, so even an adaptive policy cannot tell them apart.
            a0 = center - b * effect
        else:
            a0 = center - effect // 2
        a1 = a0 + effect
        if not (0 < a0 < 1024 and 0 < a1 < 1024):
            raise ValueError("Potential probability out of range")
        coin = _block(key, b"potential", t, 1)[0]
        ys = int(coin < a0), int(coin < a1)
        feedback = _feedback(key, t, case, ys, mood, favored, forced)
        rows.append(_Day(context, allowed, request, refusal, offer, a0 / 1024, a1 / 1024,
                         *ys, feedback))
    return _Person(uid, case.code, case.channel == "clear", tuple(rows))


def _people(split: str, preregistered: bool = False) -> tuple[_Person, ...]:
    if split != "dev" and preregistered is not True:
        raise PermissionError("Not released")
    return _materialize(split)


@lru_cache(maxsize=3)
def _materialize(split: str) -> tuple[_Person, ...]:
    domain, count, horizon, cases = _catalog(split)
    people = (_person(domain, case, i, horizon) for case in cases for i in range(count))
    return tuple(sorted(people, key=lambda person: person.uid))

