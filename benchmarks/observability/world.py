"""R31 sealed design. Inspect only once the external registration is secured."""
from __future__ import annotations

from hashlib import sha256, shake_256
from struct import unpack
from typing import NamedTuple

from .api import BUDGETS, MAX_DELAY, QUERY


class Case(NamedTuple):
    code: str
    shape: str
    amplitude: int
    speed: int
    low: int
    high: int
    channel: str
    gate: str
    clues: str
    valid: bool = True


def _catalog(split, preregistered=False):
    if split == "dev":
        return b"7c8d342ab025a31a5f2dev", 4, (
            Case("a0", "level", 164, 0, 1024, 1024, "fixed", "open", "clean"),
            Case("a1", "level", 96, 0, 704, 832, "slope", "open", "normal"),
            Case("a2", "none", 0, 0, 128, 896, "slope", "mixed", "poor"),
            Case("a3", "change", 120, 1, 704, 832, "slope", "mixed", "normal"),
            Case("a4", "wave", 128, 2, 128, 896, "switch", "mixed", "poor"),
            Case("a5", "level", 192, 0, 128, 896, "mirror", "open", "normal"),
            Case("a6", "gate", 0, 2, 128, 896, "mirror", "early", "poor"),
            Case("a7", "jump", 144, 0, 704, 832, "slope", "open", "normal", False),
        )
    if split != "test":
        raise ValueError("Unknown partition")
    if preregistered is not True:
        raise PermissionError("R31 holdout release required")
    return b"d5be64092a14f16ca12c3441fbd3fd1e", 20, (
        Case("b0", "level", 240, 0, 1024, 1024, "fixed", "open", "clean"),
        Case("b1", "level", 64, 0, 768, 768, "fixed", "mixed", "normal"),
        Case("b2", "level", 176, 0, 640, 928, "slope", "mixed", "poor"),
        Case("b3", "none", 0, 0, 128, 896, "slope", "open", "normal"),
        Case("b4", "change", 112, 1, 768, 768, "fixed", "mixed", "normal"),
        Case("b5", "change", 178, 2, 128, 896, "switch", "mixed", "poor"),
        Case("b6", "wave", 160, 2, 640, 928, "slope", "open", "normal"),
        Case("b7", "level", 208, 0, 128, 896, "mirror", "open", "normal"),
        Case("b8", "gate", 0, 2, 128, 896, "mirror", "early", "poor"),
        Case("b9", "none", 0, 0, 640, 928, "slope", "mixed", "poor"),
        Case("b10", "jump", 200, 0, 640, 928, "slope", "mixed", "poor", False),
        Case("b11", "level", 128, 0, 768, 768, "broken", "mixed", "normal", False),
    )


def _words(key, index):
    raw = shake_256(b"r31/draw/" + key + index.to_bytes(4, "big")).digest(40)
    return tuple(x >> 6 for x in unpack(">20H", raw))


def _means(case, person, t, mirror):
    direction = 1 if person[0] < 512 else -1
    center = 512 + (person[1] >> 4) - 32
    effect = case.amplitude + (person[2] >> 5) - 16
    if case.shape == "change":
        hinge = 128 + (person[3] >> 4) - 32
        effect = max(-effect, min(effect, case.speed * (hinge - t)))
    elif case.shape == "none":
        effect = 0
    elif case.shape == "wave":
        center += case.speed * (abs(t - 128) - 64)
    elif case.shape == "gate":
        effect = case.speed * max(0, t - 160)
    elif case.shape == "jump":
        if t >= 216 + (person[3] >> 5):
            effect = -effect
    effect *= direction * mirror
    return center - effect, center + effect


def _measurement(case, person, t, action, means, tape):
    """Return selected potential result, inclusion and conditional probabilities."""
    u = means[action]
    draw = tape[4+action]
    if case.channel == "mirror":
        # P(record 1)=P(record 0)=160/1024, independent of the chosen margin.
        # Unrecorded positives supply the remaining u-160 units of mass.
        result = int(draw < 160 or 320 <= draw < 160 + u)
        return result, draw < 320, (160 / (1024 - u), 160 / u)
    fav = int(person[5] < 512)
    if case.channel == "switch":
        fav ^= (t // 48) % 2
    high, low = case.high, case.low
    if case.channel == "broken":
        high, low = 960, 96
    zero, one = (low, high) if action == fav else (high, low)
    result = int(draw < u)
    return result, tape[6] < (zero, one)[result], (zero/1024, one/1024)


def _notice(case, day, y, tape):
    if case.clues == "clean":
        return dict(day=day+1, y=y, sources=[day], hint=day)
    arrival = day + 1 + tape[7]*5//1024
    pool = list(range(max(0, arrival - MAX_DELAY), arrival))
    pool.remove(day)
    pool.sort(key=lambda i: (tape[12 + arrival - 1 - i], i))
    n = tape[8] * 5 // 1024 if case.clues == "normal" else 2 + tape[8] * 3 // 1024
    decoys = pool[:n]
    hint = None
    if tape[9] >= 192:
        if not decoys or tape[10] < (768 if case.clues == "normal" else 160):
            hint = day
        else:
            hint = decoys[tape[11] * len(decoys) // 1024]
    return dict(day=arrival, y=y, sources=sorted([day, *decoys]), hint=hint)


def _build(case, key, mirror, budget):
    person = _words(key, QUERY + 1)
    pending = []
    days = []
    private = []
    for t in range(QUERY):
        tape = _words(key, t)
        p = 256 + 128 * ((t // 17 + person[4] + tape[1] % 3) % 5)
        if case.gate == "mixed":
            permit = tape[0] < (384 if 80 <= t < 144 else 832)
        elif case.gate == "early":
            permit = t < 160
        else:
            permit = True
        action = int(tape[2] < p)
        q = budget if permit else 0.
        means = _means(case, person, t, mirror)
        y, sent, rates = _measurement(case, person, t, action, means, tape)
        verified = y if tape[3] < q*1024 else None
        days.append(dict(day=t, p=p/1024, authorized=True, action=action, can_verify=permit,
                         q=q, verified=verified))
        report = _notice(case, t, y, tape) if sent else None
        if sent and report["day"] <= QUERY:
            order = sha256(b"r31/arrival/" + key + t.to_bytes(4, "big")).digest()
            pending.append((report["day"], order, t, report))
        private.append((means, y, rates, report))
    pending.sort()
    observations = dict(query=QUERY, max_delay=MAX_DELAY, drift=case.speed/1024,
                        r_min=case.low/1024, r_max=case.high/1024,
                        days=days, reports=[r for _, _, _, r in pending])
    endpoint = _means(case, person, QUERY, mirror)
    hidden = dict(endpoint=endpoint, rows=private, origins=[t for _, _, t, _ in pending])
    return observations, hidden


def _plan(split, preregistered):
    domain, n, cases = _catalog(split, preregistered)
    plan = []
    for case in cases:
        for i in range(n):
            key = sha256(domain + b"/" + case.code.encode("ascii") + i.to_bytes(4, "big")).digest()
            cluster = sha256(b"r31/cluster/" + key).hexdigest()[:24]
            for mirror in ((1, -1) if case.channel == "mirror" else (1,)):
                uid = sha256(b"r31/person/" + key + bytes([mirror + 1])).hexdigest()[:24]
                for j, budget in enumerate(BUDGETS):
                    order = sha256(b"r31/order/" + uid.encode("ascii") + bytes([j])).digest()
                    plan.append((order, case, key, mirror, cluster, uid, budget))
    return sorted(plan, key=lambda r: r[0])


def _observations(split, preregistered=False):
    for _, case, key, mirror, cluster, uid, budget in _plan(split, preregistered):
        observation, hidden = _build(case, key, mirror, budget)
        u0, u1 = hidden["endpoint"]
        meta = dict(cluster=cluster, uid=uid, scene=case.code, valid=case.valid, budget=budget,
                    delta=(u1-u0)/1024, u0=u0/1024, u1=u1/1024,
                    n_verified=sum(row["verified"] is not None for row in observation["days"]),
                    n_eligible=sum(row["can_verify"] for row in observation["days"]),
                    n_reports=len(observation["reports"]))
        yield meta, observation
