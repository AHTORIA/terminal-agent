"""Exact forward filtering for the R35 verification chains and source calendars."""
from __future__ import annotations

from fractions import Fraction as F
from itertools import product

BASE = ((10, 7, 3), (9, 8, 4), (6, 2), (5, 1))


def need(ok, *reason):
    if not ok:
        raise ArithmeticError(reason)


def simulate(chain, peak, corners):
    # Hidden state = actual pending date and its bit. Group by the complete
    # visible prefix to compute the true posterior, without using future bits.
    pending = {(): (None, None, {None: F(1)})}
    for d, bit in zip(chain, corners, strict=True):
        h = F(1, 2) + max(F(0), peak-F(d, 64))
        q = h if bit else 1-h
        next_states = {}
        for visible, (prior, bounds, actual) in pending.items():
            total = sum(actual.values())
            if prior is None:
                need(set(actual) == {None})
                next_states[visible] = (d, (1-h, h), {1: total*q, 0: total*(1-q)})
                continue
            need(1 <= prior-(d-1) <= 5, "late report")
            p = actual[1]/total
            lo, hi = bounds
            need(0 < lo <= p <= hi < 1 and 0 < q < 1, "posterior bounds")
            joint = {(1, 0): (p-lo)/(p*(1-q)), (0, 1): (hi-p)/((1-p)*q)}
            need(all(0 <= z <= 1 for z in joint.values()), "bad dispatch", chain, peak, visible)
            pair = F(0)
            for x in (0, 1):
                alone = {}
                for y in (0, 1):
                    mass = actual[x]*(q if y else 1-q)
                    sent = joint.get((x, y), 0)*mass
                    alone[y] = mass-sent
                    pair += sent
                need(sum(alone.values()) == total*(lo if x else 1-hi))
                next_box = ((1-h, h*hi/lo) if x else (1-h*(1-lo)/(1-hi), h))
                next_states[(*visible, (d-1, x))] = (d, next_box, alone)
            need(pair == total*(hi-lo))
            if pair:
                next_states[(*visible, (d-1, 2))] = (None, None, {None: pair})
        need(sum(sum(x.values()) for _, _, x in next_states.values()) == 1)
        pending = next_states
    law = {}
    for path, (prior, _, coins) in pending.items():
        need(prior is None or prior <= 4, "missed deadline")
        law[path] = sum(coins.values())
    return law


def validate(chains, peak):
    size = 0
    support = 1
    for chain in chains:
        if not chain:
            continue
        baseline = simulate(chain, peak, (0,)*len(chain))
        support *= len(baseline)
        for bits in product((0, 1), repeat=len(chain)):
            need(simulate(chain, peak, bits) == baseline, "different transcript")
            size += 1
    return size, support


def all_calendars():
    """Without probabilities, enumerate complete paths incl. mandatory extra slots."""
    fronts = []
    # Four reports at the first epoch, then one mandatory residue.
    for early in (7, 8):
        for at in ([3, 2] if early == 8 else [3]):
            for extra in [None, *range(4, at, -1)]:
                send = [15-early] if extra is None else [15-early, extra]
                fronts.append(({6: [9, 10, 11, early], at: send}, (6, 5)))
    # Three reports, then a singleton at distance 3.
    for extra in (None, 4, 3, 6, 5):
        roles = tuple(3 if d == extra else d for d in (6, 5))
        fronts.append(({6: [9, 10, 11], 3: [8], 2: ([7] if not extra else [7, extra])}, roles))
    # Three reports, then a pair at distance 3.
    for e in (7, 4):
        for take in (False, True):
            fronts.append(({6: [9, 10, 11], 3: [8, e], 2: [11-e]+[3]*int(take)}, (6, 5)))
    all_paths = set()
    for front, (x, y) in fronts:
        for extra in (None, y, 2):
            remaining = y if extra != y else 2
            for end in ((None, 1, 2) if extra is None else (None, 1)):
                horizon = {**front, 1: [x]+([extra] if extra else []), 0: [remaining]+([end] if end else [])}
                delivered = [d for rows in horizon.values() for d in rows]
                horizon[-1] = sorted(set(range(1, 12))-set(delivered))
                need(sorted(d for rows in horizon.values() for d in rows) == list(range(1, 12)))
                need(all(1 <= d-c <= 5 for c, records in horizon.items() for d in records))
                all_paths.add(tuple(sorted((d, c) for c, records in horizon.items() for d in records)))
    need(len(all_paths) == 112)
    return len(all_paths)


def main():
    checks = 0
    histories = []
    for g in range(1, 12):
        selected = tuple(tuple(d for d in chain if d < g) for chain in BASE)
        need(sorted(d for c in selected for d in c) == list(range(1, g)))
        count, support = validate(selected, F(g, 64))
        checks += count
        histories.append(support)
    extra = validate(((11, *BASE[0]), *BASE[1:]), F(91, 512))
    print(dict(chains=checks, joint_support_by_g=histories, alternative=extra, calendars=all_calendars()))


if __name__ == "__main__":
    main()
