"""Forward mass replay of cross-stage exchanges, with physical source indices."""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
from itertools import product
from math import comb, prod

from .root import K, H, LB, RHO, need
from .route import (BITS, PAIR, TRIPLE, TABLE, T, R, I, code, k, mass, common, prefix,
                    shares, output_spec, split, tail_joint)


def preliminary(chosen, x, v_pref, beta):
    """Split each actual (Y,U,V) cell, giving priority to single V=Y cases."""
    slots = {}
    deficits = []
    for y in BITS:
        z = 1-y
        p = {uv: chosen[x, y, uv[0]]*mass(3, v_pref, uv[1]) for uv in PAIR}
        remain = max(beta[x, y], p[y, y])
        if remain > beta[x, y]:
            deficits.append((y, remain-beta[x, y]))
        for u, v in [(y, y), (z, y), (y, z), (z, z)]:
            a = min(remain, p[u, v])
            if a:
                slots[y, u, v, True] = a
            if p[u, v] != a:
                need(y != u or y != v, "mixed route impossible")
                slots[y, u, v, False] = p[u, v]-a
            remain -= a
        need(remain == 0)
    need(len(deficits) <= 1)
    return slots, deficits


@lru_cache(None)
def valid_schedule(at_two, roles):
    """Complete every syntactically possible tail, including deferred extras.

    The prefix has already delivered 11,10,9 at T-6 and 8 at T-3.
    Each early exchange sends 7 and one additional *real* item.
    """
    for second in (None, roles[1], 2):
        at_one = (roles[0],) if second is None else (roles[0], second)
        remaining = 2 if second == roles[1] else roles[1]
        extras = [1] if second is not None else [1, 2]
        for extra in (None, *extras):
            at_zero = (remaining,) if extra is None else (remaining, extra)
            groups = [(6, (11, 10, 9)), (3, (8,)), (2, at_two), (1, at_one), (0, at_zero)]
            used = [d for _, sources in groups for d in sources]
            groups.append((-1, tuple(set(range(1, 12))-set(used))))
            need(sorted(d for _, sources in groups for d in sources) == list(range(1, 12)))
            need(all(1 <= d-c <= 5 for c, sources in groups for d in sources), groups)
    return True


def replay(slots, x, s, excess, beta, tail_pref):
    """Debit from disjoint real cells, credit to the delivered branch and tail."""
    t = 1-s
    p = tail_joint(tail_pref)
    need(min(p.values()) >= LB)
    before = {(key, pair): value*p[pair] for key, value in slots.items() for pair in PAIR}
    out = defaultdict(K)
    # out state = (observable label, ordered values of the future positions).
    def deposit(weight, word, pair, single, take=None):
        y, u, v, _ = word
        labels, sources = list(pair), [6, 5]
        if take is not None:
            need(not single and labels[take] != y)
            delivered = (7, sources[take])
            labels[take], sources[take] = v, 3
        elif single:
            delivered = (7,)
        else:
            need(y != u or y != v)
            delivered = (7, 4 if u != y else 3)
        valid_schedule(delivered, tuple(sources))
        out[y if single else 2, tuple(labels)] += weight

    def debit(pair, amount, kind, take):
        # All candidates here are known by the end of T-3.
        need(amount > 0)
        for key in list(slots):
            y, u, v, single = key
            if kind == "gap":
                if not (single and y == u == v == s):
                    continue
            elif kind == "substitute":
                if not (single and v == y == t):
                    continue
            else:
                need(kind == "restore")
                if single or y != t:
                    continue
            used = min(amount, before[key, pair])
            if used:
                before[key, pair] -= used
                deposit(used, key, pair, kind == "restore", take)
                amount -= used
            if not amount:
                break
        need(amount == 0, "infeasible exchange", pair, kind, amount)

    # 1. Each mixed Z contributes half of the excess.
    for pair in ((s, t), (t, s)):
        debit(pair, excess/2, "gap", pair.index(t))
    # 2. Take from ss, using the vacant position that produces the desired pair.
    for pair in ((s, t), (t, s)):
        debit((s, s), excess*(p[pair]+p[t, t]/2), "substitute", pair.index(t))
    debit((s, s), excess*(1-p[s, s]), "restore", None)
    # 3. Refill tt symmetrically.
    for pair in ((s, t), (t, s)):
        debit(pair, excess*p[t, t]/2, "substitute", pair.index(s))
        debit(pair, excess*p[t, t]/2, "restore", None)

    for (word, pair), value in before.items():
        need(value >= 0)
        if value:
            deposit(value, word, pair, word[-1])
    theta = 1+excess/beta[x, s]
    need(1 < theta <= RHO)
    mixed = sum(slots.values())-beta[x, t]-beta[x, s]
    for pair in PAIR:
        pp = theta*p[pair]-((theta-1)/2 if pair[0] != pair[1] else 0)
        need(out[s, pair] == beta[x, s]*pp, "wrong elevated law", pair)
        need(out[t, pair] == beta[x, t]*p[pair], "wrong other law")
        need(out[2, pair] == mixed*p[pair], "wrong joint mixed law")
    return theta


def tail_recheck(theta):
    """Build the *joint rates* at the observed theta, then verify on all corners."""
    left, right = map(k, TABLE["tail"])
    alpha = dict.fromkeys(BITS, left)
    beta = {(x, y): LB if x == y else right for x, y in PAIR}
    w = (theta-1)/(RHO-1)
    need(0 <= w <= 1)
    for y, u in PAIR:
        pref = (0, y, u)
        p = tail_joint(pref)
        splits = []
        for num, scale in enumerate((K(1), RHO)):
            joint = {pair: scale*v-((scale-1)/2 if pair[0] != pair[1] else 0)
                     for pair, v in p.items()}
            record = TABLE["B"+code((*pref, num))]
            splits.append(split(joint, 2, u, alpha, beta, record))
        joint = {pair: theta*v-((theta-1)/2 if pair[0] != pair[1] else 0)
                 for pair, v in p.items()}
        held = {key: (1-w)*splits[0][key] + w*splits[1][key] for key in TRIPLE}
        rem = [K(), K()]
        for a, b, z in TRIPLE:
            avail = joint[a, b]*mass(2, u, z)
            kept = held[a, b, z]
            need(0 <= kept <= avail)
            if a == b == z:
                need(kept == avail)
            rem[int(a+b+z >= 2)] += avail-kept
        need(min(rem) >= shares(sum(rem), H[1])[0])
        for a in BITS:
            need(sum(held[a, b, z] for b, z in PAIR) == alpha[a])
            for b, v in PAIR:
                need(held[a, b, b]*mass(1, v, b) <= beta[a, b] <=
                     sum(held[a, b, z] for z in BITS))


def law(alpha, beta, total, day):
    joint = output_spec(alpha, beta, total)
    mixed = joint.pop(2)
    for y, p in enumerate(shares(mixed, H[day])):
        joint[2, y] = p
    need(sum(joint.values()) == total)
    need(all(p >= 0 for p in joint.values()))
    return joint


def public_support():
    """Counts of observable histories before and after uniform same-day shuffling."""
    def report(k):
        return (2, 1) if k == 2 else (1, k)
    prefix_mass = {}
    for s in T:
        cells = law(*common(s), T[s], 3)
        for (a, b), p in cells.items():
            prefix_mass[(3, s), report(a), report(b)] = p
            inverse = law(*common(3-s), T[3-s], 3)
            switch = lambda x: 1-x if x < 2 else 2
            need(p == inverse[switch(a), switch(b)], "front sign symmetry")
    for j in I:
        for late in (False, True):
            total = I[j] if late else R[j]-I[j]
            for b, v in enumerate(shares(total, H[4]*(H[3] if late else 1))):
                pattern = ((0, 0), report(b)) if late else (report(b), (0, 0))
                prefix_mass[((4, j), *pattern)] = v
    need(sum(prefix_mass.values()) == 1)
    a, b = map(k, TABLE["tail"])
    final = law(dict.fromkeys(BITS, a), {(i, j): LB if i == j else b for i, j in PAIR}, K(1), 1)
    full = {(*pref, report(u), report(v)): m*p for pref, m in prefix_mass.items()
            for (u, v), p in final.items() if m and p}
    need(sum(full.values()) == 1)
    ordered = sum(prod(comb(n, j) for n, j in trace) for trace in full)
    return dict(count_histories=len(full), ordered_histories=ordered)


def audit():
    branches = swaps = endpoints = 0
    unique = {}
    for bits in product(BITS, repeat=4):
        pref = (0, *bits)
        joint, _ = prefix(pref)
        table = TABLE["A"+code(pref)]
        for s, p in joint.items():
            alpha, beta = common(s)
            for u in BITS:
                f = split(p, 4, u, alpha, beta, table[s][u+1])
                for x, y in PAIR:
                    z = 1-y
                    inc = f[x, y, y]*H[3]-beta[x, y]
                    other = sum(f[x, z, a] for a in BITS)
                    need(inc <= (RHO-1)*beta[x, y])
                    need(min(other-beta[x, z], beta[x, z], other*(1-H[3])) >= 6*inc)
                for x, v in PAIR:
                    slots, deficits = preliminary(f, x, v, beta)
                    branches += 1
                    need(sum(slots.values()) == alpha[x])
                    if not deficits:
                        for y in BITS:
                            need(sum(w for (b, _, _, one), w in slots.items() if b == y and one) == beta[x, y])
                        continue
                    (bad, excess), = deficits
                    for tail_pref in PAIR:
                        theta = replay(slots, x, bad, excess, beta, tail_pref)
                        unique[theta.num, theta.den] = theta
                        swaps += 1
                        endpoints += int(theta == RHO)
    need(0 < endpoints < swaps)
    for theta in unique.values():
        tail_recheck(theta)
    print(dict(branches=branches, replays=swaps, tight=endpoints,
               theta=len(unique), schedules=valid_schedule.cache_info().currsize,
               **public_support()))


if __name__ == "__main__":
    audit()
