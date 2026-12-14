"""Reconstruct the first two rounds from the numerical seeds alone."""
from collections import defaultdict, deque
from hashlib import sha256
from itertools import product
from math import prod
from pathlib import Path
import json

from .algebra import SEED_UNIT, check, environment
from .flow import BITS, LETTERS, primal

TRIPLE = tuple(product(BITS, repeat=3))
GROUPS = ("peak", "inner", "single", "empty")
SEEDS = {
    2: "c0c8a5ca98400ca34700807a582763f57e610e333e12b1b342f29f821a40c601",
    3: "3902f39589b7e4ffae4ea493dfa3d09bedb62cb6e89bd85efca8e9705988b63b",
    4: "a4313cdf5f8b0152c1bbc36a46baab59c9ffa302aa80b6e7ffeca09b466ec906",
}


def digits(items):
    return "".join(str(i) for i in items)


def unique(pairs):
    data = dict(pairs)
    check(len(data) == len(pairs))
    return data


def load(w):
    folder = Path(__file__).resolve().parents[1]/"continued_delay"
    result, fingerprint = {}, sha256()
    for group in ("front", *GROUPS):
        raw = (folder/f"{group}{w}.json").read_bytes().replace(b"\r\n", b"\n")
        result[group] = json.loads(raw, object_pairs_hook=unique)
        fingerprint.update(group.encode()+b"\0"+sha256(raw).digest())
    print("seeds", w, fingerprint.hexdigest(), flush=True)
    check(fingerprint.hexdigest() == SEEDS[w], "unreviewed seed version")
    return result


def probability(h, ages, prefs, word):
    return prod(h[d] if v == q else 1-h[d] for d, q, v in zip(ages, prefs, word, strict=True))


def distribution(h, ages, fav):
    out = defaultdict(int)
    for word in product(BITS, repeat=len(ages)):
        out[sum(word)] += probability(h, ages, fav, word)
    check(sum(out.values()) == 1 and min(out.values()) > 0)
    return out


def prefix(w, raw):
    R, h = environment(w, raw[5])
    rho, a, b, c0, c1, t0, t1, r1, r2, q1, seed, *eta = [R(x, SEED_UNIT) for x in raw]
    q2 = (1-2*(t0+t1+r1+q1)-r2)/2
    check(len(eta) == 32 and min(q2, rho, b) > 0 and R(-8, SEED_UNIT) < q2-seed < R(8, SEED_UNIT))
    low = prod(1-h[d] for d in range(8, 13))
    high = prod(h[d] for d in range(8, 13))
    width = high-low
    check(low > 0 and width > 0)
    peak = []
    for extreme, c in ((low, c0), (high, c1)):
        u = (extreme*SEED_UNIT)/raw[5]
        check(u*t0 == extreme)
        peak.append((u, 1-u-c, c))
    inner = (1-a-b)/2, a, (1-a+b)/2
    vertices = {"peak": peak, "inner": (inner, inner[::-1]),
                "single": ((rho, 1-rho), (1-rho, rho)), "empty": ((R(1),),)}
    for family in vertices.values():
        check(all(sum(v) == 1 and min(v) > 0 for v in family))
    public = {(size, j): v for size, masses in (
        (3, (t0, t1, t1, t0)), (4, (0, r1, r2, r1)), (5, (0, q1, q2, q2, q1)))
        for j, v in enumerate(masses) if v}
    check(len(public) == 11 and sum(public.values()) == 1)
    # Use the unnormalized width factor throughout to avoid dividing by B-A.
    for original in product(BITS, repeat=5):
        flipped = original[0]
        bits = tuple(f ^ flipped for f in original)
        index = int(digits(bits[1:]), 2)
        raw_mass = defaultdict(int)
        for word in product(BITS, repeat=5):
            v = probability(h, (12, 11, 10, 9, 8), original, word)
            row = tuple(x ^ flipped for x in word)
            raw_mass[sum(row[:3]), sum(row[3:])] += v
        check(sum(raw_mass.values()) == 1)
        supply, observed = {}, defaultdict(int)
        for s in range(4):
            if s in (0, 3):
                same = raw_mass[s, 0 if s == 0 else 2]
                weights = (t0*(high-same), t0*(same-low))
                basis = peak
            else:
                x = eta[2*index+s-1]
                weights = (width*x, width*(t1-x))
                basis = vertices["inner"]
            check(min(weights) >= 0 and sum(weights) == width*public[3, s])
            for t in LETTERS:
                held = sum(x*v[2-t if s >= 2 else t] for x, v in zip(weights, basis, strict=True))
                excess = raw_mass[s, t]*width-held
                check(held > 0 and excess >= 0 and (excess == 0) == (s+t in (0, 5)))
                observed[3, s] += held
                if excess:
                    supply[s, t] = excess
        demand = {}
        for (length, j), p in public.items():
            if length == 4:
                for marker in LETTERS:
                    demand[4, j, marker] = p*width*(rho if marker < 2 else 1-2*rho)
            elif length == 5:
                demand[5, j, 0] = p*width
        limits = {}
        for s, t in supply:
            for i in BITS:
                j = s+i
                if 0 <= t-i <= 1 and (4, j) in public:
                    limits[(s, t), (4, j, t-i)] = limits[(s, t), (4, j, 2)] = 1
            limits[(s, t), (5, s+t, 0)] = 1
        check(len(supply) == 10)
        flow, cut = primal(supply, demand, limits, strict=True)
        check(flow is not None, cut)
        residue = defaultdict(int)
        for ((s, t), (size, j, _)), v in flow.items():
            check(0 <= j-s <= size-3 and 0 <= t+s-j <= 5-size)
            observed[size, j] += v
            residue[size, j, t+s-j] += v
        for (size, j), p in public.items():
            check(observed[size, size-j if flipped else j] == width*p)
            if size == 4:
                check(all(rho*p*width <= residue[size, j, s] <= (1-rho)*p*width for s in BITS))
    return R, h, vertices, public


def law(R, h, group, data, vertices):
    r = len(vertices[0])-1
    def flip(key):
        e, j, *letters = key
        return (e, r+e-j, *(1-z if z != 2 else 2 for z in letters))
    targets, paths = {}, {}
    for e in range(4):
        for j in range(r+e+1):
            if e and j in (0, r+e):
                continue
            target = e, j
            if e >= 2:
                canonical = target if group == "peak" else min(target, flip(target))
                targets[target] = R(data["W"][digits(canonical)], SEED_UNIT)
                continue
            paths[target] = {}
            for tail in product(LETTERS, repeat=3-e):
                key = (e, j, *tail)
                canonical = key if group == "peak" else min(key, flip(key))
                mass = R(data["g"][digits(canonical)], SEED_UNIT)
                if group == "peak" and not any(key):
                    mass = vertices[0][0]*prod(1-h[d] for d in (5, 6, 7))
                    check(mass == vertices[1][0]*prod(h[d] for d in range(1, 8)))
                check(mass > 0)
                paths[target][tail] = mass
            targets[target] = sum(paths[target].values())
    pivot = {(3, 1)}
    if group != "peak":
        pivot.add(flip((3, 1)))
    mass = (1-sum(v for k, v in targets.items() if k not in pivot))/len(pivot)
    targets.update({k: mass for k in pivot})
    check(min(targets.values()) > 0 and sum(targets.values()) == 1)
    if group != "peak":
        for key, v in targets.items():
            check(targets[flip(key)] == v)
        for key, table in paths.items():
            for tail, v in table.items():
                k = flip(key+tail)
                check(paths[k[:2]][k[2:]] == v)
    return targets, paths


def second(R, h, p, pref, seeds, targets):
    """Recover corrections using the imbalance of every tree edge cut."""
    mass = {(s, *word): v*probability(h, (7, 6, 5), pref, word)
            for s, v in enumerate(p) for word in TRIPLE}
    check(sum(mass.values()) == 1)
    delta = {**mass, **{k: -v for k, v in targets.items()}}
    ends, weights = {}, {}
    adj = defaultdict(list)
    for raw, number in sorted(seeds.items()):
        word = tuple(map(int, raw))
        cell, choice = word[:4], word[4]
        check(len(word) == 5 and cell in mass and 0 <= choice < 8)
        s, *xyz = cell
        sent = [j for j in range(3) if choice & (1 << j)]
        pending = tuple(z for j, z in enumerate(xyz) if j not in sent)
        col = (len(sent), s+sum(xyz[j] for j in sent))
        check(col in targets and len(pending)+len(sent) == 3)
        ends[raw] = cell, col, pending
        weights[raw] = R(number, SEED_UNIT)
        adj[cell].append(raw)
        adj[col].append(raw)
        delta[cell] -= weights[raw]
        delta[col] += weights[raw]
    tree, used = defaultdict(set), set()
    seen, queue = {(0, 0)}, deque([(0, 0)])
    while queue:
        u = queue.popleft()
        for key in adj[u]:
            a, b, _ = ends[key]
            v = b if u == a else a
            if v not in seen:
                used.add(key)
                tree[u].add(v)
                tree[v].add(u)
                seen.add(v)
                queue.append(v)
    check(seen == set(delta) and len(used) == len(delta)-1 and sum(delta.values()) == 0)
    for key in used:
        a, b, _ = ends[key]
        vertices, queue = set(), [a]
        while queue:
            v = queue.pop()
            if v not in vertices:
                vertices.add(v)
                queue.extend(tree[v]-{b})
        weights[key] += sum(delta[u] for u in vertices)
    check(min(weights.values()) > 0)
    for v, t in {**mass, **targets}.items():
        check(sum(weights[edge] for edge in adj[v]) == t)
    result = defaultdict(lambda: defaultdict(int))
    for key, value in weights.items():
        _, col, pending = ends[key]
        result[col][pending] += value
    check(set(result) == set(targets))
    return result
