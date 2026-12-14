"""Exact R35 certificates for continued collection at w=2,3,4.

Only Python's standard library is needed. Coordinates are seeds, not a
floating feasibility claim. Conservation equations are imposed algebraically.
Every strict comparison is on integer bounds rounded outwards.
"""
from collections import defaultdict, deque
from functools import lru_cache
from itertools import product
import json
from math import prod
from pathlib import Path

if not __debug__:
    raise RuntimeError("Do not use -O: this checker uses assertions.")

BASE = Path(__file__).resolve().parent
UNIT = 10**32
SCALE = 10**11
D = (0, 1)
B = (0, 1, 2)  # 2 is a mixed pair, swapping signs keeps 2
PAIR = tuple(product(D, repeat=2))
TRIPLE = tuple(product(D, repeat=3))
STATS = defaultdict(int)


class Box:
    """Integer interval [lo/UNIT, hi/UNIT], closed at both ends."""
    __slots__ = ("lo", "hi")

    def __init__(self, lo, hi=None):
        self.lo = lo
        self.hi = lo if hi is None else hi
        assert type(lo) is int and type(self.hi) is int and self.lo <= self.hi

    @staticmethod
    def wrap(x):
        return x if isinstance(x, Box) else Box(x * UNIT)

    def __add__(self, other):
        rhs = Box.wrap(other)
        return Box(self.lo + rhs.lo, self.hi + rhs.hi)

    __radd__ = __add__

    def __neg__(self):
        return Box(-self.hi, -self.lo)

    def __sub__(self, x):
        return self + -x

    def __rsub__(self, x):
        return -self + x

    def __mul__(self, other):
        rhs = Box.wrap(other)
        a, b = self.lo, self.hi
        c, d = rhs.lo, rhs.hi
        v = a*c, a*d, b*c, b*d
        return Box(min(v) // UNIT, -(-max(v) // UNIT))

    __rmul__ = __mul__

    def __truediv__(self, other):
        rhs = Box.wrap(other)
        assert rhs.lo > 0
        return self * Box(UNIT**2 // rhs.hi, -(-UNIT**2 // rhs.lo))

    def __rtruediv__(self, x):
        return Box.wrap(x) / self


ZERO = Box(0)
ONE = Box(UNIT)


def positive(x):
    assert x.lo > 0, ("not strictly positive", x.lo, x.hi)
    STATS["positive"] += 1
    return x


def constructed_equal(x, y):
    # Diagnostic for identities derived in R35_CONTINUED. Never used to
    # accept a free equality by numerical tolerance.
    assert (x-y).lo <= 0 <= (x-y).hi


def scalar(z):
    assert type(z) is int and 0 <= z <= SCALE
    return Box(z * (UNIT // SCALE))


def read(group, w):
    return json.loads((BASE / f"{group}{w}.json").read_text(encoding="ascii"))


def root(w):
    """Isolate the unique root by evaluating the integer product contrast."""
    step = UNIT // 64
    lo = UNIT//2 + (12-w)*step
    hi = lo + step

    def contrast(m):
        h = [m - abs(i-w)*step for i in range(13)]
        return prod(h[1:]) - UNIT**4 * prod(UNIT-x for x in h[5:])

    assert contrast(lo) < 0 < contrast(hi)
    while lo+1 < hi:
        mid = (lo+hi)//2
        if contrast(mid) < 0:
            lo = mid
        else:
            hi = mid
    assert contrast(lo) < 0 <= contrast(hi)
    return [Box(lo-abs(i-w)*step, hi-abs(i-w)*step) for i in range(13)]


def count(h, ages, favored):
    mass = [ONE]
    for d, y in zip(ages, favored, strict=True):
        p = h[d] if y else 1-h[d]
        mass = [x*(1-p) + z*p for x, z in zip(mass+[ZERO], [ZERO]+mass)]
    return mass


def front(w, h):
    """Common law at H-7 and posterior segments for the second batch."""
    rate, mid, gap, c0, c1, t0, t1, r1, r2, q1, q2seed, *eta = map(scalar, read("front", w))
    assert len(eta) == 32
    q2 = (1-r2)/2 - (t0+t1+r1+q1)
    for a in (t0, t1, r1, r2, q1, q2, rate, 1-2*rate, gap):
        positive(a)
    # The printed seed is redundant. The normalized coordinate above is used.
    assert abs((q2-q2seed).lo) < 8*(UNIT//SCALE)
    low = prod(1-x for x in h[8:])
    high = prod(h[8:])
    positive(high-low)
    priors = {
        "peak": [(a/t0, 1-a/t0-c, c) for a, c in ((low, c0), (high, c1))],
        "inner": [((1-mid+t)/2, mid, (1-mid-t)/2) for t in (-gap, gap)],
        "single": [(rate, 1-rate), (1-rate, rate)],
        "empty": [(ONE,)]
    }
    for states in priors.values():
        for row in states:
            for a in row:
                positive(a)
            constructed_equal(sum(row), ONE)

    # Each sign of a single remaining report needs mass rate * R_j.
    # Matching the extra (*) capacity makes the total exactly R_j.
    capacities = {}
    for j, total in ((1, r1), (2, r2), (3, r1)):
        for z in D:
            capacities[4, j, z] = rate * total
        capacities[4, j, 2] = (1-2*rate)*total
    for j, total in ((1, q1), (2, q2), (3, q2), (4, q1)):
        capacities[5, j, 0] = total
    for ia, bits in enumerate(product(D, repeat=4)):
        p = count(h, (12, 11, 10), (0,)+bits[:2])
        q = count(h, (9, 8), bits[2:])
        supply = {}
        for s in range(4):
            if s in (0, 3):
                z = 0 if s == 0 else 2
                same = p[s]*q[z]
                # Each factor lies in [1-h_d,h_d] by construction.
                tau = (same-low)/(high-low)
                opposite = t0 * ((1-tau)*c0 + tau*c1)
                held = [same, t0-same-opposite, opposite]
            else:
                alpha = eta[2*ia+s-1]
                beta = t1-alpha
                positive(alpha)
                positive(beta)
                x, y = priors["inner"]
                held = [alpha*x[t]+beta*y[t] for t in B]
            if s >= 2:
                held.reverse()
            for t in B:
                positive(held[t])
                if s+t in (0, 5):
                    constructed_equal(p[s]*q[t], held[t])
                else:
                    supply[s, t] = positive(p[s]*q[t]-held[t])
        constructed_equal(sum(supply.values()), sum(capacities.values()))
        # All nonempty proper subsets. The full cut holds by normalization.
        choices = {}
        for s, t in supply:
            dst = {(5, s+t, 0)}
            for y in D:
                if t-y in D and 1 <= s+y <= 3:
                    dst |= {(4, s+y, t-y), (4, s+y, 2)}
            choices[s, t] = dst
        assert set.union(*choices.values()) == set(capacities)
        for mask in range(1, (1 << len(supply))-1):
            rows = [k for i, k in enumerate(supply) if mask >> i & 1]
            dst = set.union(*(choices[k] for k in rows))
            slack = sum(capacities[k].lo for k in dst) - sum(supply[k].hi for k in rows)
            assert slack > 0, ("front cut", ia, rows, slack)
            STATS["front cuts"] += 1
    return priors


def digits(seq):
    return "".join(map(str, seq))


def public(raw, states, h, peak):
    """Read a common output law. Fix one coordinate using the root and
    another (or a reflected pair) by normalization."""
    g, total = {}, {}
    r = len(states[0])-1
    for e in range(4):
        for j in range(r+e+1):
            if e and j in (0, r+e):
                continue
            if e <= 1:
                sublaw = {}
                for out in product(B, repeat=3-e):
                    code = (j,)+out
                    if not peak:
                        reflected = (r+e-j,)+tuple(1-x if x != 2 else 2 for x in out)
                        code = min(code, reflected)
                    mass = scalar(raw["g"][digits((e,)+code)])
                    if peak and e == 0 and code == (0, 0, 0, 0):
                        mass = states[0][0]*prod(1-x for x in h[5:8])
                    sublaw[out] = positive(mass)
                g[e, j] = sublaw
                total[e, j] = sum(sublaw.values())
            else:
                col = j if peak else min(j, r+e-j)
                total[e, j] = scalar(raw["W"][digits((e, col))])
    free = {(3, 1)} if peak else {(3, 1), (3, r+2)}
    part = (1 - sum(v for k, v in total.items() if k not in free)) / len(free)
    for k in free:
        total[k] = part
    for mass in total.values():
        positive(mass)
    constructed_equal(sum(total.values()), ONE)
    return g, total


def balance(raw, p, fav, h, total):
    """Move each (pending count, triple) to one public (e,j) column.
    Connected positive support lets a spanning tree absorb all rounding."""
    r = len(p)-1
    supply = {(s, f): prior*prod(h[7-i] if bit == fav[i] else 1-h[7-i]
                                 for i, bit in enumerate(f))
              for s, prior in enumerate(p) for f in TRIPLE}
    # Distinguish left and right nodes by the tuple type of the second field.
    assert not (supply.keys() & total.keys())
    remain = {**supply, **total}
    constructed_equal(sum(supply.values()), sum(total.values()))
    arcs = {}
    adjacent = defaultdict(list)
    for key in sorted(raw):
        s, y, x, z, m = map(int, key)
        assert 0 <= s <= r and y in D and x in D and z in D and m < 8
        f = (y, x, z)
        e = m.bit_count()
        j = s + sum(bit for i, bit in enumerate(f) if (m >> i) & 1)
        left = (s, f)
        right = (e, j)
        kept = tuple(bit for i, bit in enumerate(f) if not (m >> i) & 1)
        assert right in total
        arcs[key] = left, right, kept
        adjacent[left].append((right, key))
        adjacent[right].append((left, key))
    start = (0, 0)
    seen = {start}
    tree = []
    queue = deque([start])
    while queue:
        node = queue.popleft()
        for child, key in adjacent[node]:
            if child not in seen:
                tree.append((node, child, key))
                queue.append(child)
                seen.add(child)
    assert seen == remain.keys()
    solved = {}
    for node, child, key in tree:
        solved[key] = None
    for key, (left, right, _) in arcs.items():
        if key not in solved:
            mass = scalar(raw[key])
            solved[key] = mass
            remain[left] -= mass
            remain[right] -= mass
    for node, child, key in reversed(tree):
        solved[key] = remain[child]
        remain[node] -= remain[child]
    # Exact cancellation follows by equality of total supply and demand.
    constructed_equal(remain[start], ZERO)
    result = defaultdict(lambda: ZERO)
    for key, mass in solved.items():
        _, (e, j), kept = arcs[key]
        result[e, j, kept] += positive(mass)
        STATS["batch arcs"] += 1
    # In a peak branch the all-zero row has no other legal output.
    assert len(adjacent[0, (0, 0, 0)]) == 1
    assert adjacent[0, (0, 0, 0)][0][0] == (0, 0)
    return result


def batched(w):
    h = root(w)
    for group, states in front(w, h).items():
        peak = group == "peak"
        raw = read(group, w)
        g, totals = public(raw, states, h, peak)
        for ix, p in enumerate(states):
            for a, fav in enumerate(TRIPLE if peak else TRIPLE[:4]):
                tag = digits((ix, a))
                f = balance(raw["f"+tag], p, fav, h, totals)
                yield h, group, ix, a, f, raw["m"+tag], g, totals


@lru_cache(None)
def cuts(n, kind):
    """Close cell sets by their reachable (letter, hot/cold) unions."""
    signatures = {}
    for x, z, i in product(D, D, range(n+1)):
        if kind == "low" and x == z == 0:
            continue
        if kind == "high" and x == z == i == 0:
            continue
        # b=x sends x only. b=2 consumes one helper with sign 1-x.
        mask = 1 << (2*x+z+6*(i == n*z))
        if i != n*x:
            assert 0 <= i-1+x <= n-1
            mask |= 1 << (4+z+6*(i-1+x == (n-1)*z))
        # Alternative: send both mandates now, promote a helper of sign
        # g to be sent next. The remaining n-1 helpers stay available.
        if x != z:
            for g in D:
                if i != n*(1-g):
                    mask |= 1 << (4+g+6*(i == n*g))
        signatures[x, z, i] = mask
    unions = {0}
    for mask in signatures.values():
        unions.update([t | mask for t in unions])
    cases = []
    for t in sorted(unions-{0}):
        subset = tuple(k for k, mask in signatures.items() if mask & ~t == 0)
        cold = t & 63
        reachable = cold | (t >> 6)
        if len(subset) == len(signatures):
            # The full cut has exactly total capacity, including the
            # structurally zero 00 slot removed at either extreme.
            assert all(cold & (3 << (2*b)) for b in B)
            assert reachable | int(kind != "") == 63
            continue
        letters = tuple(((reachable >> (2*b)) & 3, bool(cold & (3 << (2*b))))
                        for b in B)
        cases.append((subset, letters))
    return tuple(signatures), cases


def tail(inp, n, hlast, target, kind=""):
    """Check the final two choices without seeing the last fresh bit."""
    assert set(inp) == set(product(D, D, range(n+1)))
    assert set(target) == set(product(B, repeat=2))
    target = target.copy()
    if kind == "low":
        # All x=z=0 inputs choose b=0 unconditionally, then output 0.
        fixed = sum(inp.pop((0, 0, i)) for i in range(n+1))
        constructed_equal(fixed, target[0, 0])
        target[0, 0] = ZERO
    elif kind == "high":
        # This sole all-zero input sends b=0. Its last stage uses
        # exactly hlast singleton probability under either last corner.
        fixed = inp.pop((0, 0, 0))
        need = target[0, 0]
        constructed_equal(fixed*hlast, need)
        target[0, 2] = positive(target[0, 2] - (fixed-need))
        target[0, 0] = ZERO
    else:
        assert not kind
    constructed_equal(sum(inp.values()), sum(target.values()))
    signatures, cases = cuts(n, kind)
    assert set(inp) == set(signatures)
    capacities = {}
    for b in B:
        for subset in range(4):
            fixed = sum((target[b, z] for z in D if subset >> z & 1), ZERO)
            available = (fixed + target[b, 2]).lo if subset else 0
            capacities[b, subset, True] = available
            capacities[b, subset, False] = min(available, (fixed/hlast).lo)
    STATS["tail networks"] += 1
    if kind:
        STATS[kind] += 1
    STATS["tail cuts"] += len(cases)
    for subset, letters in cases:
        supply = sum(inp[k].hi for k in subset)
        capacity = sum(capacities[(b,)+v] for b, v in enumerate(letters))
        assert capacity > supply, ("tail cut", n, kind, subset, letters, capacity-supply)


def first_letter(j, f, q, g, raw, corner, low):
    """At H-2 send the oldest mandatory bit alone or with one opposite.
    Solve one free mixed mass per sign from the public singleton totals."""
    earlier = defaultdict(lambda: ZERO)
    for y in D:
        raw_mass = {(x, z, i): positive(f[0, j, (y, x, z)]*q[i])
                    for x, z, i in product(D, D, B)}
        mixed = {}
        for x, z, i in raw_mass:
            if i == 2*y or (low and y == x == z == 0):
                continue
            key = digits((j,)+corner+(y, x, z, i))
            mixed[x, z, i] = scalar(raw[key])
        pivot = max(mixed)
        single = sum(g[y, x, z] for x, z in product(B, repeat=2))
        mixed[pivot] = sum(raw_mass.values()) - single - sum(
            v for k, v in mixed.items() if k != pivot)
        for (x, z, i), cell in raw_mass.items():
            if (x, z, i) in mixed:
                amount = positive(mixed[x, z, i])
                earlier[2, x, z, i-1+y] += amount
                STATS["mixed cells"] += 1
            else:
                amount = ZERO
            earlier[y, x, z, i] += positive(cell-amount)
    return earlier


def verify_case(h, group, ix, a, f, raw, g, totals, check_tail):
    for (e, j), mass in totals.items():
        if e == 3:
            continue  # all remaining mandatory bits already delivered
        if e == 2:
            # One mandatory bit and two fresh helpers at H-2.
            q = h[4]*h[3]
            for y in D:
                positive(f[2, j, (y,)]-mass*q/(1+q))
            continue
        law = g[e, j]
        for corner in PAIR:
            q = count(h, (4, 3), corner)
            if e == 1:
                inp = {(x, z, i): f[1, j, (x, z)]*q[i] for x, z, i in product(D, D, B)}
                check_tail(inp, 2, h[2], law, "")
                continue
            assert e == 0
            low = group == "peak" and j == 0 and ix == 0 and a == 7
            high = group == "peak" and j == 0 and ix == 1 and a == 0
            earlier = first_letter(j, f, q, law, raw, corner, low)
            for b in B:
                # After observing b but before a further fresh helper at H-1.
                n = 3-int(b == 2)
                target = {(x, z): law[b, x, z] for x, z in product(B, repeat=2)}
                for c in D:
                    inp = {}
                    for x, z, i in product(D, D, range(n+1)):
                        inp[x, z, i] = sum((h[2] if u == c else 1-h[2]) *
                                           earlier[b, x, z, i-u] for u in D)
                    kind = ""
                    if low and b == 0:
                        kind = "low"
                    if high and b == 0 and corner == (0, 0) and c == 0:
                        kind = "high"
                    check_tail(inp, n, h[1], target, kind)



def upper(h, w):
    """Hypotheses for the asymmetric two-string product upper bound."""
    p = h[1:]
    q = [1-t for t in h[5:]]
    assert min(t.lo for t in p) > max(t.hi for t in q)
    assert min(t.lo for t in q) > (1-h[w]).hi
    assert (2*h[w]-1).lo > (12-w)*(UNIT//64)
    positive(sum(1/x for x in p)-sum(1/y for y in q)-Box(UNIT*5//2))
    positive(sum(1/(y*y) for y in q)-sum(1/(x*x) for x in p)-5)


def dates():
    """Enumerate every physical dispatch pattern, ignoring signs.
    Inputs and collection times are H-relative distances d and c.
    """
    def emit(day, items, ledger):
        assert all(1 <= d-day <= 5 for d in items)
        assert not set(items) & set(ledger)
        assert len(set(items)) == len(items)
        return ledger + tuple(items)

    def end(ledger):
        assert set(range(5, 13)) <= set(ledger)
        for d in range(1, 5):
            if d not in ledger:
                ledger = emit(d-5, [d], ledger)
        assert sorted(ledger) == list(range(1, 13))
        return 1

    def schedule(day, queue, pool, ledger):
        if not queue:
            return end(ledger)
        # The two initial helpers at H-2 are joined by one fresh source daily.
        if day < 2:
            pool = pool + (day+1,)
        x = queue[0]
        paths = schedule(day-1, queue[1:], pool, emit(day, [x], ledger))
        for i, other in enumerate(pool):
            rest = pool[:i]+pool[i+1:]
            paths += schedule(day-1, queue[1:], rest, emit(day, [x, other], ledger))
            if len(queue) == 2:
                # Both mandates dispatched. This helper takes the last turn.
                paths += schedule(day-1, (other,), rest, emit(day, queue, ledger))
        return paths

    patterns = 0
    for mask in range(4):
        first = [12, 11, 10] + [9-i for i in D if mask >> i & 1]
        for early in range(8):
            second = [d for d in (9, 8) if d not in first]
            second += [7-i for i in B if early >> i & 1]
            ledger = emit(4, second, emit(7, first, ()))
            queue = tuple(d for d in (7, 6, 5) if d not in ledger)
            patterns += schedule(2, queue, (4, 3), ledger)
    return patterns


def check(w, check_tail=tail):
    STATS.clear()
    upper(root(w), w)
    for args in batched(w):
        verify_case(*args, check_tail)
    r = 2*root(w)[w]-1
    print(f"w={w}  10^32 * R in [{r.lo}, {r.hi}]  {dict(STATS)}", flush=True)


if __name__ == "__main__":
    print(f"physical patterns={dates()}", flush=True)
    for w in (2, 3, 4):
        check(w)
