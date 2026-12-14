"""R35 §6. Direct endpoint flows for the first and last rounds, including ties."""
from collections import defaultdict
from functools import lru_cache
from itertools import combinations, product
from math import prod

from .wait_math import BITS, CASES, coins, environment, need, transport


@lru_cache(None)
def outcomes(n, s, k, t):
    """Enumerate actual subsets of the optional labelled reports."""
    need(0 <= s <= n and 0 <= t <= k)
    bits = [1]*t+[0]*(k-t)
    return {(n+len(sub), s+sum(bits[i] for i in sub))
            for size in range(k+1) for sub in combinations(range(k), size)}


def final_law(r, edge):
    E = type(edge)
    half, center = {
        4: ({(4, 1): 176640, (5, 1): 36802, (5, 2): 158463}, (4, 2)),
        3: ({(3, 1): 140183, (4, 1): 97020, (5, 1): 29609, (5, 2): 49922}, (4, 2)),
        2: ({(2, 0): 140790, (3, 1): 125506, (4, 1): 59540, (4, 2): 59101}, (2, 1))
    }[r]
    cols = {}
    if r != 2:
        cols[r, 0] = cols[r, r] = edge
    for (i, j), v in half.items():
        cols[i, j] = cols[i, i-j] = E(v, 10**6)
    cols[center] = 1-sum(cols.values())
    return cols


def final(required, available, edge):
    rows = {(s, t): x*y for s, x in enumerate(required)
            for t, y in enumerate(available)}
    n, k = len(required)-1, len(available)-1
    transport(rows, final_law(n, edge), lambda x, y: y in outcomes(n, x[0], k, x[1]))


def single(h):
    """One optional source. Check both published law and closed CDF transport."""
    days = (2, 3, 4, 5)
    high = coins(h, days, (1,)*4)
    low = coins(h, days, (0,)*4)
    all_low = coins(h, (1, *days), (0,)*5)
    gaps = [sum(high[:s+1])-sum(all_low[:s+1]) for s in range(5)]
    need(gaps[0] == 0 and min(gaps[1:]) > 0)
    target = {(4, s): sum(high[:s+1])-sum(low[:s]) for s in range(5)}
    target.update({(5, s): sum(low[:s])-sum(high[:s]) for s in range(6)})
    need(min(target.values()) == 0 and sum(target.values()) == 1)
    count = 0
    for bits in product(BITS, repeat=5):
        known, opt = coins(h, days, bits[1:]), coins(h, (1,), bits[:1])
        final(known, opt, high[0])
        actual = defaultdict(int)
        for s, p in enumerate(known):
            for b in BITS:
                share = (sum(known[:s+1])-sum(high[:s+1]) if b
                         else sum(low[:s])-sum(known[:s]))
                need(0 <= share <= p*opt[b])
                actual[5, s+b] += share
                actual[4, s] += p*opt[b]-share
        need(actual == target)
        count += 1
    print(dict(single=count, cdf_margin=gaps))


def vertices(k, a, b, r):
    E = type(a)
    if r == 1:
        p = E(35, 100)
        out = [(p, 1-p), (1-p, p)]
    elif k == 2:
        out = [(x, 1-x-y, y) for x, y in product((a, b), repeat=2)]
    else:
        low, high = E(32, 100), E(45, 100)
        x, y = (b, low, 1-b-low), (a, high, 1-a-high)
        out = [x, y, x[::-1], y[::-1], (a, 1-a-b, b), (b, 1-a-b, a)]
    for v in out:
        need(min(v) > 0 and sum(v) == 1 and v[::-1] in out)
    return out


def decomposition(law, corners):
    """Barycentric certificates. No division, clipping or projection."""
    if len(law) == 2:
        p, q = corners
        mass = sum(law)
        need(p[0]*mass <= law[0] <= q[0]*mass and p[0] < q[0])
        return
    x, y = law[0], law[2]
    mass = sum(law)
    def area(a, b):
        return (x-mass*a[0])*(b[2]-a[2])-(y-mass*a[2])*(b[0]-a[0])
    for a, b, c in combinations(corners, 3):
        weights = area(b, c), area(c, a), area(a, b)
        if min(weights) < 0 < max(weights) or not sum(weights):
            continue
        for i, val in enumerate(law):
            need(sum(w*p[i] for w, p in zip(weights, (a, b, c)))*mass == val*sum(weights))
        return
    need(False, "no convex representation")


def first(k, h, audited):
    """Make every slot attainable and check the resulting conditional law itself."""
    E, n = type(h[1]), CASES[k]
    a = 10*prod(1-h[d] for d in range(n-4, n+1))
    b = 10*prod(h[d] for d in range(n-4, n+1))
    need(0 < a < b < E(1, 2))
    m = 2 if audited else 3
    dates = tuple(range(n-int(audited), n-5, -1))
    high = ({d: E(32+n-d, 64) for d in dates} if audited else h)
    if audited:
        need(all(E(1, 2) < E(32+n-d, 64) < h[d] for d in range(1, n)))
    public = ((199, 400, 199), (0, 101, 101)) if audited else (
        (100, 280, 280, 100), (0, 56, 128, 56))
    if k == 2:
        split = {(0,): a, (2,): a, (1,): 1-2*b, (0, 1): b-a, (1, 2): b-a}
    else:
        free = 1-2*a-E(32, 100)
        split = {(0,): a, (1,): E(32, 100), (2,): a,
                 (1, 2): free-b+a, (0, 1): free-b+a, (0, 2): free-E(13, 100)}
        split[0, 1, 2] = 1-sum(split.values())
    other = {(0,): E(35, 100), (1,): E(35, 100), (0, 1): E(30, 100)}
    slots = {(e, j, z): E(u, 1000)*v for e, law in enumerate(public)
             for j, u in enumerate(law) if u for z, v in (other if e else split).items()}
    need(sum(slots.values()) == 1)
    count = branches = 0
    for bits in product(BITS, repeat=len(dates)):
        req = coins(high, dates[:m], bits[:m])
        opt = coins(high, dates[m:], bits[m:])
        rows = {(s, t): p*q for s, p in enumerate(req) for t, q in enumerate(opt)}
        def allowed(row, col):
            s, t = row
            e, j, z = col
            return (m+e, j) in outcomes(m, s, 2, t) and t+s-j in z
        plan = transport(rows, slots, allowed)
        remain = {(e, j): [0]*(3-e) for e, j, _ in slots}
        for (s, t), dest in plan.items():
            for (e, j, _), v in dest.items():
                remain[e, j][s+t-j] += v
        for (e, j), law in remain.items():
            need(sum(law) == E(public[e][j], 1000) and min(law) > 0)
            decomposition(law, vertices(k, a, b, 2-e))
            branches += 1
        count += 1
    print(dict(first=count, audited=audited, conditional_mixtures=branches))
    return a, b


def double(h, a, b):
    count = 0
    for r in (1, 2):
        for p in vertices(2, a, b, r):
            for bits in product(BITS, repeat=3):
                fresh = coins(h, (3,), bits[:1])
                req = [0]*(r+2)
                for i, x in enumerate(p):
                    for j, y in enumerate(fresh):
                        req[i+j] += x*y
                final(req, coins(h, (1, 2), bits[1:]), a*(1-h[3]))
                count += 1
    print(dict(double=count))


def main():
    for k in CASES:
        _, h = environment(k)
        if k == 1:
            single(h)
            continue
        a, b = first(k, h, False)
        need(first(k, h, True) == (a, b))
        if k == 2:
            double(h, a, b)


if __name__ == "__main__":
    main()
