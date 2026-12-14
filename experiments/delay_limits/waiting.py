"""Rational certificates for the information from waiting after intake stops."""
from fractions import Fraction as F
from itertools import product
from math import prod
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify import Box, D, V, positive

ONE = Box.wrap(1)
ZERO = Box.wrap(0)


def parameters(k, n):
    all_days, due = range(1, n+1), range(k+1, n+1)

    def sign(x):
        return prod(x-V*d for d in all_days)-prod(1-x+V*d for d in due)

    lo, hi = F(1, 2)+V*n, F(1, 2)+V*(n+1)
    assert sign(lo) < 0 < sign(hi)
    for _ in range(80):
        mid = (lo+hi)/2
        if sign(mid) < 0:
            lo = mid
        else:
            hi = mid
    m = Box(lo, hi)
    h = [m-V*d for d in range(n+1)]
    l = [1-u for u in h]
    assert h[n].lo > l[n].hi
    positive(sum(ONE/h[d] for d in all_days) - sum(ONE/l[d] for d in due))
    positive(sum(ONE/(l[d]*l[d]) for d in due) - sum(ONE/(h[d]*h[d]) for d in all_days))
    print(f"wait {4-k}, product ceiling {float(2*lo-1):.12f}")
    return h, l


def count(h, days, favored):
    out = [ONE]
    for d, b in zip(days, favored, strict=True):
        q = h[d] if b else 1-h[d]
        out = [a*(1-q)+b*q for a, b in zip(out+[ZERO], [ZERO]+out)]
    return out


def cut(supply, targets, choices):
    """Strict Hall cuts after deleting the structural equalities."""
    unit = 10**14
    keys = list(targets)
    weights = [int(targets[k].lo*unit) for k in keys]
    assert min(weights) > 0
    cache = {}
    bounds, masks = [0], [0]
    for k, x in supply.items():
        positive(x)
        step = int(x.hi*unit)+1
        choices_left = choices(k).intersection(keys)
        mask = sum(1 << keys.index(j) for j in choices_left)
        assert mask
        bounds += [old+step for old in bounds]
        masks += [m | mask for m in masks]
    assert masks[-1] == (1 << len(keys))-1
    for i in range(1, len(bounds)-1):
        mask = masks[i]
        if mask not in cache:
            cache[mask] = sum(w for j,w in enumerate(weights) if mask >> j & 1)
        assert bounds[i] < cache[mask], (i, bounds[i], cache[mask])
    return len(bounds)-2


def prefix(h, l):
    # First delivery at T-3. The five known sources have ages 8 to 4.
    a, b = 10*prod(l[4:9]), 10*prod(h[4:9])
    assert 0 < a.lo < b.hi < F(1, 2)
    slots = {}
    for s in range(4):
        mass = F(1, 10) if s in (0, 3) else F(28, 100)
        for t in (0, 2):
            slots[0, s, (t,)] = mass*a
            slots[0, s, (t, 1)] = mass*(b-a)
        slots[0, s, (1,)] = mass*(1-2*b)
    for s in range(1, 4):
        mass = F(56 if s != 2 else 128, 1000)
        slots[1, s, (0,)] = slots[1, s, (1,)] = Box.wrap(mass*F(35,100))
        slots[1, s, D] = Box.wrap(mass*F(30,100))

    def eligible(row):
        s, t = row
        return {(e, j, z) for e, j, z in slots if 0 <= j-s <= e and t-(j-s) in z}

    checks = 0
    for corner in product(D, repeat=4):
        p = (0,)+corner
        m = count(h, (8, 7, 6), p[:3])
        v = count(h, (5, 4), p[3:])
        rows = {(s,t): x*y for s,x in enumerate(m) for t,y in enumerate(v)}
        left = slots.copy()
        # Raw mass all favorable is exactly b/10. Both indicated slots fit.
        if sum(p) == 0:
            assert rows.pop((0,0)) == F(1,10)*b
            del left[0,0,(0,)], left[0,0,(0,1)]
        # The unique raw configuration contrary to all five preferences
        # has mass a/10 when its two counts are both extreme.
        if sum(p[:3]) == 0 and p[3] == p[4]:
            t = 2*(1-p[3])
            assert rows.pop((3,t)) == left.pop((0,3,(t,)))
        checks += cut(rows, left, eligible)
    return checks, a, b


def law(r, edge):
    # Fixed symmetric count targets. One middle mass makes the sum one.
    def f(x):
        return Box.wrap(F(x,10**6))
    if r == 4:
        ab = [(4,0,edge),(4,1,f(176640)),(5,1,f(36802)),(5,2,f(158463))]
        center = (4,2)
    elif r == 3:
        ab = [(3,0,edge),(3,1,f(140183)),(4,1,f(97020)),(5,1,f(29609)),(5,2,f(49922))]
        center = (4,2)
    else:
        assert r == 2
        ab = [(2,0,f(140790)),(3,1,f(125506)),(4,1,f(59540))]
        center = (2,1)
    target = {}
    for n,m,w in ab:
        target[n,m] = target[n,n-m] = w
    if r == 2:
        target[4,2] = f(59101)
    target[center] = 1-sum(target.values())
    return target


def final_rows(required, available, edge, all_high, all_low):
    r, k = len(required)-1, len(available)-1
    targets = law(r, edge)
    supply = {(s,t): x*y for s,x in enumerate(required) for t,y in enumerate(available)}

    def allowed(row):
        s,t = row
        return {(i,j) for i,j in targets if 0 <= j-s <= t and 0 <= i-r-j+s <= k-t}

    # Extremal equalities use respectively the defining root and the
    # minimum all-required mass. Preassign their unique admissible totals.
    for b in all_high:
        del supply[r*b,k*b], targets[r,r*b]
    for b in all_low:
        assert required[r*b] == targets.pop((r,r*b))
        for t in range(k+1):
            del supply[r*b,t]
    return cut(supply,targets,allowed)


def certificates():
    parameters(3,10)
    h,l = parameters(2,8)
    total,a,b = prefix(h,l)
    for c in product(D, repeat=3):
        z = count(h, (2,1), c[1:])
        fresh = count(h, (3,), c[:1])
        for u,w in list(product((a,b), repeat=2)) + [
                (Box.wrap(F(35,100)),None), (Box.wrap(F(65,100)),None)]:
            p = [u,1-u-w,w] if w is not None else [u,1-u]
            for x in p:
                positive(x)
            r = [x*fresh[0]+y*fresh[1] for x,y in zip(p+[ZERO],[ZERO]+p)]
            high,low = [],[]
            if w is not None:
                for bit in D:
                    if (u,w)[bit] == b and all(i == bit for i in c):
                        assert r[3*bit] == b*h[3] and z[2*bit] == h[2]*h[1]
                        high.append(bit)
                    if (u,w)[bit] == a and c[0] != bit:
                        low.append(bit)
            total += final_rows(r,z,a*l[3],high,low)
    print("two-day strict cuts:", total)
    h,l = parameters(1,5)
    total = 0
    for c in product(D, repeat=5):
        r = count(h, (5,4,3,2), c[:4])
        z = count(h, (1,), c[4:])
        high = [i for i in D if all(q == i for q in c)]
        low = [i for i in D if all(q != i for q in c[:4])]
        for bit in high:
            assert r[4*bit] == prod(h[2:6]) and z[bit] == h[1]
        total += final_rows(r,z,prod(l[2:6]),high,low)
    print("three-day strict cuts:", total)


if __name__ == "__main__":
    certificates()
