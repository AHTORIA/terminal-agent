"""Ordered polynomial arithmetic for R35 §6 and a direct transportation solver.

The only non-rational inputs are roots of monic polynomials in 64*m.
Products are reduced modulo that polynomial. All masses have denominators
dividing SCALE. Every operation that could violate this is explicitly checked.
"""
from __future__ import annotations

from collections import defaultdict, deque
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from math import prod

from .root import conv, need, poly

BITS = (0, 1)
SCALE = 2**128*5**30
CASES = {1: 5, 2: 8, 3: 10}


def environment(k):
    n = CASES[k]
    polynomial = poly([(-i, 1) for i in range(1, n+1)])
    for j, c in enumerate(poly([(64+i, -1) for i in range(k+1, n+1)])):
        polynomial[j] -= 64**k*c
    need(polynomial[n] == 1)

    den = 2**240
    def fact(x):
        return (prod(x-d*den for d in range(1, n+1))
                -(64*den)**k*prod((64+d)*den-x for d in range(k+1, n+1)))
    lo, hi = (32+n)*den, (33+n)*den
    need(fact(lo) < 0 < fact(hi))
    while lo+1 < hi:
        mid = (lo+hi)//2
        if fact(mid) < 0:
            lo = mid
        else:
            hi = mid
    need(fact(lo) < 0 < fact(hi))
    powers = [(lo**j*den//den**j, (hi**j*den + den**j-1)//den**j) for j in range(n)]

    @lru_cache(maxsize=20000)
    def sign(coeff):
        lower = upper = 0
        for a, (v, w) in zip(coeff, powers, strict=True):
            lower += a*(v if a >= 0 else w)
            upper += a*(w if a >= 0 else v)
        if lo_sign := (lower > 0)-(upper < 0):
            return lo_sign
        need(not any(coeff), "cannot decide sign", k, coeff)
        return 0

    zeros = (0,)*n
    class E:
        __slots__ = ("a",)

        def __init__(self, num=0, div=1):
            if type(num) is tuple:
                need(len(num) == n)
                self.a = num
            else:
                need(type(num) is int and type(div) is int and div > 0 and not SCALE % div)
                self.a = (num*(SCALE//div), *zeros[1:])

        @staticmethod
        def cast(y):
            return y if type(y) is E else E(y)

        def __add__(self, y):
            v = E.cast(y).a
            return E(tuple(x+z for x, z in zip(self.a, v)))

        __radd__ = __add__

        def __neg__(self):
            return E(tuple(-x for x in self.a))

        def __sub__(self, y):
            v = E.cast(y).a
            return E(tuple(x-z for x, z in zip(self.a, v)))

        def __rsub__(self, y):
            return -self+y

        def __mul__(self, y):
            if type(y) is int:
                return E(tuple(x*y for x in self.a))
            c = conv(self.a, E.cast(y).a)
            while len(c) > n:
                lead = c.pop()
                if lead:
                    for j in range(n):
                        c[len(c)-n+j] -= lead*polynomial[j]
            need(all(not x % SCALE for x in c), "nonintegral mass")
            return E(tuple(x//SCALE for x in c))

        __rmul__ = __mul__

        def __truediv__(self, v):
            need(type(v) is int and v > 0 and all(not x % v for x in self.a))
            return E(tuple(x//v for x in self.a))

        def __bool__(self):
            return self.a != zeros

        def __eq__(self, y):
            return self.a == E.cast(y).a

        def __lt__(self, y):
            return sign((self-y).a) < 0

        def __gt__(self, y):
            return sign((self-y).a) > 0

        def __le__(self, y):
            return not self > y

        def __ge__(self, y):
            return not self < y

        def __repr__(self):
            # Display only.
            return "%.13g" % (sum(x*y[0] for x, y in zip(self.a, powers))/(den*SCALE))

    m = E((0, SCALE//64, *zeros[2:]))
    h = {d: m-E(d, 64) for d in range(1, n+1)}
    need(prod(h.values()) == prod(1-h[d] for d in range(k+1, n+1)))
    low, high = F(lo, 64*den), F(hi, 64*den)
    p = lambda t: [t-F(d, 64) for d in range(1, n+1)]
    q = lambda t: [1-t+F(d, 64) for d in range(k+1, n+1)]
    d1 = sum(1/x for x in p(high))-sum(1/x for x in q(high))
    d2 = sum(1/x**2 for x in q(low))-sum(1/x**2 for x in p(low))
    need(min(p(low)) > max(q(low)) and min(q(high)) > 1-low)
    need(d1 > F({1: 62543, 2: 127378, 3: 194463}[k], 100000))
    need(d2 > F({1: 147059, 2: 279587, 3: 397683}[k], 100000))
    print(dict(wait=4-k, root=2*m-1, slope=float(d1), curvature=float(d2)))
    return E, h


def coins(h, indices, prefs):
    """Exact count distribution, by enumeration of labelled words."""
    probs = [h[i] if b else 1-h[i] for i, b in zip(indices, prefs, strict=True)]
    law = [0]*(len(indices)+1)
    for seq in product(BITS, repeat=len(indices)):
        law[sum(seq)] += prod(p if b else 1-p for p, b in zip(probs, seq, strict=True))
    need(sum(law) == 1 and min(law) > 0)
    return law


def transport(rows, cols, reachable):
    """Build a primal transport on all cells, including all equality events.

    For each open row use alternating paths, following legal forward edges
    and the reverse of edges with strictly positive committed mass.
    """
    need(sum(rows.values()) == sum(cols.values()) and min(rows.values()) > 0
         and min(cols.values()) > 0, "unbalanced transport")
    arcs = {r: [c for c in cols if reachable(r, c)] for r in rows}
    rem = dict(cols)
    plan = {r: defaultdict(int) for r in rows}
    for source, quantity in rows.items():
        while quantity:
            queue = deque([source])
            visited, parent = {source: None}, {}
            sink = None
            while queue and sink is None:
                r = queue.popleft()
                for c in arcs[r]:
                    if c in parent:
                        continue
                    parent[c] = r
                    if rem[c]:
                        sink = c
                        break
                    for prev in rows:
                        if plan[prev].get(c, 0) and prev not in visited:
                            visited[prev] = c
                            queue.append(prev)
            need(sink is not None, "Hall obstruction", source)
            dx, tail = min(quantity, rem[sink]), sink
            while (r := parent[tail]) != source:
                tail = visited[r]
                dx = min(dx, plan[r][tail])
            need(dx > 0)
            rem[sink] -= dx
            quantity -= dx
            tail = sink
            while True:
                r = parent[tail]
                plan[r][tail] += dx
                if r == source:
                    break
                tail = visited[r]
                plan[r][tail] -= dx
    need(all(sum(plan[r].values()) == rows[r] for r in rows))
    for c, target in cols.items():
        need(sum(plan[r].get(c, 0) for r in rows) == target)
    need(all(v >= 0 and reachable(r, c) for r in rows for c, v in plan[r].items()))
    return plan
