"""Check additional radius bounds in the referee report. Pure integer witnesses."""
from fractions import Fraction as F
from itertools import product
from math import prod

from .root import isolate, need

V = F(1, 64)
GRID = 10**14


def display(q, upper):
    t = -((-q*GRID)//1) if upper else q*GRID//1
    return f"{t//GRID}.{t%GRID:014d}"


def bracket(ages, due, n):
    """The multiplicities can now differ because the target is inside intake."""
    def a(m):
        return [m-abs(d)*V for d in ages]
    def b(m):
        return [1-m+abs(d)*V for d in due]
    def test(m):
        return prod(a(m))-prod(b(m))
    lo, hi = F(1, 2)+n*V, F(1, 2)+(n+1)*V
    need(test(lo) < 0 < test(hi))
    for _ in range(100):
        mid = (lo+hi)/2
        if test(mid) < 0:
            lo = mid
        else:
            hi = mid
    need(test(lo) < 0 < test(hi))
    # All derivative lower bounds use the less favorable endpoints.
    gap = min(a(lo))-max(b(lo))
    slope = sum(1/x for x in a(hi))-sum(1/x for x in b(hi))
    curve = sum(1/x**2 for x in b(lo))-sum(1/x**2 for x in a(lo))
    need(min(gap, slope, curve) > 0 and min(b(hi)) > 1-lo)
    need(min(a(lo)) > 1-lo and 2*lo-1 > 2*max(map(abs, ages))*V)
    return 2*lo-1, 2*hi-1, slope, curve


def continued():
    base = tuple(F(x, 64*2**240) for x in isolate(240))
    for w, n in enumerate((10, 10, 9, 8), 1):
        ages, due = range(1-w, n+1), range(5-w, n+1)
        lo, hi, slope, curve = bracket(ages, due, n)
        need(slope > F(5, 2) and curve > 5)
        a, b = (2*m-1-2*w*V for m in base)
        if w == 1:
            need(lo < a < b < hi)
            need(list(ages) == [j-1 for j in range(1, 12)])
            need(list(due) == [j-1 for j in range(5, 12)])
        else:
            need(a < b < lo < hi)
        for i in range(256+w):
            j = 256+w-i
            for m in base:
                target = max(0, m-F(1, 2)-V*(w+abs(256-i)))
                original = max(0, m-F(1, 2)-V*j)
                need(0 <= target <= original and (w != 1 or target == original))
        print(dict(continued=w, lower=display(a, False), upper=display(hi, True),
                   product_interval=(display(lo, False), display(hi, True))))


def influence():
    # At epsilon=1/16 all three sample points are below the unregulated radius.
    eps = F(1, 16)
    for w, n in enumerate((11, 10, 8, 5)):
        k = 4-w
        d0 = k+1
        lo, _, _, _ = bracket(range(1, n+1), range(d0, n+1), n)
        r1 = 2*V*d0+3*V
        rinf = 2*V*d0+eps
        need(r1 < rinf < lo)
        for radius in (r1, rinf):
            due = [max(0, radius-2*d*V) for d in range(d0, 257)]
            if radius == r1:
                need(sum(due) == eps)
            else:
                need(max(due) == eps)
            # A common additive offset to B cancels in every discrepancy.
            c = [x for x in due if x]
            inputs = list(product((0, 1), repeat=len(c)))
            b = {u: -sum(x*y for x, y in zip(u, c)) for u in inputs}
            for subset in inputs:
                osc = max(abs(b[u]-b[v]) for u in inputs for v in inputs
                          if all(s or x == y for s, x, y in zip(subset, u, v)))
                need(osc == sum(x*y for x, y in zip(subset, c)))
        # r2=d0/32+(1+sqrt(7))/64. In units V, the positive excess
        # vector is (1+sqrt(7), -1+sqrt(7)). Its squared norm is 16.
        need(2**2 < 7 < 3**2 and (1+7)*2 == (eps/V)**2)
        print(dict(wait=w, epsilon=str(eps), one=str(r1), infinity=str(rinf)))


if __name__ == "__main__":
    continued()
    influence()
