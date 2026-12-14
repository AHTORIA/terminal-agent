"""Exact ordered calculations at the unique R35 root X = 64*m.

No CAS and no external solver. Reduction uses the monic polynomial of X,
inversion uses a rational linear system, comparison uses certified interval
evaluation and fails closed if the sign is undecided.
"""
from __future__ import annotations

from fractions import Fraction as F
from functools import lru_cache
from math import gcd, lcm, prod
from operator import index


def need(test, *reason):
    if not test:
        raise ArithmeticError(reason)


def conv(a, b):
    c = [0]*(len(a)+len(b)-1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                c[i+j] += x*y
    return c


def poly(values):
    result = [1]
    for coeff in values:
        result = conv(result, coeff)
    return result


def defining():
    a = poly([(-d, 1) for d in range(1, 12)])
    b = poly([(64+d, -1) for d in range(5, 12)])
    for i, c in enumerate(b):
        a[i] -= (64**4)*c
    need(a[-1] == 1)
    return tuple(a)


P = defining()
N = len(P)-1


def polynomial_sign(x, denominator):
    # Independent evaluation of the original factored expression.
    return (prod(x-d*denominator for d in range(1, 12))
            -(64*denominator)**4*prod((64+d)*denominator-x for d in range(5, 12)))


@lru_cache(None)
def isolate(bits):
    denominator = 1 << bits
    lo, hi = 87*(denominator//2), 44*denominator
    need(polynomial_sign(lo, denominator) < 0 < polynomial_sign(hi, denominator))
    while hi-lo > 1:
        mid = (lo+hi)//2
        v = polynomial_sign(mid, denominator)
        if v == 0:
            return mid, mid
        if v > 0:
            hi = mid
        else:
            lo = mid
    return lo, hi


@lru_cache(1024)
def sign(coeff):
    if len(coeff) == 1:
        return (coeff[0] > 0) - (coeff[0] < 0)
    for bits in (160, 320, 640, 1280, 2560, 5120):
        a, b = isolate(bits)
        lo = hi = 0
        for c in reversed(coeff):
            lo = (c << bits) + (lo*(a if lo >= 0 else b) >> bits)
            hi = (c << bits) - ((-hi)*(b if hi >= 0 else a) >> bits)
        if lo > 0 or hi < 0:
            return 1 if lo > 0 else -1
    raise ArithmeticError("unresolved root sign")


def reduce_coeff(a):
    while len(a) > N:
        lead = a.pop()
        if lead:
            start = len(a)-N
            for i, c in enumerate(P[:-1]):
                a[start+i] -= lead*c
    while len(a) > 1 and not a[-1]:
        a.pop()
    return a


class K:
    __slots__ = ("num", "den")

    def __init__(self, val=0, den=1):
        if type(val) in (tuple, list):
            a = reduce_coeff(list(val))
        else:
            a = [index(val)]
        need(den != 0)
        g = gcd(*a, den)
        if den < 0:
            g = -g
        self.num = tuple(x//g for x in a)
        self.den = den//g

    @staticmethod
    def promote(x):
        return x if type(x) is K else K(x)

    def __add__(self, y):
        y = K.promote(y)
        a = [x*y.den for x in self.num]
        if len(a) < len(y.num):
            a.extend([0]*(len(y.num)-len(a)))
        for i, c in enumerate(y.num):
            a[i] += c*self.den
        return K(a, self.den*y.den)

    __radd__ = __add__

    def __neg__(self):
        return K([-x for x in self.num], self.den)

    def __sub__(self, y):
        return self + (-y)

    def __rsub__(self, y):
        return -self + y

    def __mul__(self, y):
        y = K.promote(y)
        return K(conv(self.num, y.num), self.den*y.den)

    __rmul__ = __mul__

    def __truediv__(self, y):
        y = K.promote(y)
        if len(y.num) == 1:
            return K([x*y.den for x in self.num], self.den*y.num[0])
        return self * reciprocal(y.num) * y.den

    def __rtruediv__(self, y):
        return K.promote(y)/self

    def __eq__(self, y):
        y = K.promote(y)
        return self.num == y.num and self.den == y.den

    def __lt__(self, y):
        return sign((self-y).num) < 0

    def __le__(self, y):
        return self == y or self < y

    def __gt__(self, y):
        return sign((self-y).num) > 0

    def __ge__(self, y):
        return self == y or self > y

    def __bool__(self):
        return self.num != (0,)

    def __repr__(self):
        # Display only. No decision uses this conversion.
        low, high = isolate(384)
        x = F(low+high, 2**385)
        return f"K({float(sum(v*x**i for i, v in enumerate(self.num))/self.den):.16g})"


@lru_cache(None)
def reciprocal(coeff):
    """Solve a(X)b(X) = 1 modulo P(X), independently check the product."""
    cols = []
    for j in range(N):
        col = reduce_coeff([0]*j+list(coeff))
        cols.append(col+[0]*(N-len(col)))
    rows = [[F(x) for x in row] + [F(i == 0)]
            for i, row in enumerate(zip(*cols, strict=True))]
    for j in range(N):
        pivot = next(i for i in range(j, N) if rows[i][j])
        rows[j], rows[pivot] = rows[pivot], rows[j]
        rows[j] = [x/rows[j][j] for x in rows[j]]
        for i in range(N):
            if i != j and (v := rows[i][j]):
                rows[i] = [x-v*y for x, y in zip(rows[i], rows[j], strict=True)]
    nums = [row[-1] for row in rows]
    den = lcm(*(x.denominator for x in nums))
    ans = K([int(x*den) for x in nums], den)
    need(ans*K(coeff) == 1, "inverse")
    return ans


X = K((0, 1))
M = X/64
R = 2*M-1
H = {d: M-K(d, 64) for d in range(1, 12)}
L = {d: 1-H[d] for d in H}
LA = prod(L[d] for d in range(7, 12))
LB = L[6]*L[5]
RHO = prod(H[d] for d in range(7, 12))*H[4]*H[3]/LA


def audit():
    need(K(37315203857457, 10**14) < R < K(37315203857458, 10**14), "root")
    need(sum(c*prod([X]*i) for i, c in enumerate(P)) == 0, "polynomial")
    need(prod(H.values()) == prod(L[d] for d in range(5, 12)), "critical equality")
    need(1 < RHO < K(101, 100) and RHO*L[3] < H[3], "rho")
    need(RHO*H[6]*H[5]*H[2]*H[1] == LB > K(1, 7), "tail")
    # Bounding the three derivative comparisons with opposite bracket ends
    # avoids expensive repeated inversions in the algebraic representation.
    lo, hi = isolate(160)
    a, b = F(lo, 2**166), F(hi, 2**166)
    p = lambda m: [m-F(d, 64) for d in range(1, 12)]
    q = lambda m: [1-m+F(d, 64) for d in range(5, 12)]
    gap1 = sum(1/x for x in p(b)) - sum(1/x for x in q(b))
    gap2 = sum(1/x**2 for x in q(a)) - sum(1/x**2 for x in p(a))
    need(min(p(a)) > max(q(a)) > 1-a, "separation")
    need(gap1 > F(263, 100) and gap2 > 5, "derivatives")
    upper = F(75, 176)
    need(sum((1 if d < 5 else 2)*max(0, upper-F(d, 32)) for d in range(1, 257)) == 4)
    print(dict(R=R, rho=RHO, LA=LA, LB=LB, lower1=float(gap1), lower2=float(gap2)))


if __name__ == "__main__":
    audit()
