"""Exact comparison at a root in (0,1), independent of the original interval code."""
from fractions import Fraction as F
from functools import lru_cache
from math import prod

SEED_UNIT = 10**11


def check(ok, *why):
    if not ok:
        raise ArithmeticError(why)


def coeff(factors):
    row = [1]
    for a, b in factors:
        row = [a*x+b*y for x, y in zip(row+[0], [0]+row)]
    return row


def environment(w, t0):
    # X=64*m-(44-w) is in (0,1). Work modulo its full monic polynomial.
    check(w in (2, 3, 4) and type(t0) is int and t0 > 0)
    base = {d: 44-w-abs(d-w) for d in range(1, 13)}
    poly = coeff([(v, 1) for v in base.values()])
    for i, c in enumerate(coeff([(64-base[d], -1) for d in range(5, 13)])):
        poly[i] -= 64**4*c
    check(len(poly) == 13 and poly[-1] == 1)
    grid = 1 << 224
    def factor(x):
        h = {d: base[d]*grid+x for d in base}
        return prod(h.values())-(64*grid)**4*prod(64*grid-h[d] for d in range(5, 13))
    left, right = 0, grid
    check(factor(left) < 0 < factor(right))
    while left+1 != right:
        m = (left+right)//2
        if factor(m) < 0:
            left = m
        else:
            right = m
    check(factor(left) < 0 < factor(right))
    a, b = (F((44-w)*grid+x, 64*grid) for x in (left, right))
    hlo, hhi = ([m-F(abs(d-w), 64) for d in range(1, 13)] for m in (a, b))
    qlo, qhi = [1-x for x in hhi[4:]], [1-x for x in hlo[4:]]
    slope = sum(1/x for x in hhi)-sum(1/y for y in qlo)
    curve = sum(1/y**2 for y in qhi)-sum(1/x**2 for x in hlo)
    check(2*a-1 > F(2*(12-w), 64), min(hlo) > max(qhi), min(qlo) > 1-a)
    check(slope > F(5, 2) and curve > 5)
    low, high = (int((2*x-1)*10**14) for x in (a, b))
    check(low == high == {2: 31330039130291, 3: 28711705864769, 4: 26367534231968}[w])

    scale = 2**148 * 10**44 * t0
    zero = (0,)*12
    powers = [(left**i*grid//grid**i, (right**i*grid+grid**i-1)//grid**i) for i in range(12)]

    @lru_cache(maxsize=12000)
    def sign(row):
        if row == zero:
            return 0
        lo = hi = 0
        for c, (p, q) in zip(row, powers, strict=True):
            lo += c*(p if c >= 0 else q)
            hi += c*(q if c >= 0 else p)
        check(lo > 0 or hi < 0, "inconclusive sign", w, row)
        return 1 if lo > 0 else -1

    class R:
        __slots__ = ("row",)

        def __init__(self, x=0, d=1):
            if type(x) is tuple:
                check(len(x) == 12 and d == 1)
                self.row = x
            else:
                check(type(x) is int and type(d) is int and d > 0 and not scale % d)
                self.row = (x*(scale//d), *zero[1:])

        def __add__(self, y):
            if type(y) is int:
                return self if y == 0 else R((self.row[0]+y*scale, *self.row[1:]))
            return R(tuple(x+z for x, z in zip(self.row, y.row)))

        __radd__ = __add__

        def __neg__(self):
            return R(tuple(-x for x in self.row))

        def __sub__(self, y):
            if type(y) is int:
                return self+(-y)
            return R(tuple(x-z for x, z in zip(self.row, y.row)))

        def __rsub__(self, y):
            return (-self)+y

        def __mul__(self, y):
            if type(y) is int:
                return R(tuple(y*x for x in self.row))
            # Integer polynomial convolution, monic reduction, exact rescaling.
            tmp = [0]*23
            for j, z in enumerate(y.row):
                if z:
                    for i, x in enumerate(self.row):
                        if x:
                            tmp[i+j] += x*z
            for i in range(22, 11, -1):
                if tmp[i]:
                    for j in range(12):
                        tmp[i-12+j] -= tmp[i]*poly[j]
            out = tuple(divmod(z, scale) for z in tmp[:12])
            check(not any(r for _, r in out), "unsupported denominator")
            return R(tuple(v for v, _ in out))

        __rmul__ = __mul__

        def __truediv__(self, y):
            check(type(y) is int and y > 0 and all(not x % y for x in self.row))
            return R(tuple(x//y for x in self.row))

        def __eq__(self, y):
            if type(y) is int:
                return self.row == R(y).row
            return type(y) is R and self.row == y.row

        def __lt__(self, y):
            return sign(self.row if type(y) is int and not y else (self-y).row) < 0

        def __gt__(self, y):
            return sign(self.row if type(y) is int and not y else (self-y).row) > 0

        def __ge__(self, y):
            return not self < y

        def __le__(self, y):
            return not self > y

        def __bool__(self):
            return self.row != zero

        def __repr__(self):
            # Output only. No comparison relies on this conversion.
            return "%.11g" % (sum(x*p[0] for x, p in zip(self.row, powers))/(scale*grid))

    x = R((0, scale, *zero[2:]))
    h = {d: (base[d]+x)/64 for d in base}
    check(prod(h.values()) == prod(1-h[d] for d in range(5, 13)))
    check(min(h.values()) > R(1, 2) and max(h.values()) < 1)
    print(dict(w=w, lower_grid=low, slope=float(slope), curve=float(curve)), flush=True)
    return R, h
