"""Exact arithmetic for R37. No third-party packages are needed.

Dates are numbered 0,...,T-1.  T is both the query date and last
observed date. A source reports at delay 1 or 2, at most once.
"""
from __future__ import annotations

from fractions import Fraction as Q
from math import lcm


def check(t: int, v: Q, r: Q = 0) -> None:
    if type(t) is not int or t < 1:
        raise ValueError("Need a positive integer horizon")
    if type(v) not in (int, Q) or v < 0 or type(r) not in (int, Q) or not 0 <= r <= 1:
        raise ValueError("Use exact nonnegative drift and rational radius in [0,1]")


def active(t: int, v: Q, r: Q) -> int:
    """How many *positive* terms occur in the terminal cone?"""
    check(t, v, r)
    if not r:
        return 0
    if not v:
        return t
    n = Q(r, 2*v)
    return min(t, (n.numerator - 1) // n.denominator)


def heights(t: int, v: Q, r: Q):
    check(t,v,r)
    return tuple((1+max(Q(0), r-2*v*d))*Q(1,2) for d in range(t,0,-1))


def attainable(t: int, v: Q, r: Q) -> bool:
    """Sign test for the Riccati iteration without division.

    Each iteration uses a constant number of integer operations. Integers
    grow in length, so this is not linear in the bit-complexity model.
    """
    n = active(t,v,r)
    den = lcm(v.denominator, r.denominator)
    top = den + int(r*den)
    slope = 2*int(v*den)
    a, b = 1, 1
    for d in range(n,0,-1):
        h = top - slope*d
        a, b = h*b, 2*den*b - h*a
        if b <= 0:
            return b == 0 and d == 1
    return True


def bracket(t: int, v: Q, bits: int = 60) -> tuple[Q, Q]:
    """Return exact closed bounds, gap <= 2**(-bits)."""
    check(t,v)
    if type(bits) is not int or bits < 1:
        raise ValueError("Need positive integer bit count")
    if attainable(t,v,1):
        return Q(1), Q(1)
    lo, hi = 0, 1 << bits
    while hi-lo > 1:
        mid = (lo+hi)//2
        if attainable(t,v,Q(mid,1 << bits)):
            lo = mid
        else:
            hi = mid
    return Q(lo,1 << bits),Q(hi,1 << bits)


def leading(t: int, v: Q, r: Q):
    """Leading principal minors of the symmetric, scaled Jacobi matrix."""
    older, previous = Q(0), Q(1)
    for i,h in enumerate(heights(t,v,r)):
        diagonal = 1/h - int(i==0)
        older,previous = previous,diagonal*previous-older
        yield previous


def energy_test(t: int, v: Q, r: Q) -> bool:
    return all(x > 0 if i<t else x>=0 for i,x in enumerate(leading(t,v,r),start=1))


def airy_sign(x: Q, terms=40):
    """Enclose f(x) for f''+4x f=0, f(0)=1, f'(0)=0.

    Evaluate the alternating series with a rational remainder bracket.
    """
    if type(x) not in (Q,int) or not 0 <= x <= 2 or type(terms) is not int or terms<3:
        raise ValueError("Need a rational point in [0,2] and at least three terms")
    term, value = Q(1), Q(1)
    for j in range(1,terms+1):
        term *= Q(-4*x**3,(3*j)*(3*j-1))
        value += term
    return min(value,value-term),max(value,value-term)


def airy_constant(bits=50):
    """Twice the first positive zero.

    On [0,4/3] the response is decreasing by the differentiated
    alternating series: the ratio of term 2 to term 1 in |f'| is
    (8/30)*x**3 < 1 there and all later ratios decrease.
    """
    lo,hi = Q(0),Q(4,3)
    assert airy_sign(hi)[1] < 0
    for _ in range(bits+2):
        mid=(lo+hi)/2
        terms=16
        while True:
            low,high=airy_sign(mid,terms)
            if low > 0:
                lo=mid
                break
            if high < 0:
                hi=mid
                break
            terms*=2
    return 2*lo,2*hi


def table():
    for t in (1,2,3,5,8,16,32,64,128,256):
        print(t,*(f"{float(bracket(t,v)[0]):.12g}" for v in (Q(0),Q(1,1024),Q(1,64),Q(1,8))))
    print("asymptotic coefficient",tuple(map(float,airy_constant())))


if __name__=="__main__":
    table()
