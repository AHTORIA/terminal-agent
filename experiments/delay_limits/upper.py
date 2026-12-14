"""R35. Exact algebra checks for the anonymous-delay upper bound.

Run with python -I -B experiments/delay_limits/upper.py.  No data inputs.
"""
from fractions import Fraction as F
from math import prod

if not __debug__:
    raise RuntimeError("Run without -O, so assertions check the certificate.")

V = F(1, 64)
N = 11
FIRST_CLOSED = 5
ALL = tuple(range(1, N + 1))
CLOSED = tuple(range(FIRST_CLOSED, N + 1))


def gap(m, all_days=ALL, closed=CLOSED):
    """Increasing on the domain m >= max(all_days) * V."""
    return prod(m - d * V for d in all_days) - prod(1 - m + d * V for d in closed)


def bracket(steps=80, all_days=ALL, closed=CLOSED):
    lo, hi = F(11, 16) - F(1, 128), F(11, 16)
    assert gap(lo, all_days, closed) < 0 < gap(hi, all_days, closed)
    for _ in range(steps):
        mid = (lo + hi) / 2
        if gap(mid, all_days, closed) < 0:
            lo = mid
        else:
            hi = mid
    return lo, hi


def hypotheses(lo, hi):
    """Lower bounds using the unfavorable endpoint separately in each term."""
    assert 2 * lo - 1 > 2 * N * V
    h = [hi - d * V for d in ALL]
    j = [1 - hi + d * V for d in CLOSED]
    slope = sum(1 / x for x in h) - sum(1 / y for y in j)
    h = [lo - d * V for d in ALL]
    j = [1 - lo + d * V for d in CLOSED]
    curvature = sum(1 / y**2 for y in j) - sum(1 / x**2 for x in h)
    assert min(h) > max(j) > 0 and slope > 0 and curvature > 0
    return slope, curvature


def check_count_bound():
    # The coarser expectation inequality also allows a direct rational root.
    r = F(75, 176)
    c = sum(max(0, r - 2 * V * d) for d in range(5, 257))
    o = sum(max(0, r - 2 * V * d) for d in range(1, 5))
    assert 2 * c + o == 4
    return r


if __name__ == "__main__":
    lo, hi = bracket()
    slope, curvature = hypotheses(lo, hi)
    assert slope > F(263, 100) and curvature > 5
    lower_decimal, upper_decimal = F("0.37315203857457"), F("0.37315203857458")
    assert lower_decimal < 2 * lo - 1 < 2 * hi - 1 < upper_decimal
    print("count upper:", check_count_bound())
    print("product upper is strictly between 0.37315203857457 and 0.37315203857458")
    print("slope > 2.63 and curvature > 5")
