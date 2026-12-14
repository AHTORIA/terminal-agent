"""R37. Exact D=2, T=4, v=0 offline release certificate. Python 3.10+, no files.

The report on source i may arrive on day i+1 or i+2. Days 1..4 are
visible. For a given action word each of two worlds emits an independent
binary input word, with P(Y_i=A_i) equal to h in one world, 1-h in the other.
The delivery rule here is deliberately allowed to inspect the whole word.
See research/R37_PRIORITY_AUDIT.md for the matching upper bounds.
"""
from fractions import Fraction
from itertools import product
from operator import add, or_


def require(condition, detail):
    if not condition:
        raise ArithmeticError(detail)


T = 4
WORDS = tuple(product(range(2), repeat=T))
FULL = (1 << len(WORDS)) - 1


def schedules(word):
    """All legal whole observations keyed by day and sign count.

    Count negatives as well as positives. Unobserved reports still have
    assigned legal delivery dates in the full schedule.
    """
    traces = set()
    for delays in product((1, 2), repeat=T):
        days = [[0, 0] for _ in range(T + 1)]
        for i, (sign, lag) in enumerate(zip(word, delays)):
            days[i + lag - 1][sign] += 1
        require(sum(map(sum, days)) == T, "missing physical report")
        traces.add(tuple(map(tuple, days[:T])))
    return traces


def swaps(x, y):
    """Independent check via disjoint neighboring exchanges and one late bit."""
    i = 0
    while i < T - 1:
        if x[i] == y[i]:
            i += 1
        elif x[i:i + 2] == y[i:i + 2][::-1]:
            i += 2
        else:
            return False
    return True


def subsets(values, combine):
    """All subset sums or unions in increasing binary mask order."""
    sums = [0]
    for value in values:
        sums += [combine(x, value) for x in sums]
    return sums


def all_neighbors():
    traces = [schedules(x) for x in WORDS]
    rows = []
    for i, x in enumerate(WORDS):
        mask = 0
        for j, y in enumerate(WORDS):
            feasible = not traces[i].isdisjoint(traces[j])
            require(feasible == swaps(x, y), (x, y, "graph mismatch"))
            mask |= int(feasible) << j
        rows.append(mask)
    neighbors = subsets(rows, or_)
    require(neighbors[0] == 0 and neighbors[FULL] == FULL, "edge cases")
    return neighbors, sum(x.bit_count() for x in rows)


def scaled_gap(n, m):
    """m**4 times F(n/m) = (1-h)**3*(1+h)-h**3."""
    return (m - n)**3 * (m + n) - n**3 * m


def bracket(scale):
    lo, hi = scale // 2, scale
    while hi > lo + 1:
        mid = (hi + lo) // 2
        if scaled_gap(mid, scale) > 0:
            lo = mid
        else:
            hi = mid
    require(scaled_gap(lo, scale) > 0 > scaled_gap(hi, scale), "root signs")
    return lo, hi


def polynomial(matches, left, right):
    """Coefficients in the basis h^k*(1-h)^(4-k), k=0..4."""
    values = [0] * (T + 1)
    for j, k in enumerate(matches):
        if left & (1 << j):
            values[k] -= 1
        if right & (1 << j):
            values[T - k] += 1
    return tuple(values)


def verify_hall(neighbors, lo, hi, scale):
    """Prove each Hall inequality exactly on a rational or algebraic point."""
    require(0 < lo <= hi < scale, "invalid probability box")
    root = hi != lo
    if root:
        require(scaled_gap(lo, scale) > 0 > scaled_gap(hi, scale), "bad bracket")
    tight = []
    smallest = scale**T
    tested = 0
    for a, action in enumerate(WORDS):
        matches = [sum(u == b for u, b in zip(word, action)) for word in WORDS]
        # Largest possible left mass vs smallest possible right mass. For
        # k matches the right-hand law has exponent 4-k rather than k.
        left = subsets([hi**k * (scale - lo)**(T - k) for k in matches], add)
        right = subsets([lo**(T - k) * (scale - hi)**k for k in matches], add)
        if not root:
            require(left[-1] == right[-1] == scale**T, "normalization")
        # The empty and full subsets both have exact slack 0 by normalization.
        for mask in range(1, FULL):
            tested += 1
            support = neighbors[mask]
            slack = right[support] - left[mask]
            if slack > 0:
                smallest = min(smallest, slack)
            else:
                # F(h) = (1-h)^4 + 2h(1-h)^3 - h^3(1-h) - h^4.
                coeffs = polynomial(matches, mask, support)
                require(root and coeffs == (1, 2, 0, -1, -1),
                        ("unresolved Hall cut", a, mask, support, coeffs))
                tight.append((a, mask, support))
    require(tested == 16 * 65534, "cut count")
    return smallest, tight, tested


def causal_witness():
    # For h=8/15, 15 times the symmetric tridiagonal form has first
    # diagonal 7, remaining diagonal 15, and off-diagonals -8.
    det = [1, 7]
    for _ in range(3):
        det.append(15 * det[-1] - 64 * det[-2])
    require(det == [1, 7, 41, 167, -119], "leading determinants")
    z = (512, 448, 328, 167)
    norm = sum(x*x for x in z)
    adjacent = z[0]**2 + 2 * sum(x*y for x, y in zip(z, z[1:]))
    quadratic = 15 * norm - 8 * adjacent
    bound = 2 * Fraction(norm, adjacent) - 1
    require(quadratic == -19873 and bound == Fraction(36153, 562168)
            and bound < Fraction(1, 15), (quadratic, bound))
    return det, quadratic, bound


def main():
    det, quadratic, bound = causal_witness()
    print(f"causal leading minors={det} quadratic={quadratic} radius<={bound}")
    neighbors, edges = all_neighbors()
    print(f"word pairs={len(WORDS)**2} legal edges={edges}")
    gap, tight, tested = verify_hall(neighbors, 8, 8, 15)
    require(not tight and gap == 209, (tight, gap))
    print(f"r=1/15 nontrivial cuts={tested} smallest slack={gap}/{15**4}")
    scale = 10**16
    lo, hi = bracket(scale)
    gap, tight, tested = verify_hall(neighbors, lo, hi, scale)
    require(len(tight) == 4 and 125 * gap > scale**T, (tight, gap))
    print(f"root h in ({lo}, {hi})/{scale}")
    print(f"offline radius in ({2*lo-scale}, {2*hi-scale})/{scale}")
    print(f"nontrivial cuts={tested} tight (action, left mask, neighbor mask)={tight}")
    print(f"other slacks >= {gap}/{scale**T} > 1/125")
    print("PASS")


if __name__ == "__main__":
    main()
