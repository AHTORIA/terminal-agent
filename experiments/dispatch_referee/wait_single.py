"""Finite falsification tests for the optional-bit characterization and its limits."""
from fractions import Fraction as F
from itertools import combinations, combinations_with_replacement, product
from math import prod

from .root import need


def small():
    # Three indivisible units with two mandatory and one optional report.
    laws = {}
    for atoms in combinations_with_replacement(range(6), 3):
        p = tuple(atoms.count(j) for j in range(6))
        options = set()
        for extra in product(*(range(x+1) for x in p)):
            send = [0]*7
            for j, mass in enumerate(p):
                send[j//2] += mass-extra[j]
                send[3+j//2+j%2] += extra[j]
            options.add(tuple(send))
        # Alternating sequence D0,C0,D1,C1,D2,C2 of inclusive bounds.
        ranges = []
        for j in range(6):
            lo = sum(p[:j])
            hi = lo+p[j]
            ranges.append((lo, hi))
        theory = set()
        for z in product(*(range(lo, hi+1) for lo, hi in ranges)):
            cuts = (0, *z, 3)
            widths = [b-a for a, b in zip(cuts, cuts[1:])]
            theory.add(tuple(widths[1::2]+widths[::2]))
        need(options == theory)
        laws[p] = options
    count = 0
    for a, b, c in combinations(laws.values(), 3):
        need(bool(a & b & c) == bool(a & b and b & c and c & a))
        count += 1
    print(dict(optional_bit=len(laws), triples=count))


def independent():
    """Mass denominators are powers of 6; all comparisons are integral."""
    boxes = list(combinations_with_replacement(range(1, 6), 2))
    def count(coins):
        law = [1]
        for x in coins:
            law = [v*(6-x)+w*x for v, w in zip(law+[0], [0]+law)]
        return law
    def dominates(low, high, opt):
        left, right = count((*low, opt)), count(high)
        return all(sum(left[:j]) <= 6*sum(right[:j]) for j in range(1, len(right)+1))
    total = feasible = 0
    for n in (1, 2, 3):
        for required in combinations_with_replacement(boxes, n):
            a, b = zip(*required)
            for x, y in boxes:
                if min(b) < x or max(a) > y:
                    continue
                exact = dominates(a, b, x) and dominates([6-i for i in b], [6-i for i in a], 6-y)
                ends = ((6-x)*prod(6-i for i in a) <= 6*prod(6-i for i in b)
                        and y*prod(b) <= 6*prod(a))
                need(ends == exact)
                total += 1
                feasible += int(exact)
    print(dict(independent=total, feasible=feasible))


def counterexamples():
    # The two end tests alone need not suffice for separated intervals.
    a, b, u = F(1, 500), F(1, 100), F(1, 50)
    need((1-u)*(1-a)**2 <= (1-b)**2 and u*b*b <= a*a)
    need(b*b > a*a+2*a*(1-a)*u == F(8384, 10**8))
    # Two optional reports: pairwise feasibility need not be simultaneous.
    states = (((0, 0), (1, 2)), ((0, 1), (2, 0)), ((0, 2), (1, 0)))
    def available(s, t):
        return {(s+x, 2-s+y) for x in range(t+1) for y in range(3-t)}
    common = set.intersection(*(set.union(*(available(*x) for x in pair)) for pair in states))
    need(common == {(0, 2)} and not (available(1, 2) & common))
    for i, receipts in enumerate((((0, 3), (2, 1)), ((1, 3), (2, 2)), ((0, 2), (1, 1)))):
        for a, b in (states[i], states[(i+1) % 3]):
            need(any(x in available(*a) and y in available(*b)
                     for x, y in (receipts, receipts[::-1])))
    print("two counterexamples verified")


if __name__ == "__main__":
    small()
    independent()
    counterexamples()
