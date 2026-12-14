"""Check the finite R35 endpoint certificate with stdlib rational arithmetic.

All strict inequalities use outward enclosures. The few equalities are built
into the parameterization and use the defining equation for the root m.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
import json
from math import prod
from pathlib import Path
import sys

if not __debug__:
    raise RuntimeError("Run without -O, so assertions check the certificate.")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from upper import V, bracket, hypotheses


@dataclass(frozen=True)
class Box:
    lo: F
    hi: F

    @staticmethod
    def wrap(t):
        if isinstance(t, Box):
            return t
        assert isinstance(t, (int, F))
        return Box(F(t), F(t))

    def __add__(self, t):
        t = self.wrap(t)
        return Box(self.lo + t.lo, self.hi + t.hi)

    __radd__ = __add__

    def __neg__(self):
        return Box(-self.hi, -self.lo)

    def __sub__(self, t):
        return self + -t

    def __rsub__(self, t):
        return t + -self

    def __mul__(self, t):
        t = self.wrap(t)
        v = [i*j for i in (self.lo, self.hi) for j in (t.lo, t.hi)]
        return Box(min(v), max(v))

    __rmul__ = __mul__

    def __truediv__(self, t):
        t = self.wrap(t)
        assert t.lo > 0
        return self * Box(1 / t.hi, 1 / t.lo)


D = (0, 1)
PAIR = tuple(product(D, repeat=2))
TRIPLE = tuple(product(D, repeat=3))
C = json.loads(Path(__file__).with_name("witness.json").read_text("ascii"))
M = Box(*bracket())
hypotheses(M.lo, M.hi)
H = [M - V*d for d in range(12)]
L = [1 - x for x in H]
LOW_A = prod(L[7:12])
HIGH_A = prod(H[7:12])
RHO = HIGH_A * H[4] * H[3] / LOW_A
LOW_B = L[6] * L[5]
assert RHO.lo > 1 and RHO.hi < F(101, 100)
assert RHO.hi * L[3].hi < H[3].lo
assert LOW_B.lo > F(1, 7)


def positive(value):
    assert Box.wrap(value).lo > 0, value


def units(x):
    assert type(x) is int and 0 <= x <= C["scale"]
    return Box.wrap(F(x, C["scale"]))


def tag(bits):
    return "".join(map(str, bits))


def sign_mass(day, favorable, sign):
    return H[day] if favorable == sign else L[day]


def starts():
    # In each 4-report outcome j, the "later" submass must leave Y, not X.
    # The other submass may leave either. The two buckets are publicly
    # distinguished by the day on which the last mandatory sign is served.
    t0, t1 = map(units, C["T"])
    totals = (t0, t1, t1, t0)
    r1 = units(C["R1"])
    r2 = 1 - sum(totals) - 2*r1
    deposits = {}
    for j in range(1, 4):
        late = units(C["I"][min(j, 4-j)-1])
        early = (r2 if j == 2 else r1) - late
        for later, mass in [(False, early), (True, late)]:
            odds = H[4]*H[3] if later else H[4]
            fixed = mass * odds / (1 + odds)
            for b in D:
                deposits[j, later, b] = fixed
            deposits[j, later, None] = mass - 2*fixed
    for x in list(totals) + list(deposits.values()):
        positive(x)
    return totals, deposits


TOTALS, DEPOSITS = starts()


def reachable(s, x, y):
    # First three sources are always sent. Add X or Y. The late option
    # sends X, leaving Y with a later deadline. None means either sign.
    options = [(s+x, False, y), (s+y, False, x), (s+x, True, y)]
    return {k for j, late, z in options for k in [(j, late, z), (j, late, None)]
            if k in DEPOSITS}


def hall(supplies):
    # For every nontrivial subset of left nodes, total supply <= total
    # reachable right capacity. The full cut is equality by construction.
    # Round adversely to integers just for these strict cut comparisons.
    unit = 10**15
    keys = list(DEPOSITS)
    weights = [int(DEPOSITS[k].lo*unit) for k in keys]
    cache = {}
    bounds = [0]
    masks = [0]
    for k, cell in supplies.items():
        positive(cell)
        increment = int(cell.hi*unit)+1
        bits = sum(1 << keys.index(key) for key in reachable(*k))
        assert bits
        bounds += [old + increment for old in bounds]
        masks += [mask | bits for mask in masks]
    assert masks[-1] == (1 << len(keys))-1
    for i in range(1, len(bounds)-1):
        mask = masks[i]
        if mask not in cache:
            cache[mask] = sum(w for j, w in enumerate(weights) if mask >> j & 1)
        assert bounds[i] < cache[mask], (i, bounds[i], cache[mask])
    return len(bounds)-2


def front(corner):
    table = C["A"+tag(corner)]
    supplies = {}
    families = []
    for s, total in enumerate(TOTALS):
        weight = sum(prod(sign_mass(11-i, corner[i], z[i]) for i in range(3))
                     for z in TRIPLE if sum(z) == s)
        raw = {(x, y): weight*sign_mass(8, corner[3], x)*sign_mass(7, corner[4], y)
               for x, y in PAIR}
        # Leave both final signs on this branch. The extreme total counts
        # 0 and 5 never enter the 4-report branch.
        seed = iter(map(units, table[s][0]))
        joint = {}
        for x, y in PAIR:
            if (x, y) != (1, 0):
                joint[x, y] = raw[x, y] if s+x+y in (0, 5) else next(seed)
        assert next(seed, None) is None
        joint[1, 0] = total - sum(joint.values())
        for (x, y), value in joint.items():
            positive(value)
            if s+x+y not in (0, 5):
                supplies[s, x, y] = raw[x, y]-value
        families.append(joint)
    assert len(supplies) == 14
    return hall(supplies), families


def targets_a(s):
    a = list(map(units, C["A"]))
    b = [LOW_A] + list(map(units, C["B"]))
    k = min(s, 3-s)
    def index(x):
        return 2*k + (x if s < 2 else 1-x)
    alpha = [a[index(x)] for x in D]
    beta = {(x, y): b[2*index(x) + (y if s < 2 else 1-y)] for x, y in PAIR}
    return alpha, beta


def check_two(total, joint, alpha, beta, seed, first, fresh, forced, saturated):
    """One 2-mandatory/2-helper stage. See the report for the notation."""
    tail = first == 2
    h = H[first-1]
    seed = list(map(units, seed))
    assert len(seed) == 4
    for value in list(joint.values()) + list(beta.values()) + list(alpha):
        positive(value)
    left = {b: Box.wrap(0) for b in D}
    for x in D:
        other = 1-x
        raw = {(y, z): joint[x, y]*sign_mass(first, fresh, z) for y, z in PAIR}
        f = {(x, x): raw[x, x], (other, other): seed[2*x+1]}
        f[x, other] = raw[x, other] if forced == x else seed[2*x]
        f[other, x] = alpha[x] - sum(f.values())
        for (y, z), value in f.items():
            positive(value)
            if (x == y == z) or (x == y == forced):
                assert value == raw[y, z]
            else:
                positive(raw[y, z]-value)
                left[x+y+z-1] += raw[y, z]-value

        margin = {y: f[y, 0]+f[y, 1]-beta[x, y] for y in D}
        for y in D:
            if forced == x == y:
                # Both z split the entire (x,y) cell, exactly its minimum.
                assert joint[x, y] == beta[x, y] == (LOW_B if tail else LOW_A)
            else:
                positive(margin[y])
            if saturated == x == y:
                # A. f_yyy*h3 = HIGH_A*h4*h3 = RHO*LOW_A.
                # B. f_yyy*h1 = RHO*h6*h5*h2*h1 = LOW_B by the root.
                if tail:
                    assert joint[x, y] == RHO*H[6]*H[5] and beta[x, y] == LOW_B
                else:
                    assert joint[x, y] == HIGH_A and beta[x, y] == LOW_A
            else:
                positive(beta[x, y]*(1 if tail else RHO) - f[y, y]*h)
            if not tail:
                # A transfer needs at most the surplus below. Check the
                # opposite singleton and mixed capacities independently.
                surplus = f[y, y]*h - beta[x, y]
                t = 1-y
                positive(margin[t] - 6*surplus)
                positive(beta[x, t] - 6*surplus)
                positive((f[t, 0]+f[t, 1])*(1-h) - 6*surplus)

    mixed = total - sum(alpha)
    positive(mixed)
    for b in D:
        positive(left[b]*(1+h) - mixed*h)


def verify():
    cuts, first_count, second_count = 0, 0, 0
    for bits in product(D, repeat=4):
        a = (0,)+bits  # Complement all signs for the omitted corners.
        n, families = front(a)
        cuts += n
        for s, joint in enumerate(families):
            alpha, beta = targets_a(s)
            for b in D:
                low = 1 if s == 3 and sum(a) == 0 else None
                high = 0 if s == 0 and sum(a) == b == 0 else None
                check_two(TOTALS[s], joint, alpha, beta, C["A"+tag(a)][s][1+b],
                          4, b, low, high)
                first_count += 1

    alpha0, beta0 = map(units, C["tail"])
    beta = {(x, y): (LOW_B if x == y else beta0) for x, y in PAIR}
    for b, c, raised in TRIPLE:
        # The zero first bit is again w.l.o.g. by sign complementation.
        rho = RHO if raised else Box.wrap(1)
        joint = {(x, y): rho*sign_mass(6, 0, x)*sign_mass(5, b, y)
                 - ((rho-1)*F(1, 2) if x != y else 0) for x, y in PAIR}
        low = 1 if b == raised == 0 else None
        high = 0 if b == c == 0 and raised == 1 else None
        check_two(Box.wrap(1), joint, [alpha0]*2, beta, C["B"+tag((0, b, c, raised))],
                  2, c, low, high)
        second_count += 1
    print(f"{cuts:,} strict flow cuts, {first_count} front rows, {second_count} tail rows")
    print("The two limiting equalities use the root equation in upper.py.")


if __name__ == "__main__":
    verify()
