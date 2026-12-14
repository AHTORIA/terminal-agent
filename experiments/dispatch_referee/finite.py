"""Independent exact R35b audit. Standard library, integer cross-product merge.

No repository code is imported. The multipliers are inputs, not trusted
calculations. The interpolation certificate is separate from the original.
"""
from __future__ import annotations

from fractions import Fraction as F
from itertools import product
from math import gcd, prod
from pathlib import Path
import json

DATA = Path(__file__).resolve().parents[2] / "results" / "r35" / "power.json"
GRID = 1 << 16
MULT = 1 << 20


def require(test, *msg):
    if not test:
        raise ValueError(msg)


def factors(r, t, first):
    """Active factors only. Probabilities in common integer units, reduced per date."""
    weights = []
    for d in range(first, 32):
        n = 2 * GRID
        a = GRID + max(0, r-2048*d)
        b = GRID + max(0, t-2048*d)
        if a == b:
            continue
        divisor = gcd(n, a, b)
        weights.append((n//divisor, a//divisor, b//divisor))
    return weights


def half(seq):
    """Merge the two scaled copies at each bit. Exact ties do not need breaking."""
    current = [(1, 1)]
    for n, a, b in seq:
        low = [(x*(n-a), y*(n-b)) for x, y in current]
        high = [(x*a, y*b) for x, y in current]
        i = j = 0
        current = []
        while i < len(low) and j < len(high):
            if low[i][1] * high[j][0] <= low[i][0] * high[j][1]:
                current.append(low[i])
                i += 1
            else:
                current.append(high[j])
                j += 1
        current.extend(low[i:])
        current.extend(high[j:])
    return current


def hinge(seq, num):
    low = half(seq[::2])
    high = half(seq[1::2])
    i = len(high) - 1
    a = b = result = 0
    for x, y in low:
        x, y = x*MULT, y*num
        while i >= 0 and high[i][1]*y > high[i][0]*x:
            a += high[i][0]
            b += high[i][1]
            i -= 1
        result += b*y-a*x
    return result


def brute(seq, num):
    value = 0
    for row in product((0, 1), repeat=len(seq)):
        x = MULT
        y = num
        for (n, a, b), bit in zip(seq, row, strict=True):
            x *= a if bit else n-a
            y *= b if bit else n-b
        value += max(0, y-x)
    return value


def selfcheck():
    cases = 0
    for n in range(12):
        for pattern in ([(8, 2, 5)]*n, [(4, 2, 2)]*n, [(17+i, 2+i, 8+i) for i in range(n)]):
            for c in (0, 1, MULT//2, MULT, MULT+1, MULT*2, 17*MULT):
                require(hinge(pattern, c) == brute(pattern, c), "merge mismatch", n, c)
                cases += 1
    return cases


def endpoint(seq, num):
    require(type(num) is int and num >= 0, "invalid multiplier")
    denominator = prod(n for n, _, _ in seq)
    return F(9*num, 10*MULT) - F(hinge(seq, num), denominator*MULT)


def bridge(h, n, c0, c1, a0, a1):
    """Lower integral on one interval, accounting for all Bernoulli curvature."""
    curvature = max(c0, c1)*n*(n-1)*h*h + 2*n*h*abs(c1-c0)
    guarded = (a0+a1)/2 - curvature/24
    return h*max(0, a1, guarded)


def show(x, places=10):
    n = x.numerator * 10**places // x.denominator
    return f"{n//10**places}.{n%10**places:0{places}d}"


def audit_row(label, multipliers, record):
    r, first = {"immediate": (2048, 1), "linked": (10240, 5), "anonymous": (24454, 1)}[label]
    prev, c0, a0 = r, F(1), F(9, 10)
    tail = improved = F(0)
    for t, numerator in zip(range((r//64+1)*64, GRID+1, 64), multipliers, strict=True):
        require(prev//2048 == (t-1)//2048, "knot inside grid cell")
        seq = factors(r, t, first)
        h = F(t-prev, GRID)
        c1 = F(numerator, MULT)
        a1 = endpoint(seq, numerator)
        tail += 2*h*max(0, a1)
        improved += 2*bridge(h, len(seq), c0, c1, a0, a1)
        prev, c0, a0 = t, c1, a1
    center = F(r, GRID)
    formal = dict(central=center, tail=tail, width=F(9, 5)*center+tail, score=2*center+tail)
    require(formal == {k: F(*v) for k, v in record.items()}, "certificate differs", label, show(tail))
    require(improved >= tail, "not stronger")
    return dict(nodes=len(multipliers), original={k: show(v) for k, v in formal.items()},
                bridge=dict(tail=show(improved), width=show(F(9, 5)*center+improved),
                            score=show(2*center+improved), increment=show(improved-tail)))


def main():
    data = json.loads(DATA.read_bytes())
    require(data["step"] == 64, "wrong grid")
    print("exhaustive tests", selfcheck(), flush=True)
    for label in ["linked", "immediate", "anonymous"]:
        out = audit_row(label, data["multipliers"][label], data["rational"][label])
        print(label, json.dumps(out, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
