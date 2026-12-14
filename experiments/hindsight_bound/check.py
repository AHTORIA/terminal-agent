"""Exhaustive finite checks for the parity-based transport."""
from collections import defaultdict
from itertools import product
from pathlib import Path
from fractions import Fraction as Q
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from transport import alphabet, check, elementary, local, inspect, coupling, physical, terminal, cost


def matrix_grid(limit=11):
    count = 0
    for n in range(limit+1):
        incoming = defaultdict(Q)
        for x in alphabet(n):
            first = x.index(1) if 1 in x else n
            expect = (Q(3, 2) if first % 2 == 0 else 0) if first < n else (
                Q(1, 2) if n % 2 else 1)
            row = elementary(x)
            check(sum(m for _, m in row) == expect)
            for y, mass in row:
                check(mass > 0)
                incoming[y] += mass
                physical(x, y)
                count += 1
        check(all(incoming[y] == 1 for y in alphabet(n)))
        if not n:
            continue
        for j, plan in enumerate(local(n)):
            rows, cols = defaultdict(Q), defaultdict(Q)
            for (x, y), mass in plan.items():
                check(mass > 0)
                physical(x, y)
                rows[x] += mass
                cols[y] += mass
            for x in alphabet(n):
                sign = 2*x[0]-1
                check(rows[x] == 3+j*sign and cols[x] == 3-(1-j)*sign)
    print("parity kernels", limit, "positive elementary edges", count)


def assignment_graph(limit=7):
    """Compare disjoint-swap compatibility against all possible delay choices."""
    total = 0
    for n in range(1, limit+1):
        possible = set()
        for lags in product((1, 2), repeat=n):
            batches = defaultdict(list)
            for x in alphabet(n):
                visible = [[] for _ in range(n+1)]
                for j, b in enumerate(x):
                    visible[j+lags[j]-1].append(b)
                report = tuple(tuple(sorted(b)) for b in visible[:-1])
                batches[report].append(x)
            for group in batches.values():
                possible.update(product(group, repeat=2))
        for x, y in product(alphabet(n), repeat=2):
            try:
                physical(x, y)
                ok = True
            except ArithmeticError:
                ok = False
            check(ok == ((x, y) in possible), "compatibility", x, y)
            total += 1
    print("all delay comparisons", total)


def sharp_grid():
    for n in range(1, 5):
        b = min(n, 3)
        for j, plan in enumerate(terminal(n)):
            row, col = defaultdict(Q), defaultdict(Q)
            for (x, y), amount in plan.items():
                check(amount > 0)
                physical(x, y)
                row[x] += amount
                col[y] += amount
            for x in alphabet(n):
                s = 2*x[0]-1
                expected = ((b, b-s), (b+s, b), (b+(s-1)//2, b-(s+1)//2), (1, 1))
                check((row[x], col[x]) == expected[j])
    profiles = edges = 0
    for n in range(1, 7):
        for raw in product((-1, 1), repeat=n):
            for heights in ((1,)*n, tuple(range(1, n+1))):
                denom = 2*sum(cost(n-j)*w for j, w in enumerate(heights))
                gaps = tuple(sign*w/denom for sign, w in zip(raw, heights, strict=True))
                count, _ = inspect(gaps, sharpen=True)
                profiles += 1
                edges += count
    print("sharpened profiles", profiles, "positive plan edges", edges)


def products(limit=6):
    count = edges = outputs = 0
    for n in range(1, limit+1):
        for raw in product((-1, 1), repeat=n):
            for magnitudes in (tuple(Q(1, 6*n) for _ in raw),
                               tuple(Q(j, 3*n*(n+1)) for j in range(1, n+1)),
                               tuple(Q(j, 3*n*(n+1)) if j % 2 else 0 for j in range(1, n+1))):
                gaps = tuple(sign*d for sign, d in zip(raw, magnitudes, strict=True))
                a, b = inspect(gaps)
                count += 1
                edges += a
                outputs += b
    check(inspect((Q(0),)*4) == (16, 16))
    try:
        coupling((Q(1, 6), Q(-1, 10**6)))
    except ValueError:
        pass
    else:
        raise ArithmeticError("out-of-range input accepted")
    print("profiles", count, "positive plan edges", edges, "public records per profile summed", outputs)


if __name__ == "__main__":
    matrix_grid()
    assignment_graph()
    products()
    sharp_grid()
