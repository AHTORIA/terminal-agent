"""Compare exact conditional distributions to the full finite joint matrix."""
from collections import defaultdict
from fractions import Fraction as Q
from itertools import product
from pathlib import Path
from random import Random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sampler import conditional, sample, tickets, atoms, elementary_col, total_tickets
from transport import coupling, check, alphabet, elementary_row, cost, physical


def column_test(limit=12):
    edges = 0
    for n in range(limit+1):
        inv = defaultdict(dict)
        for word in alphabet(n):
            for other, mass in elementary_row(word):
                inv[other][word] = mass
        for word in alphabet(n):
            check(inv[word] == dict(elementary_col(word)))
            edges += len(inv[word])
    print("inverse parity edges", edges, flush=True)


class Fixed:
    def __init__(self, first, second):
        self.draws = [first, second]

    def randrange(self, n):
        value = self.draws.pop(0)
        check(0 <= value < n)
        return value


def sample_boundaries(x, gaps, column, sharpen):
    start = 0
    tries = 0
    for key, size in tickets(x, gaps, column=column, sharpen=sharpen):
        mark = 0
        for y, prob in atoms(x, key, column):
            width = prob*2*key[-1]
            check(width.denominator == 1 and width > 0)
            top = mark+width.numerator
            for a, b in product((start, start+size-1), (mark, top-1)):
                fixed = Fixed(a, b)
                draw = sample(x, gaps, fixed, column=column, sharpen=sharpen)
                check(draw == y and not fixed.draws)
                tries += 1
            mark = top
        check(mark == 2*key[-1])
        start += size
    check(start == total_tickets(x, gaps, column))
    return tries


def matrix_test():
    profiles = paths = probes = 0
    for n in range(1, 9):
        for sharpen in (False, True):
            for index in range(3):
                magnitudes = tuple((j+1 if index != 2 or j % 2 else 0) for j in range(n))
                cost_sum = sum(w*(cost(n-j) if sharpen else 3) for j, w in enumerate(magnitudes))
                denom = 2*cost_sum if index != 2 else 1+3*cost_sum
                gaps = tuple(((-1)**(j+index))*Q(w, denom) for j, w in enumerate(magnitudes))
                joint = coupling(gaps, sharpen)
                for column in (False, True):
                    rows = defaultdict(dict)
                    for (x, y), f in joint.items():
                        a, b = (y, x) if column else (x, y)
                        rows[a][b] = f
                    for word in alphabet(n):
                        row = rows[word]
                        mass = sum(row.values())
                        reference = {v: z/mass for v, z in row.items()}
                        actual = conditional(word, gaps, column=column, sharpen=sharpen)
                        check(reference == actual, "conditional", word, gaps, column)
                        paths += 1
                    if index == 2 or n in (1, 4, 7):
                        word = tuple((j+index) % 2 for j in range(n))
                        probes += sample_boundaries(word, gaps, column, sharpen)
                profiles += 1
    print("profiles", profiles, "conditional laws", paths, "interval endpoints", probes, flush=True)


def long_test():
    rng = Random(87351042)
    count = 0
    for n in (64, 256, 1024):
        for column, sharpen in product((False, True), repeat=2):
            denom = 2*sum(cost(n-i) if sharpen else 3 for i in range(n))
            signs = tuple(1 if rng.randrange(2) else -1 for _ in range(n))
            gaps = tuple(Q(s, denom) for s in signs)
            for bits in ((0,)*n, (1,)*n, tuple(rng.randrange(2) for _ in range(n))):
                other = sample(bits, gaps, rng, column=column, sharpen=sharpen)
                physical(bits, other)
                count += 1
    print("long draws checked", count)


if __name__ == "__main__":
    column_test()
    matrix_test()
    long_test()
