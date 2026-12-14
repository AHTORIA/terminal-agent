"""A public two-path obstruction. No routing assumptions or posterior tables."""
from itertools import combinations, product
from math import prod
from fractions import Fraction

from .algebra import check
from .prefix import BITS, load, prefix

DATES = (7, 4, 2, 1, 0)
AGES = tuple(range(1, 13))


def layouts(sizes, free=AGES, batches=()):
    """Enumerate legal assignments to those dates. The other dates are silent."""
    if not sizes:
        if all(d < 5 for d in free):
            yield batches
        return
    day = DATES[len(batches)]
    allowed = tuple(d for d in free if 1 <= d-day <= 5)
    for batch in combinations(allowed, sizes[0]):
        left = tuple(d for d in free if d not in batch)
        yield from layouts(sizes[1:], left, batches+(batch,))


def enumerate_witness():
    """Collect all words that can yield one of the paths without a 6,5 pair."""
    paths = [list(layouts((3, 2, 1, n, 1))) for n in (1, 2)]
    for layout in paths[0]+paths[1]:
        check(set(layout[0]+layout[1]) == set(range(8, 13)))
        check(layout[2] == (7,) and 6 in layout[3])
    reachable, with_pair = set(), set()
    for bits in product(BITS, repeat=12):
        y = dict(zip(AGES, bits, strict=True))
        for kind, possible in enumerate(paths):
            for layout in possible:
                counts = tuple(sum(y[d] for d in batch) for batch in layout)
                if counts == (0, 0, 0, kind, 0):
                    accepted = with_pair if 5 in layout[3] else reachable
                    accepted.add(bits)
        test = not any(y[d] for d in (12, 11, 10, 9, 8, 7, 5)) and not all(
            y[d] for d in (6, 4, 3, 2))
        check((bits in reachable) == test)
    check(len(reachable) == 30)
    print("legal layouts", [len(group) for group in paths],
          "words without 6,5", len(reachable), "only with 6,5", len(with_pair-reachable))
    return reachable


def obstruction(w, accepted):
    data = load(w)
    R, h, _, head = prefix(w, data["front"])
    f = prod(1-h[d] for d in range(5, 13))
    alt = head[3, 0]*R(data["peak"]["g"]["00020"], 10**11)
    prob = prod(1-h[d] for d in (12, 11, 10, 9, 8, 7, 5))
    cap = prob*(1-prod(h[d] for d in (6, 4, 3, 2)))
    total = sum(prod(h[d] if y else 1-h[d] for d, y in zip(AGES, word, strict=True))
                for word in accepted)
    check(total == cap)
    deficit = f+alt-cap
    if w == 4:
        check(R(5016778504, 10**14) < deficit < R(5016778505, 10**14))
        check(alt*31699 < 10**6*deficit < alt*31700)
        # A second proof of strict positivity using only the printed m bracket.
        low, high = [(1+Fraction(n, 10**14))/2 for n in (26367534231968, 26367534231969)]
        h_min = {d: low-Fraction(abs(d-w), 64) for d in AGES}
        h_max = {d: high-Fraction(abs(d-w), 64) for d in AGES}
        f_min = prod(1-h_max[d] for d in range(5, 13))
        cap_max = prod(1-h_min[d] for d in (12, 11, 10, 9, 8, 7, 5)) * (
            1-prod(h_min[d] for d in (6, 4, 3, 2)))
        exact_alt = Fraction(10237177400*1545942655, 10**22)
        check(exact_alt == Fraction(data["front"][5]*data["peak"]["g"]["00020"], 10**22))
        check(f_min+exact_alt-cap_max > Fraction(31699, 10**6)*exact_alt)
    else:
        check(deficit < 0)
    print(dict(wait=w, all_zero=f, mixed=alt, event=f+alt, capacity=cap, excess=deficit))


if __name__ == "__main__":
    words = enumerate_witness()
    for wait in (2, 3, 4):
        obstruction(wait, words)
