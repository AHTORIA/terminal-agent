"""R35b. Finite-history lower bounds on interval length using exact integers.

A proposed multiplier need not be optimal. The verifier checks every bound
from rational likelihood ratios with no dependence on timing or third-party
libraries. No data files other than the public multiplier list are inputs.
"""
from __future__ import annotations

from fractions import Fraction as F
from itertools import product
import json
from math import floor
from pathlib import Path

SCALE = 1 << 16
C_SCALE = 1 << 20
D = SCALE // 32
ROOT_FLOOR = 24454  # below the narrower lower bracket on the anonymous radius
SCALES = {"immediate": (D, 1), "linked": (5*D, 5), "anonymous": (ROOT_FLOOR, 1)}
COVERAGE = F(9, 10)
BASE = 2 * SCALE
DEFAULT = Path(__file__).resolve().parents[2] / "results/r35/power.json"


def grid(step):
    if type(step) is not int or not 0 < step <= D or SCALE % step:
        raise ValueError("Dyadic grid required")
    for name, (start, first) in SCALES.items():
        previous = start
        for target in range((start // step + 1) * step, SCALE + 1, step):
            yield name, previous, target, first
            previous = target


def pairs(start, target, first):
    return [(SCALE + max(0, start - d*D), SCALE + target - d*D)
            for d in range(first, 32) if d*D < target]


def table(probabilities):
    """Two integer likelihood numerators with the same omitted denominator."""
    entries = [(1, 1)]
    for base, alt in probabilities:
        entries = [(p*a, q*b) for p, q in entries for a, b in ((base, alt), (BASE-base, BASE-alt))]
    # Distinct ratios differ by >= 1/BASE**(2n). Shifting farther than
    # this many bits orders even extremely close ratios exactly.
    shift = 2 * (BASE.bit_length()-1) * len(probabilities) + 1
    return sorted(entries, key=lambda t: (t[1] << shift) // t[0])


def excess(probabilities, numerator):
    """Sum (numerator * p1 - C_SCALE * p0)_+ over all 2**n sequences."""
    n = len(probabilities)
    first = table(probabilities[:n//2])
    second = table(probabilities[n//2:])
    # For an increasing first ratio, the qualifying suffix of second
    # only grows. Process in linear time after sorting the two lists.
    j = len(second)
    sa = sb = loss = 0
    for p, q in first:
        while j and (numerator * q) * second[j-1][1] > (C_SCALE * p) * second[j-1][0]:
            j -= 1
            a, b = second[j]
            sa += a
            sb += b
        loss += (numerator * q) * sb - (C_SCALE * p) * sa
    return F(loss, BASE**n * C_SCALE)


def power(probs, c):
    if type(c) is not int or not 0 <= c <= C_SCALE * 100_000:
        raise ValueError("Invalid dual multiplier")
    return max(F(0), F(c, C_SCALE) * COVERAGE - excess(probs, c))


def evaluate(step, multipliers):
    if F(ROOT_FLOOR, SCALE) >= F("0.37315203857457"):
        raise ArithmeticError("The anonymous central radius must be certified")
    expected = {key: [] for key in SCALES}
    tails = {key: F(0) for key in SCALES}
    if set(multipliers) != set(SCALES):
        raise ValueError("Wrong set of experiments")
    for key, previous, target, first in grid(step):
        start = SCALES[key][0]
        c = multipliers[key][len(expected[key])]
        value = power(pairs(start, target, first), c)
        if not 0 <= value <= COVERAGE:
            raise ArithmeticError("Impossible lower bound")
        expected[key].append(c)
        tails[key] += value * F(2*(target - previous), SCALE)
    if expected != multipliers:
        raise ValueError("Unexpected multiplier count")
    return {key: dict(central=F(start, SCALE), tail=tails[key],
                      width=2*F(start, SCALE)*COVERAGE + tails[key],
                      score=2*F(start, SCALE) + tails[key])
            for key, (start, _) in SCALES.items()}


def audit():
    """A brute-force reference for small instances, including tied ratios."""
    from random import Random
    rng = Random(35050)
    tested = 0
    for n in range(11):
        for _ in range(24):
            probs = [(rng.randrange(1, BASE), rng.randrange(1, BASE)) for _ in range(n)]
            if tested % 3 == 0:
                probs = [(SCALE, SCALE + D)] * n
            c = rng.randrange(0, 3*C_SCALE)
            raw = 0
            for labels in product((0, 1), repeat=n):
                p, q = C_SCALE, c
                for (base, alt), bit in zip(probs, labels):
                    p *= base if bit else BASE-base
                    q *= alt if bit else BASE-alt
                raw += max(0, q - p)
            if excess(probs, c) != F(raw, BASE**n * C_SCALE):
                raise AssertionError("Meet-in-the-middle sum disagrees with enumeration")
            tested += 1
    return tested


def downward(value):
    return floor(10**8 * value) / 10**8


def signature(results):
    return {key: {label: [x.numerator, x.denominator] for label, x in vals.items()}
            for key, vals in results.items()}


def verify(path=DEFAULT):
    data = json.loads(path.read_bytes())
    result = evaluate(data["step"], data["multipliers"])
    if data["rational"] != signature(result):
        raise ValueError("Expected lower bounds do not match")
    print("Independent exhaustive sums:", audit())
    for key, vals in result.items():
        print(key, {label: downward(x) for label, x in vals.items()})
    return result


if __name__ == "__main__":
    verify()
