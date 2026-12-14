"""Draw a matched word with O(T) exact arithmetic operations, without a full plan.

The caller supplies the realized binary word in either world. A signed gap d
means success rates (1+d)/2 and (1-d)/2 in the two respective worlds. The caller
must have the full action/outcome record. This is not an online algorithm.
"""
from collections import defaultdict
from fractions import Fraction as Q
from math import prod

if __package__:
    from .transport import HALF, check, cost, elementary_row, flip, terminal
else:
    from transport import HALF, check, cost, elementary_row, flip, terminal


def elementary_col(word):
    """Recover the one or two possible inputs from the output's gap parities."""
    x = list(word)
    start = 0
    for i, bit in enumerate(word):
        if not bit:
            continue
        if (i-start) % 2:
            x[i-1], x[i] = 1, 0
        start = i+1
    if (len(word)-start) % 2:
        yield tuple(x), HALF
        x[-1] = 1
        yield tuple(x), HALF
    else:
        yield tuple(x), Q(1)


def _local_weights(word, column, kind):
    """All incident edges for D, E, their short versions or the residual."""
    if kind == "identity":
        yield word, Q(1)
        return
    if type(kind) is int:
        # These are the only dense tables used. Their sizes never exceed 16.
        for (x, y), amount in terminal(len(word))[kind].items():
            if (y if column else x) == word:
                yield (x if column else y), amount
        return
    if kind == "E":
        for other, value in _local_weights(flip(word), not column, "D"):
            yield flip(other), value
        return
    check(kind == "D")
    find = elementary_col if column else elementary_row
    for other, amount in find(word):
        yield other, 2*amount
    if not word[0]:
        for other, amount in find(word[1:]):
            yield (0, *other), 2*amount


def _blocks(word, gaps, column, sharpen):
    """Unnormalized component weights with the fixed observed prefix."""
    n = len(gaps)
    a, b, k = Q(1), Q(1), Q(0)
    for i, (bit, signed) in enumerate(zip(word, gaps, strict=True)):
        d = abs(signed)
        if d == 0:
            continue
        reverse = signed < 0
        s = (1-2*bit) if reverse else (2*bit-1)
        short = sharpen and n-i <= 4
        k += d*(cost(n-i) if short else 3)
        c = d*(a+b)
        t = d*k*(a-b)
        if short:
            size = min(n-i, 3)
            coeff = (2*max(0, -t), 2*max(0, t), c-2*abs(t), c/6-abs(t))
            kinds = (0, 1, 2, 3)
        else:
            size = 3
            coeff = (c/2-t, c/2+t)
            kinds = ("D", "E")
        mass = (size-s, size, size-(s+1)//2, 1) if column else (
            size, size+s, size+(s-1)//2, 1)
        for pos, kind in enumerate(kinds):
            check(coeff[pos] >= 0 and mass[pos] >= 0)
            if coeff[pos] and mass[pos]:
                yield (i, reverse, kind, mass[pos]), coeff[pos]*mass[pos]
        a *= 1+s*d
        b *= 1-s*d
    if k < HALF:
        yield (n, False, "identity", 1), (HALF-k)*(a+b)


def atoms(word, component, column):
    """Normalized conditional law inside one selected component."""
    i, reverse, kind, total = component
    suffix = flip(word[i:]) if reverse else word[i:]
    for other, value in _local_weights(suffix, column, kind):
        paired = flip(other) if reverse else other
        yield word[:i]+paired, value/total


def _inputs(word, gaps, sharpen):
    if len(gaps) != len(word) or any(type(z) is not int or z not in (0, 1) for z in word):
        raise ValueError("Expected one realized bit per signed gap")
    if any(type(v) not in (Q, int) for v in gaps):
        raise ValueError("The sampler uses integers or exact fractions")
    weights = (cost(len(gaps)-i) if sharpen else 3 for i in range(len(gaps)))
    if sum(w*abs(v) for w, v in zip(weights, gaps, strict=True)) > HALF:
        raise ValueError("Weighted cost exceeds 1/2")


def tickets(word, gaps, *, column=False, sharpen=True):
    """Partition an exact finite ticket space by date and matrix type.

    D is the product of input denominators. All component weights on the
    chosen side are multiples of 1/(6 D²). Every boundary is an integer.
    """
    _inputs(word, gaps, sharpen)
    den = prod(v.denominator for v in gaps)
    scale = 6*den*den
    for key, value in _blocks(word, gaps, column, sharpen):
        volume, remainder = divmod(scale*value.numerator, value.denominator)
        check(volume > 0 and remainder == 0)
        yield key, volume


def total_tickets(word, gaps, column=False):
    den = prod(v.denominator for v in gaps)
    margin = prod(v.denominator+v.numerator*(1-2*x if column else 2*x-1)
                  for v, x in zip(gaps, word, strict=True))
    return 6*den*margin


def sample(word, gaps, rng, *, column=False, sharpen=True):
    """Return the other word, using an RNG supporting unbiased randrange."""
    word, gaps = tuple(word), tuple(gaps)
    _inputs(word, gaps, sharpen)
    number = rng.randrange(total_tickets(word, gaps, column))
    for key, volume in tickets(word, gaps, column=column, sharpen=sharpen):
        if number >= volume:
            number -= volume
            continue
        # Interior atoms have unit or half-unit mass before normalization.
        # This second ticket space is bounded by a small constant.
        units = 2*key[-1]
        sub = rng.randrange(units)
        for paired, value in atoms(word, key, column):
            count = value*units
            check(count.denominator == 1 and count > 0)
            if sub < count.numerator:
                return paired
            sub -= count.numerator
        raise ArithmeticError("Incomplete local conditional law")
    raise ArithmeticError("Incomplete ticket partition")


def conditional(word, gaps, *, column=False, sharpen=True):
    """For testing only. Enumerate all O(T) incident edges, each of length T."""
    word, gaps = tuple(word), tuple(gaps)
    output = defaultdict(Q)
    total = total_tickets(word, gaps, column)
    mass = 0
    for key, volume in tickets(word, gaps, column=column, sharpen=sharpen):
        mass += volume
        for paired, value in atoms(word, key, column):
            output[paired] += value*Q(volume, total)
    check(mass == total and sum(output.values()) == 1)
    return dict(output)
