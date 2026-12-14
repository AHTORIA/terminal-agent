"""Finite coupling for two-day deliveries when the complete word is available.

All masses are densities relative to the uniform input or output word. This is
a hindsight construction, not an online sender. Only the standard library is used.
"""
from collections import defaultdict
from fractions import Fraction as Q
from functools import lru_cache
from itertools import product

HALF = Q(1, 2)


def check(ok, *context):
    if not ok:
        raise ArithmeticError(context)


def flip(word):
    return tuple(1-b for b in word)


def alphabet(n):
    return product((0, 1), repeat=n)


def elementary_row(word):
    """Transport P to 1, where P depends on the parity of leading zeros."""
    n = len(word)
    starts = [j for j, bit in enumerate(word) if bit]
    if not starts:
        return ((word, HALF if n % 2 else Q(1)),)
    if starts[0] % 2:
        return ()
    y = list(word)
    for i, j in zip(starts, starts[1:]):
        if (j-i-1) % 2:
            y[i], y[i+1] = 0, 1
    j = starts[-1]
    wait = HALF if (n-1-j) % 2 else Q(1)
    stay = tuple(y)
    y[j] = 0
    if j+1 < n:
        y[j+1] = 1
    return (stay, wait), (tuple(y), 3*HALF-wait)


elementary = lru_cache(None)(elementary_row)


@lru_cache(None)
def local(n):
    """Two matrices with (row,column) totals (3,3-spin), (3+spin,3)."""
    check(n > 0)
    direct, reverse = defaultdict(Q), defaultdict(Q)
    for x in alphabet(n):
        for y, m in elementary(x):
            direct[x, y] += 2*m
        if x[0] == 0:
            for tail, m in elementary(x[1:]):
                direct[x, (0, *tail)] += 2*m
    for (x, y), value in direct.items():
        reverse[flip(y), flip(x)] = value
    return dict(direct), dict(reverse)


def prefix_coefficients(gaps, prefix):
    """A, B for the two opposite product biases on a fixed actual prefix."""
    a, b = Q(1), Q(1)
    for bias, bit in zip(gaps, prefix, strict=True):
        d = bias*(2*bit-1)
        a *= 1+d
        b *= 1-d
    return a, b


def cost(n):
    """Sharper costs for the four terminal suffix lengths."""
    return {1: Q(2, 3), 2: Q(5, 3), 3: Q(8, 3), 4: Q(8, 3)}.get(n, Q(3))


# Each string gives the column indices, in hexadecimal, receiving one unit
# from this row. A repeated character is a separate unit of mass.
CENTRAL = {
    1: ("", "0"),
    2: ("0", "0", "11", "23"),
    3: ("00", "01", "11", "23", "334", "224", "556", "677"),
    4: ("00", "01", "11", "23", "22", "33", "59", "67",
        "489", "448", "556", "677", "acc", "abb", "dde", "eff"),
}
ONE_SIDE = {1: ("0", "0"), 2: ("00", "01", "11", "23")}


@lru_cache(None)
def decode(n, central):
    words = list(alphabet(n))
    table = (CENTRAL if central else ONE_SIDE)[n]
    cells = defaultdict(Q)
    for row, indices in zip(words, table, strict=True):
        for digit in indices:
            cells[row, words[int(digit, 16)]] += 1
    return dict(cells)


@lru_cache(None)
def terminal(n):
    first = decode(n, False) if n <= 2 else local(n)[0]
    second = {(flip(y), flip(x)): v for (x, y), v in first.items()}
    return first, second, decode(n, True), {(x, x): Q(1) for x in alphabet(n)}


def coupling(gaps, sharpen=False):
    """Explicit joint masses for signed biases with sum of magnitudes <= 1/6.

    If gaps[i]=z, the input and output success probabilities at i are
    (1+z)/2 and (1-z)/2. A nonconstant sign pattern encodes arbitrary actions.
    """
    n = len(gaps)
    weights = tuple(cost(n-i) if sharpen else Q(3) for i in range(n))
    if any(type(x) not in (Q, int) for x in gaps) or sum(
            w*abs(d) for w, d in zip(weights, gaps, strict=True)) > HALF:
        raise ValueError("Use signed exact biases with total weighted cost <= 1/2")
    total = Q(0)
    edges = defaultdict(Q)
    for i, bias in enumerate(gaps):
        d = abs(bias)
        total += weights[i]*d
        if not d:
            continue
        for prefix in alphabet(i):
            a, b = prefix_coefficients(gaps[:i], prefix)
            mix = d*HALF*(a+b)
            tip = d*total*(a-b)
            if sharpen and n-i <= 4:
                tables = terminal(n-i)
                coeffs = (2*max(0, -tip), 2*max(0, tip),
                          2*(mix-abs(tip)), mix/3-abs(tip))
            else:
                tables = local(n-i)
                coeffs = (mix-tip, mix+tip)
            for table, coeff in zip(tables, coeffs, strict=True):
                check(coeff >= 0, "negative coefficient")
                for (x, y), value in table.items():
                    if bias < 0:
                        x, y = flip(x), flip(y)
                    edges[prefix+x, prefix+y] += coeff*value
    for word in alphabet(n):
        a, b = prefix_coefficients(gaps, word)
        residual = (HALF-total)*(a+b)
        check(residual >= 0)
        if residual:
            edges[word, word] += residual
    check(min(edges.values()) >= 0)
    return {key: value for key, value in edges.items() if value}


def physical(x, y):
    """Assign every input and output source to the same date in both worlds."""
    n = len(x)
    check(len(y) == n)
    delay = [1]*n
    i = 0
    while i < n:
        if x[i] == y[i]:
            i += 1
            continue
        delay[i] = 2
        if i+1 < n:
            check(x[i+1] == y[i] and x[i] == y[i+1])
        i += 2
    def dispatch(w):
        batches = [[] for j in range(n+1)]
        for i, d in enumerate(delay):
            check(1 <= d <= 2)
            batches[i+d-1].append(w[i])
        check(sum(map(len, batches)) == n and len(batches[-1]) <= 1)
        return tuple(tuple(sorted(b)) for b in batches[:-1])
    public = dispatch(x)
    check(public == dispatch(y))
    return public


def inspect(gaps, sharpen=False):
    """Check both product marginals independently and reconstruct public records."""
    plan = coupling(gaps, sharpen)
    rows, cols, observed = defaultdict(Q), defaultdict(Q), defaultdict(Q)
    n = len(gaps)
    for (x, y), value in plan.items():
        check(value > 0)
        rows[x] += value
        cols[y] += value
        observed[physical(x, y)] += value
    for x in alphabet(n):
        # Direct product formula instead of the running density calculation.
        for margin, signs in ((rows, gaps), (cols, tuple(-d for d in gaps))):
            target = Q(1)
            for bit, signed in zip(x, signs, strict=True):
                target *= (1+signed if bit else 1-signed)
            check(margin[x] == target, "marginal", x)
    check(sum(observed.values()) == (1 << n))
    return len(plan), len(observed)
