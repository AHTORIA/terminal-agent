"""Rare and noisy audit sensitivity in the referee report, exact rational tests."""
from collections import defaultdict
from fractions import Fraction as F
from itertools import product
from math import comb, prod

from .root import isolate, need


def comparison(n, pi, q):
    """Joint atom masses under all-zero and all-one inputs, by counts."""
    need(0 <= pi <= 1 and F(1, 2) <= q <= 1 and n >= 1)
    for j in range(n+1):
        selection = comb(n, j)*pi**j*(1-pi)**(n-j)
        if not selection:
            continue
        for t in range(j+1):
            mult = selection*comb(j, t)
            a = mult*q**t*(1-q)**(j-t)
            b = mult*q**(j-t)*(1-q)**t
            if a or b:
                yield 2*t-j, a, b


def performance(n, pi, q):
    atoms = list(comparison(n, pi, q))
    need(sum(a for _, a, _ in atoms) == sum(b for _, _, b in atoms) == 1)
    overlap = sum(min(a, b) for _, a, b in atoms)
    bayes_is = sum(min(a+b, 20*a, 20*b) for _, a, b in atoms)
    need(2 >= bayes_is >= 2*overlap >= 2*(1-pi*(2*q-1))**n)
    remaining = F(9, 10)
    beta = F(0)
    dual = F(0)
    for _, a, b in sorted(atoms, reverse=True):
        if not a or not remaining:
            continue
        take = min(a, remaining)
        dual = b/a
        beta += take*dual
        remaining -= take
    need(not remaining)
    need(beta == F(9, 10)*dual-sum(max(0, dual*a-b) for _, a, b in atoms))
    need(F(9, 10) >= beta >= overlap-F(1, 10))
    return overlap, beta, bayes_is


def check_kernel():
    """The common simulation kernel works for all four pairs of hidden bits."""
    checks = 0
    for pi, q in product((F(0), F(1, 3), F(1)), (F(1, 2), F(7, 10), F(1))):
        def law(u):
            return (1-pi, pi*(q if u == 0 else 1-q), pi*(q if u == 1 else 1-q))
        for x, y in product((0, 1), repeat=2):
            if x == y:
                kernel = [law(x)]*3
            else:
                mapping = (0, 1+x, 1+y)
                kernel = [[int(v == u) for u in range(3)] for v in mapping]
            for h, bit in enumerate((x, y)):
                image = tuple(sum(law(h)[i]*kernel[i][j] for i in range(3)) for j in range(3))
                need(image == law(bit))
                checks += 1
    return checks


def enumerate_words(n, pi, q):
    actual = defaultdict(lambda: [0, 0])
    coin = {0: 1-pi, 1: pi*q, -1: pi*(1-q)}
    for symbols in product(coin, repeat=n):
        actual[sum(symbols)][0] += prod(coin[i] for i in symbols)
        actual[sum(symbols)][1] += prod(coin[-i] for i in symbols)
    target = defaultdict(lambda: [0, 0])
    for score, a, b in comparison(n, pi, q):
        target[score][0] += a
        target[score][1] += b
    need(actual == target)


def floor10(x):
    i = (x*10**10)//1
    return f"{i//10**10}.{i%10**10:010d}"


def main():
    print(dict(kernel_checks=check_kernel()))
    for n in range(1, 7):
        enumerate_words(n, F(2, 3), F(5, 9))
        performance(n, F(2, 3), F(5, 9))
        need(performance(n, F(1), F(1)) == (0, 0, 0))
        need(performance(n, F(1), F(1, 2)) == (1, F(9, 10), 2))
    base = 2*F(isolate(240)[0], 64*2**240)-1
    for pi, q in [(F(1, 10000), F(1)), (F(1), F(101, 200))]:
        overlap, beta, score = performance(100, pi, q)
        if q == 1:
            need(overlap == (1-pi)**100 and score == 2*overlap)
        else:
            need((q/(1-q))**100 < 19 and score == 2)
        print(dict(pi=str(pi), q=str(q), overlap=floor10(overlap), beta=floor10(beta),
                   mae=floor10(overlap*base), width=floor10(2*beta*base),
                   interval_score=floor10(score*base)))


if __name__ == "__main__":
    main()
