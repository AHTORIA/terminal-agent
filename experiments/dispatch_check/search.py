"""Numerical cross-check of R35. Reconstruct flows without reading a stored witness.

The argument for necessity is separate. This LP tests the sufficient grouped
protocol only. It cannot turn an infeasible grouping into a universal upper
bound. It is intentionally independent of experiments/delay_limits.
"""
from __future__ import annotations

import itertools
import json
import math
import os
import warnings
from collections import defaultdict

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"
import numpy as np
from scipy.optimize import linprog, OptimizeWarning
from scipy.sparse import coo_matrix


def bits(n):
    return itertools.product((0, 1), repeat=n)


def constant(x):
    return {None: x}


def combine(*terms):
    result = defaultdict(float)
    for multiplier, column in terms:
        for key, value in column.items():
            result[key] += multiplier * value
    return dict(result)


def total(columns):
    return combine(*[(1., item) for item in columns])


def times(multiplier, expression):
    return {key: multiplier * val for key, val in expression.items()}


class MassLP:
    def __init__(self):
        self.index = {}
        self.eq, self.ineq = [], []

    def var(self, *label):
        key = self.index.setdefault(label, len(self.index))
        return {key: 1.}

    def force(self, left, right):
        self.eq.append(combine((1., left), (-1., right)))

    def le(self, left, right):
        self.ineq.append(combine((1., left), (-1., right)))

    def solve(self):
        n = len(self.index)

        def matrix(rows):
            triples = [(i, j, v) for i, expr in enumerate(rows)
                       for j, v in expr.items() if j is not None and v]
            r, c, v = zip(*triples)
            return (coo_matrix((v, (r, c)), shape=(len(rows), n)).tocsr(),
                    np.array([-expr.get(None, 0.) for expr in rows]))
        A, b = matrix(self.eq)
        G, h = matrix(self.ineq)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=OptimizeWarning, message="Unrecognized options detected:.*")
            fit = linprog(np.zeros(n), G, h, A, b, bounds=(0., 1.), method="highs-ds",
                          options=dict(threads=1, primal_feasibility_tolerance=1e-9,
                                       dual_feasibility_tolerance=1e-9))
        info = dict(variables=n, equalities=len(b), inequalities=len(h), status=int(fit.status))
        if fit.success:
            violation = max(abs(A @ fit.x - b).max(), (G @ fit.x - h).max(),
                            -fit.x.min(), fit.x.max() - 1.)
            info.update(residual=float(violation))
            if violation > 5e-9:
                raise ArithmeticError("Flow residual too large")
        return info, fit.x


def sign(p, favorite, observed):
    return p if favorite == observed else 1 - p


def mix_mass(lp, doses, opposite):
    """Balance the latent remaining sign after a mixed output."""
    w = total(doses.values())
    for z in (0, 1):
        lp.le(times(opposite / (1+opposite), w), doses[z])


def two(lp, name, context, pair, coincident, new_high, last_high, *, transfer=None):
    # At the first deadline a mandatory x and a current helper u are visible.
    # Send x, or x with one opposite. The next helper is not visible yet.
    f = {}
    rest = defaultdict(list)
    for x, y, u in bits(3):
        capacity = times(sign(new_high, coincident, u), pair[x, y])
        singles = f[x, y, u] = lp.var("one", name, context, x, y, u)
        if x == y == u:
            lp.force(singles, capacity)
        else:
            lp.le(singles, capacity)
            rest[x+y+u-1].append(combine((1., capacity), (-1., singles)))
    mix_mass(lp, {b: total(rest[b]) for b in (0, 1)}, last_high)
    # These masses are SHARED over all already-observed corners and the
    # present helper. No optimization term can trade one corner for another.
    for x in (0, 1):
        alpha = lp.var("alpha", name, x)
        beta = [lp.var("beta", name, x, y) for y in (0, 1)]
        latent = [total(f[x, y, u] for u in (0, 1)) for y in (0, 1)]
        lp.force(total(latent), alpha)
        for y in (0, 1):
            lp.le(beta[y], latent[y])
            uniform = times(last_high, f[x, y, y])
            if transfer is None:
                lp.le(uniform, beta[y])
                continue
            lp.le(uniform, times(transfer, beta[y]))
            excess = combine((1., uniform), (-1., beta[y]))
            t = 1-y
            for supply in (beta[t], times(1-last_high, latent[t]),
                           combine((1., latent[t]), (-1., beta[t]))):
                lp.le(times(6, excess), supply)


def front(high, rho):
    lp = MassLP()
    for corner in bits(5):
        # Sum the probabilities of the first 3 ordered outcomes into 4
        # public count bins. No symmetry reduction on the 32 input corners.
        weights = defaultdict(float)
        for a in bits(3):
            weights[sum(a)] += math.prod(sign(high[11-i], corner[i], z) for i, z in enumerate(a))
        extra = defaultdict(list)
        for s in range(4):
            pair = {}
            for x, y in bits(2):
                raw = weights[s] * sign(high[8], corner[3], x) * sign(high[7], corner[4], y)
                retained = pair[x, y] = lp.var("three", corner, s, x, y)
                cells = [retained]
                # Send d=8 (X) or d=7 (Y) at the first opportunity.
                # If Y is sent, X cannot wait beyond its own deadline.
                for send, late in ((0, 0), (0, 1), (1, 0)):
                    first, left = (x, y) if send == 0 else (y, x)
                    j = s + first
                    if not 1 <= j <= 3:
                        continue
                    var = lp.var("four", corner, s, x, y, send, late)
                    cells.append(var)
                    extra[j, late, left].append(var)
                lp.force(total(cells), constant(raw))
            lp.force(total(pair.values()), lp.var("T", s))
            for c4 in (0, 1):
                two(lp, s, (corner, c4), pair, c4, high[4], high[3], transfer=rho)
        for j in (1, 2, 3):
            for late in (0, 1):
                public = lp.var("earlier", j, late)
                totals = {b: total(extra[j, late, b]) for b in (0, 1)}
                lp.force(total(totals.values()), public)
                q = high[4] * (high[3] if late else 1.)
                mix_mass(lp, totals, q)
    return lp


def tail(high, rho):
    lp = MassLP()
    for c6, c5, c2 in bits(3):
        for raised in (0, 1):
            tilt = rho if raised else 1.
            pair = {}
            for x, y in bits(2):
                mass = sign(high[6], c6, x)*sign(high[5], c5, y)
                pair[x, y] = constant(tilt * mass - (tilt-1) * (x != y) / 2)
                if pair[x, y][None] < 0:
                    raise ValueError("Negative posterior")
            two(lp, -1, (c6, c5, c2, raised), pair, c2, high[2], high[1])
    return lp


def extreme(m, v):
    p = [max(.5, m - d*v) for d in range(12)]
    return math.prod(p[1:12]) - math.prod(1-p[d] for d in range(5, 12))


def root(v):
    lo, hi = .5, 1.
    if not extreme(lo, v) < 0 < extreme(hi, v):
        raise ValueError("Outside this numerical experiment")
    for _ in range(62):
        mid = (lo+hi)/2
        if extreme(mid, v) > 0:
            hi = mid
        else:
            lo = mid
    return lo


def investigate(v=1/64, delta=0., *, exchange=True):
    m = root(v) + delta / 2
    if m - .5 > 12*v + 1e-13:
        raise ValueError("More than 11 active days. This grouping is not applicable.")
    high = [max(.5, m-d*v) for d in range(12)]
    rho = math.prod(high[7:12]) * high[4]*high[3] / math.prod(1-h for h in high[7:12])
    shift = max(1., rho) if exchange else 1.
    if shift >= 1.01 or (1-high[6])*(1-high[5]) <= 1/7 or shift*(1-high[3]) >= high[3]:
        raise ValueError("Sufficient simple exchange bounds not met")
    before = front(high, shift if exchange else None)
    after = tail(high, shift)
    a, x = before.solve()
    b, y = after.solve()
    return dict(drift=v, radius=2*m-1, transfer=shift, gap=extreme(m,v),
                first=a, last=b), (before,x,after,y)


if __name__ == "__main__":
    for label, options in [("separate",dict(exchange=False)),
                           ("joint",{}), ("past_boundary",dict(delta=1e-4))]:
        result, _ = investigate(**options)
        print(label, json.dumps(result))
