"""Reconstruct the whole certificate and run every final network without shortcuts."""
from collections import Counter, defaultdict
from itertools import product
import argparse

from .algebra import SEED_UNIT, check
from .flow import counts as cut_sizes, last_two
from .prefix import BITS, LETTERS, TRIPLE, digits, distribution, law, load, prefix, second

CORNERS = tuple(product(BITS, repeat=2))


def start_three(R, j, states, helpers, target, seeds, fav, low):
    """Decide at H-2 before the H-1 helper preference is available."""
    mixed, rows = {}, {}
    for (y, x, z), v in states.items():
        for i, p in helpers.items():
            rows[y, x, z, i] = v*p
            if i == 2*y or (low and not any((y, x, z))):
                continue
            key = (j, *fav, y, x, z, i)
            mixed[y, x, z, i] = R(seeds[digits(key)], SEED_UNIT)
    for b in BITS:
        pivot = max(t for t in mixed if t[0] == b)
        prescribed = sum(v for out, v in target.items() if out[0] == b)
        mixed[pivot] = sum(amount-mixed.get(k, 0) for k, amount in rows.items()
                           if k[0] == b and k != pivot)+rows[pivot]-prescribed
    left = {b: defaultdict(int) for b in LETTERS}
    check(min(mixed.values()) > 0)
    for (y, x, z, i), value in rows.items():
        together = mixed.get((y, x, z, i), 0)
        check(0 <= together < value)
        left[y][x, z, i] += value-together
        if together:
            new_i = i-(1-y)
            check(0 <= new_i <= 1)
            left[2][x, z, new_i] += together
    for b in LETTERS:
        check(sum(left[b].values()) == sum(v for out, v in target.items() if out[0] == b))
    return left, len(mixed)


def check_one(states, h, W):
    # Compare in units of 1/(1+q) so that neither G nor any input needs
    # division by a polynomial. This tests the actual forced probabilities.
    check(set(states) == {(0,), (1,)} and sum(states.values()) == W)
    q = h[4]*h[3]
    common = W*q
    for pref in CORNERS:
        coeff = distribution(h, (4, 3), pref)
        mixed = 0
        for bit in BITS:
            raw = states[bit,]*(1+q)
            blocked = raw*coeff[2*bit]
            check(0 < blocked < common < raw)
            mixed += raw-common
        check(mixed == W*(1-q))


def case(w, omit):
    sets = load(w)
    R, h, vertices, front = prefix(w, sets["front"])
    counts = Counter()
    defects = []
    laws = {}

    def exercise(rows, n, fresh, target, label, kind="normal"):
        # For the ablation, a valid restricted flow is itself a full witness.
        # If restricted flow fails, keep the exact cut and solve the full network.
        if omit:
            failure = last_two(rows, n, fresh, target, False)
            if failure is not None:
                defects.append((label, n, failure[0], failure[1]))
        if not omit or failure is not None:
            cut = last_two(rows, n, fresh, target, True, strict=None if omit else kind)
            check(cut is None, "infeasible", label, n, cut)
        if not omit:
            closed, proper, active = cut_sizes(n, kind)
            counts["closed"] += closed
            counts["proper"] += proper
            counts["active"] += active
        counts["tail_n"+str(n)] += 1

    for group, priors in vertices.items():
        seeds = sets[group]
        targets, paths = law(R, h, group, seeds, priors)
        laws[group] = targets, paths
        for ix, p in enumerate(priors):
            for a, pref in enumerate(TRIPLE if group == "peak" else TRIPLE[:4]):
                suffix = str(ix)+str(a)
                positions = second(R, h, p, pref, seeds["f"+suffix], targets)
                counts["tables"] += 1
                counts["edges"] += len(seeds["f"+suffix])
                for (e, j), rows in positions.items():
                    W = targets[e, j]
                    check(len(rows) == 2**(3-e) and sum(rows.values()) == W)
                    label = (group, ix, a, e, j)
                    if e == 3:
                        check(rows[()] == W)
                        counts["none"] += 1
                        continue
                    if e == 2:
                        check_one(rows, h, W)
                        counts["one"] += 1
                        continue
                    target = paths[e, j]
                    for fav in CORNERS:
                        q = distribution(h, (4, 3), fav)
                        if e == 1:
                            inp = {(x, z, i): p0*m for (x, z), p0 in rows.items() for i, m in q.items()}
                            exercise(inp, 2, h[2], target, (*label, fav))
                            continue
                        low = (group, ix, a, j) == ("peak", 0, 7, 0)
                        high = (group, ix, a, j) == ("peak", 1, 0, 0) and fav == (0, 0)
                        hidden, cells = start_three(R, j, rows, q, target, seeds["m"+suffix], fav, low)
                        counts["mixed"] += cells
                        for b, remaining in hidden.items():
                            n = 3 if b != 2 else 2
                            goal = {out[1:]: v for out, v in target.items() if out[0] == b}
                            for new in BITS:
                                expanded = defaultdict(int)
                                for (x, z, i), mass in remaining.items():
                                    for value in BITS:
                                        expanded[x, z, i+value] += mass*(h[2] if value == new else 1-h[2])
                                if b == 0 and low:
                                    check(sum(v for (x, z, i), v in expanded.items()
                                              if x == z == 0) == goal[0, 0])
                                    counts["low"] += 1
                                if b == 0 and high and new == 0:
                                    check(expanded[0, 0, 0]*h[1] == goal[0, 0])
                                    check(goal[0, 2]+goal[0, 0] > expanded[0, 0, 0])
                                    counts["high"] += 1
                                mode = ("low" if b == 0 and low else
                                        "high" if b == 0 and high and new == 0 else "normal")
                                exercise(dict(expanded), n, h[1], goal, (*label, fav, b, new), mode)
    check(counts["tail_n2"] == 960 and counts["tail_n3"] == 1472)
    check(counts["none"] == 128 and counts["one"] == 92)
    check(counts["low"] == 8 and counts["high"] == 1 and counts["mixed"] == 5880)
    check(counts["tables"] == 36 and counts["edges"] == 3296)
    check(sum(front.values()) == 1)
    print(dict(w=w, **counts), flush=True)
    if not omit:
        check(counts["closed"] == 2410494 and counts["active"] == 35039)
    if omit:
        totals = dict(Counter((tag[0], tag[3]) for tag, *_ in defects))
        expected = {("peak", 0): 613, ("peak", 1): 84, ("inner", 0): 348, ("inner", 1): 38}
        check(totals == (expected if w == 4 else {}))
        print("restricted failures", len(defects), totals)
        if defects:
            print("largest certified deficit", max(defects, key=lambda x: x[-1]), flush=True)
    return R, h, front, laws


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--wait", type=int, choices=(2, 3, 4))
    cli.add_argument("--ablate", action="store_true", help="also test excluding mandate substitution")
    args = cli.parse_args()
    for w in ([args.wait] if args.wait else (2, 3, 4)):
        case(w, args.ablate)
