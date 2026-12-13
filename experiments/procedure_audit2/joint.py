"""Aggregate transport bounds. No lookup, estimation or recovery of item labels.

The item pairings are intentionally withheld. Relax each family of pairings
separately; True overlap of the two families can only make intervals narrower.
"""
from __future__ import annotations

from functools import lru_cache
from itertools import permutations


@lru_cache(maxsize=2048)
def context(left, right):
    """Feasible (shared correct pairs, shared correct cells) given 0/1/2 margins.

    In the two-by-two remainder, a pair scored 1 each way can put the two
    hits on the same endpoint or on different endpoints. Both are allowed.
    """
    f0, f1, f2 = left
    r0, r1, r2 = right
    n = sum(left)
    if sum(right) != n:
        raise ValueError("Context totals disagree")
    possibilities = set()
    for both in range(max(0, f2+r2-n), min(f2,r2)+1):
        # Rows 2 to columns 1 and 0. Columns 2 from rows 1 and 0.
        for a in range(max(0, f2-both-r0), min(f2-both,r1)+1):
            for b in range(max(0, r2-both-f0), min(r2-both,f1)+1):
                shared = 2*both + a + b
                # Matching as many of the remaining 1s as possible, then
                # flipping the endpoint in any subset realizes the interval.
                for j in range(min(f1-b,r1-a)+1):
                    possibilities.add((both, shared+j))
    return frozenset(possibilities)


@lru_cache(maxsize=2048)
def transition(left, right):
    """Possible overlaps for before/after pairs from the two 4-cell tables.

    Each table counts neither, post only, pre only, both. A permutation
    enumerates couplings of the anonymous pairs, never named items.
    """
    if sum(left) != sum(right) or sum(left) > 5:
        raise ValueError("Change tables differ, or exceed the five-pair protocol")

    def expand(table):
        return tuple(k for k, n in enumerate(table) for _ in range(n))

    f = expand(left)
    possibilities = set()
    for r in set(permutations(expand(right))):
        shared = [x & y for x, y in zip(f, r, strict=True)]
        possibilities.add((shared.count(3), sum(bool(s & 2) for s in shared),
                              sum(bool(s & 1) for s in shared)))
    return frozenset(possibilities)


def outside(forward, reverse, n):
    """Overlap range for remaining disjoint final cells, inclusive."""
    return max(0, forward+reverse-n), min(forward, reverse)


def project(f, r, bounds):
    """Combine individual outer bounds and two anonymous coupling constraints.

    An exact joint field from a scorer enters as point bounds. Reject an
    inconsistent cross-metric report even when each field passes in isolation.
    """
    def stat(row, group, keys):
        return tuple(row[group][k] for k in keys)
    def allowed(k, x):
        return bounds[k][0] <= x <= bounds[k][1]
    def indices(k):
        return range(bounds[k][0], bounds[k][1]+1)

    total = f["denominators"]["psa"]
    n_cs = f["denominators"]["cs"]
    n_change = f["denominators"]["pet"]
    cs_obs = [stat(row, "cs_pairs", ("neither","one","both")) for row in (f,r)]
    pet_obs = [stat(row, "pet_cells", ("neither","post_only","pre_only","both")) for row in (f,r)]
    cs_lo, cs_hi = outside(f["hits"]["psa"] - f["e3_hits"], r["hits"]["psa"] - r["e3_hits"],
                           total-2*n_cs)
    pet_lo, pet_hi = outside(f["other_final_hits"], r["other_final_hits"], total-n_change)
    shared = {k:set() for k in ("psa", "pre", "cs", "pet", "changed_post", "other_final")}
    for final in indices("psa"):
        domains = {p for p,c in context(*cs_obs)
                   if allowed("cs",p) and cs_lo <= final-c <= cs_hi}
        if not domains:
            continue
        for p, pre, post in transition(*pet_obs):
            if allowed("pet",p) and allowed("pre",pre) and pet_lo <= final-post <= pet_hi:
                shared["psa"].add(final)
                shared["pre"].add(pre)
                shared["cs"].update(domains)
                shared["pet"].add(p)
                shared["changed_post"].add(post)
                shared["other_final"].add(final-post)
    if not shared["psa"]:
        raise ValueError("No aggregate coupling of the reported cell and pair scores")
    return {k:[min(v), max(v)] for k,v in shared.items()}
