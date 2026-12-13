"""R14P checks using only aggregate scores and the released canonical choices.

No original benchmark, per-item reference labels, model or inference. This module
does not reconstruct labels, including when comparing multiple algorithms.
"""
from __future__ import annotations

from math import isclose

from joint import project

ORDERS = ("forward", "reverse")
PRE, FINAL = 5, 28
N = PRE + FINAL
METRICS = ("psa", "pre", "cs", "pet")


def check(condition, why):
    if not condition:
        raise ValueError(why)


def count(x):
    return type(x) is int and x >= 0


def rate(n, d):
    return n / d if d else None


def close(x, y):
    return type(x) in (int, float) and isclose(x, y, abs_tol=1e-10, rel_tol=0)


def units(x, denominator):
    if not denominator:
        check(x is None, "Missing pairs must be undefined")
        return 0
    check(type(x) in (int, float) and 0 <= x <= 1, "Invalid rate")
    n = round(x * denominator)
    check(close(x, n / denominator), "Rate not on the declared count lattice")
    return n


def pair(data, name, denominator):
    row = data[name]
    check(type(row) is list and len(row) == 2 and all(map(count, row))
          and row[1] == denominator and row[0] <= row[1], "Invalid counts for " + name)
    return row[0]


def unpack(trial):
    pred = trial["choices"]
    check(type(pred) is list and len(pred) == N and all(type(x) is int and -1 <= x <= 2 for x in pred),
          "Invalid canonical prediction")
    m = trial["metrics"]
    check(count(m["invalid"]) and pred.count(-1) == m["invalid"], "Failure count mismatch")
    counts = m["counts"]
    c = counts["cs"][1]
    check(count(c) and c <= FINAL // 2, "Invalid number of context pairs")
    den = dict(psa=FINAL, pre=PRE, pet=PRE, cs=c)
    hit = {k: pair(counts, k, n) for k, n in den.items()}
    for k in ("psa", "pet", "cs"):
        check(units(m[k], den[k]) == hit[k], "Rate and count mismatch")
    ip, it = pred[:PRE].count(-1), pred[PRE:].count(-1)
    check(hit["psa"] <= FINAL - it and hit["pre"] <= PRE - ip, "Invalid choice counted as a hit")
    # E3/E4 give the number of correct cells, not the number of successful pairs.
    e3 = units(m["auxiliary"]["e3_cellwise"], 2 * c)
    e4 = units(m["auxiliary"]["e4_cellwise"], 2 * PRE)
    both, pre, total = hit["pet"], hit["pre"], hit["psa"]
    post = e4 - pre
    cells = dict(both=both, pre_only=pre - both, post_only=post - both, neither=PRE - e4 + both)
    check(all(map(count, cells.values())) and sum(cells.values()) == PRE
          and 0 <= total - post <= FINAL - PRE, "Impossible PET/E4 table")
    context = dict(both=hit["cs"], one=e3 - 2 * hit["cs"], neither=c - e3 + hit["cs"])
    check(all(map(count, context.values())) and sum(context.values()) == c
          and 0 <= total - e3 <= FINAL - 2 * c, "Impossible CS/E3 table")
    return dict(hits=hit, denominators=den, invalid_pre=ip, invalid_final=it,
                e3_hits=e3, e4_hits=e4, change_post_hits=post, other_final_hits=total-post,
                pet_cells=cells, cs_pairs=context)


def paired_bounds(f, r, hf, hr, *, max_ternary):
    """Outer bounds for same-probe correctness in both orders.

    Count feasible totals only. For D valid disagreements, at least D - T of
    them must be binary (hence exactly one hit). Never assign a reference to
    a question. For N=28, T=8 since four of 14 axes have three options.
    """
    s = d = x = y = z = forced_elsewhere = 0
    for a, b in zip(f, r, strict=True):
        if 2 in (a, b) and (a == b or -1 in (a, b)):
            forced_elsewhere += 1
        if a == b == -1:
            z += 1
        elif a == -1:
            y += 1
        elif b == -1:
            x += 1
        elif a == b:
            s += 1
        else:
            d += 1
    check(sum(a == 2 or b == 2 for a, b in zip(f, r, strict=True)) <= max_ternary,
          "Observed more third-option positions than possible")
    possible = []
    # Third options seen in equal or single-valid cells cannot free a
    # disagreement from its binary requirement.
    min_binary_disagreements = max(0, d - max_ternary + forced_elsewhere)
    for both in range(min(s, hf, hr) + 1):
        a, b = hf - both, hr - both
        if max(0, a - x) + max(0, b - y) <= d and a + b >= min_binary_disagreements:
            possible.append(both)
    check(possible, "Inconsistent order scores and choices")
    return dict(valid_equal=s, valid_changed=d, forward_only_valid=x, reverse_only_valid=y,
                both_invalid=z, changed=d+x+y, total=len(f), valid_change_rate=rate(d, s+d),
                change_rate=rate(d+x+y, len(f)), robust=[min(possible), max(possible)])


def paired(row):
    trial = row["outcomes"]
    check(set(trial) == set(ORDERS), "Both menu orders are mandatory")
    info = {k: unpack(trial[k]) for k in ORDERS}
    a, b = (info[o] for o in ORDERS)
    den = a["denominators"]
    check(den == b["denominators"], "Context denominator depends on menu order")
    f, r = (trial[o]["choices"] for o in ORDERS)
    parts = {}
    for k, sl, t in (("pre", slice(PRE), PRE), ("psa", slice(PRE, N), 8)):
        parts[k] = paired_bounds(f[sl], r[sl], a["hits"][k], b["hits"][k], max_ternary=t)
    changed = sum(x["changed"] for x in parts.values())
    check(count(row["order_sensitive"]) and changed == row["order_sensitive"], "Sensitivity mismatch")
    robust = {k: parts[k]["robust"][:] for k in parts}
    for k, shifts in (("cs", parts["psa"]["changed"]), ("pet", changed)):
        x, y = a["hits"][k], b["hits"][k]
        check(abs(x-y) <= shifts, "Pair score changed without a corresponding choice")
        lower = max(0, x + y - den[k], (x + y - shifts + 1) // 2)
        cap = robust["psa"][1] // 2 if k == "cs" else min(robust["pre"][1], robust["psa"][1])
        upper = min(x, y, cap)
        check(lower <= upper, "Impossible pair intersection")
        robust[k] = [lower, upper]
    broad = {k:v[:] for k,v in robust.items()}
    if "both_orders" in row:
        check(set(row["both_orders"]) == set(METRICS), "Unexpected joint metrics")
        for k in METRICS:
            n = pair(row["both_orders"], k, den[k])
            check(robust[k][0] <= n <= robust[k][1], "Reported joint count outside aggregate bounds")
            robust[k] = [n, n]
    # An exact all-order pair consumes correct final decisions. Context and
    # change pairs can overlap, so their lower requirements must not be added.
    check(2 * robust["cs"][0] <= robust["psa"][1]
          and robust["pet"][0] <= min(robust["pre"][1], robust["psa"][1]),
          "Joint pair totals exceed joint cell totals")
    limits = project(a,b,broad)
    robust = project(a,b,robust) if "both_orders" in row else limits
    return dict(orders=info, sensitivity=parts, robust=robust, aggregate_only=limits, unlinked=broad,
                joint_from_scorer="both_orders" in row)
