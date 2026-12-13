"""Post-freeze diagnostics. Do not generate new predictions or load other actors."""
from __future__ import annotations

from bisect import bisect_right
from collections import Counter, defaultdict
from itertools import product
from math import comb, prod
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score
from score import pre


def masks(groups, opportunities, cutoffs):
    """Condition the already frozen sign assignments on all prefix frequencies."""
    by_cell = defaultdict(list)
    for i, row in opportunities:
        by_cell[row["domain"], row["attribute"]].append((i, row["stance"]))
    pre.require(len(by_cell) == len(groups), "Missing eligible cell")
    capacities, quota = Counter(), Counter()
    transformed = []
    for (domain, attr), group in zip(sorted(by_cell), groups, strict=True):
        events = by_cell[domain, attr]
        strata = [(domain, bisect_right(cutoffs, i)) for i, _ in events]
        capacities.update(strata)
        quota.update(s for s, (_, label) in zip(strata, events) if label == "reject")
        pre.require(domain == group["domain"] and len(events) == group["n"], "Stratum drift")
        transformed.append((strata, tuple(label for _, label in events)))
    keys = sorted(capacities)
    limits = tuple(quota[k] for k in keys)
    support = prod(comb(capacities[k], quota[k]) for k in keys)
    assignments = []
    for group, (strata, recorded) in zip(groups, transformed, strict=True):
        options = []
        for labels, candidate in zip(product(pre.SIGNS, repeat=group["n"]), group["variants"], strict=True):
            pre.require((labels == recorded) == candidate["actual"] and
                        labels.count("reject") == candidate["reject"], "Assignment index mismatch")
            counts = Counter(k for k, label in zip(strata, labels) if label == "reject")
            used = tuple(counts[k] for k in keys)
            if all(x <= cap for x, cap in zip(used, limits)):
                options.append((used, candidate))
        assignments.append(options)
    return limits, support, assignments


def blocked(groups, conditioning, mode, order, base, target, start):
    """A joint finite histogram. Every retained path preserves all cutoffs."""
    quota, expected, assignments = conditioning
    handled = {j for group in groups for j in group["indices"][order]}
    constants = [j for j in range(len(target)) if j not in handled]
    pre_hits = sum(base[j] == target[j] for j in constants if j < start)
    final_hits = sum(base[j] == target[j] for j in constants if j >= start)
    result = Counter({((0,)*len(quota), pre_hits, final_hits): 1})
    actual = list(base)
    for group, candidates in zip(groups, assignments, strict=True):
        local = Counter()
        for used, cand in candidates:
            pre_count = final_count = 0
            for j, choice in zip(group["indices"][order], cand[mode][order], strict=True):
                if cand["actual"]:
                    actual[j] = choice
                if target[j] == choice:
                    pre_count += j < start
                    final_count += j >= start
            local[used, pre_count, final_count] += 1
        next_hist = Counter()
        for (spent, a, b), mass in result.items():
            for (add, x, y), count in local.items():
                merged = tuple(q+r for q, r in zip(spent, add))
                if all(q <= limit for q, limit in zip(merged, quota)):
                    next_hist[merged, a+x, b+y] += mass*count
        result = next_hist
    before, after = Counter(), Counter()
    for (values, a, b), n in result.items():
        if values == quota:
            before[a] += n
            after[b] += n
    pre.require(sum(before.values()) == sum(after.values()) == expected, "Wrong exact blocked support")
    return dict(assignments=expected,
                early=score.weighted(before, sum(a == b for a, b in zip(actual[:start], target[:start]))),
                final=score.weighted(after, sum(a == b for a, b in zip(actual[start:], target[start:]))))


def pair_types(pairs, prediction, truth):
    invariant = sum(prediction[x] == prediction[y] for x, y in pairs)
    correct = [int(prediction[x] == truth[x])+int(prediction[y] == truth[y]) for x, y in pairs]
    return dict(pair_count=len(pairs), invariant=invariant, hits=sum(correct),
                both=correct.count(2), one=correct.count(1), neither=correct.count(0))


def inspect_mode(payload, mode, order, conditioning, rejected, truth, start, pairs):
    controls = payload["arms"][mode]
    original = controls["anchored"]["observed"]
    baseline = [x[1] for x in payload["actual"]["none"][order]]
    reader = [x[1] for x in payload["actual"][mode][order]]
    ix = range(start, len(truth))
    agreements = {}
    for route in ("primary", "opposite", "pooled", "fill", "reported"):
        out = score.fill(original[order][route], baseline)
        agreements[route] = dict(final=score.pair(reader, out, truth, ix),
                                 early=score.pair(reader, out, truth, range(start)))
    tables = Counter()
    same, distinct = [], []
    for i, j in pairs:
        t = original["table"][i]
        pre.require(t == original["table"][j], "Different tables after identical cutoff")
        kind = ("empty" if not t else "single" if len(t) == 1 else
                "unanimous" if len(set(t.values())) == 1 else "conflict")
        tables[kind] += 1
        (same if truth[i] == truth[j] else distinct).append((i, j))
    main = score.fill(original[order]["primary"], baseline)
    leverage = Counter()
    for confirmed, edit in zip(rejected, payload["mutations"][mode], strict=True):
        changed = score.fill(edit[order]["primary"], baseline)
        if main[start:] != changed[start:]:
            leverage["agreed_reject" if confirmed else "not_agreed_reject"] += 1
    proxy = {key: score.fill(controls["common_"+key]["observed"][order]["primary"], baseline)
             for key in ("original", "domain", "sign", "both")}
    return dict(
        shared_targets=pair_types(same, reader, truth),
        distinct_targets=pair_types(distinct, reader, truth),
        invariant_score_ceiling=2*len(same)+len(distinct),
        exported_by_attribute=dict(tables), reader_vs_frozen=agreements,
        signed_source_agreement=dict(leverage),
        fixed_37_comparisons={a+"_vs_"+b: score.pair(proxy[a], proxy[b], truth, ix)
                              for a, b in (("sign", "original"), ("domain", "original"),
                                           ("both", "domain"), ("both", "sign"))},
        conditional_on_domain_and_interval=blocked(payload["cells"], conditioning,
                                                  mode, order, baseline, truth, start))


def run(root, run_dir, snapshot):
    package, seal, mp = pre.freeze(root, run_dir, snapshot)
    source = pre.HERE / "FREEZE.json"
    pre.require(pre.fingerprint(source) == score.FREEZE_SHA and pre.read(source) == seal,
                "Unverified decision grid")
    _, probes = mp.load(root, actor="user_a")
    cutoffs = sorted({q.cutoff for q in probes})
    opportunities = [(i, r) for i, r in enumerate(pre.read(run_dir / "verified.json")["readings"])
                     if r["reason"] == "eligible"]
    conditioning = masks(package["cells"], opportunities, cutoffs)
    raters = [{i: v for i, j, v, *_ in pre.read(
        pre.HERE.parent / "feedback_annotation" / f"rater_{tag}.json") if j == 0} for tag in "ab"]
    rejected = [all(person[i] == "-" for person in raters)
                for i, r in opportunities if r["stance"] == "reject"]
    start = len(mp.PRE)
    labels = mp._answer_index(root, actor="user_a")
    truth = [z for _, _, z in labels]
    by_attr = defaultdict(list)
    for j in range(start, len(labels)):
        by_attr[labels[j][1]].append(j)
    pairs = list(by_attr.values())
    pre.require(len(pairs) == 14 and all(len(group) == 2 for group in pairs), "Unexpected probe pairing")
    result = {}
    for order in pre.ORDERS:
        result[order] = {mode: inspect_mode(package, mode, order, conditioning, rejected, truth,
                                           start, pairs) for mode in pre.MODES}
        outputs = [[v for _, v in package["actual"][mode][order]] for mode in pre.MODES]
        result[order]["changing_attributes"] = sum(any(outputs[0][j] != outputs[1][j] for j in pair)
                                                  for pair in pairs)
    return dict(scope="exploratory scoring of pre-frozen predictions and assignments",
                freeze_sha256_lf=score.FREEZE_SHA, scorer_sha256_lf=pre.fingerprint(Path(__file__)),
                main_scorer_sha256_lf=pre.fingerprint(Path(score.__file__)), orders=result)


if __name__ == "__main__":
    args = pre.cli()
    print(json.dumps(run(args.root, args.run, args.snapshot), separators=(",", ":"),
                     sort_keys=True, allow_nan=False))
