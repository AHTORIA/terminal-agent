"""Score the frozen user_a diagnostics only. Exports are aggregate counts."""
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import product
from math import comb, prod
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import predict as pre

FREEZE_SHA = "fd8aaa7c7ce05b8275bde3dd94e6ebba950b04e5253b16c8590498104ecd9417"


def fill(proposed, baseline):
    return [p if p is not None else b for p, b in zip(proposed, baseline, strict=True)]


def pair(a, b, truth, indices):
    """First-only and second-only count correct predictions, not mere changes."""
    idx = list(indices)
    n = len(idx)
    f = sum(a[j] == truth[j] and b[j] != truth[j] for j in idx)
    s = sum(b[j] == truth[j] and a[j] != truth[j] for j in idx)
    both = sum(a[j] == b[j] == truth[j] for j in idx)
    return dict(n=n, same=sum(a[j] == b[j] for j in idx), first_only=f, second_only=s,
                both=both, neither=n-both-f-s)


def weighted(hist, actual):
    mass = sum(hist.values())
    pre.require(mass and hist[actual], "Actual response missing from permutation support")

    def quantile(percent):
        running = 0
        for number, count in sorted(hist.items()):
            running += count
            if 100*running >= percent*mass:
                return number

    tail = sum(v for k, v in hist.items() if k >= actual)
    return dict(observed=actual, min=min(hist), max=max(hist), mean=sum(k*v for k, v in hist.items())/mass,
                p05_p50_p95=[quantile(v) for v in (5, 50, 95)], tie=hist[actual],
                at_least=tail, fraction_at_least=tail/mass)


def randomization(groups, mode, order, scheme, baseline, truth, start):
    """Exact convolution over cells. No independence assumption about probes."""
    blocks = defaultdict(list)
    for i, cell in enumerate(groups):
        key = {"global": "all", "domain": cell["domain"], "domain_action": i}[scheme]
        blocks[key].append(cell)
    assigned = [j for cell in groups for j in cell["indices"][order]]
    pre.require(len(set(assigned)) == len(assigned), "A probe was counted twice")
    pending = set(range(len(truth))) - set(assigned)
    untouched = (sum(baseline[j] == truth[j] for j in pending if j < start),
                 sum(baseline[j] == truth[j] for j in pending if j >= start))
    total = Counter({untouched: 1})
    expected = 1
    varying = set()
    actual = list(baseline)
    for segment in blocks.values():
        size = sum(c["n"] for c in segment)
        quota = sum(c["reject"] for c in segment)
        if scheme == "domain_action":
            expected *= prod(comb(n, r) for c in segment for n, r in c["strata"])
        else:
            expected *= comb(size, quota)
        joint = Counter({(0, 0, 0): 1})
        for cell in segment:
            indices = cell["indices"][order]
            choices = defaultdict(set)
            local = Counter()
            for candidate in cell["variants"]:
                k = candidate["reject"]
                if scheme == "domain_action" and not candidate["same_action_counts"]:
                    continue
                # Every retained cell assignment can be completed in the block.
                if not 0 <= quota-k <= size-cell["n"]:
                    continue
                x = y = 0
                for j, p in zip(indices, candidate[mode][order], strict=True):
                    choices[j].add(p)
                    if candidate["actual"]:
                        actual[j] = p
                    if p == truth[j]:
                        x += j < start
                        y += j >= start
                local[k, x, y] += 1
            varying.update(j for j in indices if len(choices[j]) > 1)
            fresh = Counter()
            for (k, x, y), a in joint.items():
                for (r, xx, yy), b in local.items():
                    if k+r <= quota:
                        fresh[k+r, x+xx, y+yy] += a*b
            joint = fresh
        fresh = Counter()
        for (x, y), a in total.items():
            for (k, xx, yy), b in joint.items():
                if k == quota:
                    fresh[x+xx, y+yy] += a*b
        total = fresh
    pre.require(sum(total.values()) == expected, "Frequency-preserving support mismatch")
    early, final = Counter(), Counter()
    for (x, y), weight in total.items():
        early[x] += weight
        final[y] += weight
    return dict(assignments=expected,
                variable_final=sum(j >= start for j in varying),
                variable_early=sum(j < start for j in varying),
                final=weighted(final, sum(p == z for p, z in zip(actual[start:], truth[start:]))),
                early=weighted(early, sum(p == z for p, z in zip(actual[:start], truth[:start]))))


def mutation_effect(payload, mode, order, baseline, truth, start):
    ref = payload["arms"][mode]["anchored"]["observed"]
    full = fill(ref[order]["primary"], baseline)
    touched, rescued, harmed = set(), set(), set()
    table_count = changed_sources = n_pairs = 0
    for alt in payload["mutations"][mode]:
        proposed = fill(alt[order]["primary"], baseline)
        table_count += alt["table"][start:] != ref["table"][start:]
        diff = {j for j in range(start, len(truth)) if proposed[j] != full[j]}
        changed_sources += bool(diff)
        n_pairs += len(diff)
        touched.update(diff)
        rescued.update(j for j in diff if full[j] == truth[j])
        harmed.update(j for j in diff if proposed[j] == truth[j])
    return dict(rejected_slots=len(payload["mutations"][mode]), altering_final_table=table_count,
                changing_choices=changed_sources, source_choice_pairs=n_pairs,
                distinct_choices=len(touched), corrected_by_observed=len(rescued),
                broken_by_observed=len(harmed))


def compare_direct(signals, order, route, counts, baseline, gold_domains, truth, start):
    """Pair observed and copy-only under precisely the same selection convention."""
    evaluated, selected = {}, []
    final = range(start, len(truth))
    for key in ("observed", "copy"):
        by_route = signals[key][order]
        if route == "gold":
            tip = [by_route[d][j] for j, d in enumerate(gold_domains)]
        else:
            tip = by_route[route]
        prediction = fill(tip, baseline)
        selected.append(prediction)
        changed = pair(prediction, baseline, truth, final)
        evaluated[key] = dict(counts=counts(prediction),
                              covered=sum(tip[j] is not None for j in final),
                              covered_hits=sum(tip[j] == truth[j] for j in final),
                              changed=len(final)-changed["same"], repair=changed["first_only"],
                              damage=changed["second_only"])
    evaluated["observed_vs_copy"] = pair(*selected, truth, final)
    return evaluated


def partition(indices, tag, a, b, truth):
    bins = defaultdict(list)
    for j in indices:
        bins[tag(j)].append(j)
    return {name: pair(a, b, truth, js) for name, js in bins.items()}


def readout(payload, mode, order, baseline, gold_domains, truth, start):
    actual = payload["actual"]
    final = range(start, len(truth))
    none_d = [d for d, _ in actual["none"][order]]
    reader = [v for _, v in actual[mode][order]]
    emitted = [d for d, _ in actual[mode][order]]
    observed = payload["arms"][mode]["anchored"]["observed"]
    tips = observed[order]["primary"]
    reported = observed[order]["reported"]
    diagnostic = {}
    for name, tip in (("none", tips), ("reader", reported)):
        covered = [j for j in final if tip[j] is not None]
        missing = [j for j in final if tip[j] is None]
        diagnostic[name] = dict(
            covered_reader_vs_setting=pair(reader, tip, truth, covered),
            uncovered_reader_vs_none=pair(reader, baseline, truth, missing),
            reader_vs_filled_projection=pair(reader, fill(tip, baseline), truth, final))

    def which(j):
        table = observed["table"][j]
        own = table.get(gold_domains[j])
        other = pre.project(table, gold_domains[j], "opposite")
        if own is None and other is None:
            return "no_domain_candidate"
        if reader[j] is not None and reader[j] == own == other:
            return "both_match"
        if own is not None and reader[j] == own:
            return "target_only_match"
        if other is not None and reader[j] == other:
            return "other_only_match"
        return "matches_neither"

    same = lambda j: "same" if none_d[j] == emitted[j] else "switched"
    is_true = lambda j: "correct_domain" if emitted[j] == gold_domains[j] else "other_domain"
    return dict(reported_domain_all=dict(Counter(emitted)), domain_correct=sum(
                emitted[j] == gold_domains[j] for j in final), emitted_vs_none=pair(reader, baseline, truth, final),
                reader_vs_none_by_route_change=partition(final, same, reader, baseline, truth),
                reader_vs_none_by_emitted_domain=partition(final, is_true, reader, baseline, truth),
                reader_vs_none_by_target_match=partition(final, which, reader, baseline, truth),
                agreement=diagnostic)


def evaluation(payload, mp, labels):
    methods, actual = payload["arms"], payload["actual"]
    start = len(mp.PRE)
    gold_domains = ["professional" if d == "work" else d for d, _, _ in labels]
    truth = [choice for _, _, choice in labels]
    final = range(start, len(truth))
    pre.require([a for _, a, _ in labels] == payload["attributes"], "Probe answer index misalignment")
    published = pre.read(pre.STAGE)["algorithms"]
    result = {"observation": payload["summary"], "orders": {}}

    def counts(choices):
        return mp._compute(labels, choices)["counts"]

    for order in pre.ORDERS:
        summary = {}
        choices = {arm: [k for _, k in actual[arm][order]] for arm in pre.ARMS}
        base = choices["none"]
        for arm, actions in choices.items():
            metrics = mp._compute(labels, actions)
            pre.require(metrics == published[arm]["outcomes"][order]["metrics"],
                        "Published metrics and actual choices disagree")
            summary[arm] = metrics["counts"]
        domains = [d for d, _ in actual["none"][order]]
        phase = dict(observed_reader_counts=summary,
                     none_domain_distribution_all=dict(Counter(domains)),
                     none_domain_correct=sum(domains[j] == gold_domains[j] for j in final), methods={})
        for mode in pre.MODES:
            out = {}
            source = methods[mode]
            for channel, variants in source.items():
                routes = ("primary", "gold")
                if channel == "anchored":
                    routes = ("primary", "same", "opposite", "pooled", "fill", "reported", "gold")
                out[channel] = {key: compare_direct(variants, order, key, counts, base, gold_domains,
                                                    truth, start) for key in routes}
            out["single_reject"] = mutation_effect(payload, mode, order, base, truth, start)
            out["actual_readout"] = readout(payload, mode, order, base, gold_domains, truth, start)
            out["exact_permutations"] = {
                scheme: randomization(payload["cells"], mode, order, scheme, base, truth, start)
                for scheme in ("domain", "global", "domain_action")}
            for item in out["exact_permutations"].values():
                measured = out["anchored"]["primary"]["observed"]["counts"]
                pre.require(item["final"]["observed"] == measured["psa"][0] and
                            item["early"]["observed"] == measured["pre"][0], "Permutation origin drift")
            phase["methods"][mode] = out
        left, right = pre.MODES
        l = methods[left]["anchored"]["observed"]
        r = methods[right]["anchored"]["observed"]
        u, v = choices[left], choices[right]
        explained = lambda j: "equal" if l["table"][j] == r["table"][j] else "different"
        chosen = lambda j: "equal" if l[order]["primary"][j] == r[order]["primary"][j] else "different"
        phase["reader_pair_last_vs_fast"] = dict(
            all=pair(u, v, truth, final),
            by_attribute_table=partition(final, explained, u, v, truth),
            by_recommendation=partition(final, chosen, u, v, truth),
            direct_projection=pair(fill(l[order]["primary"], base), fill(r[order]["primary"], base), truth, final))
        result["orders"][order] = phase
    return result


def run(root, run_dir, snapshot):
    payload, seal, mp = pre.freeze(root, run_dir, snapshot)
    path = pre.HERE / "FREEZE.json"
    pre.require(pre.fingerprint(path) == FREEZE_SHA and seal == pre.read(path),
                "Counterfactual prediction set does not match the frozen no-label projection")
    # No scoring label access before all original and counterfactual vectors
    # and all possible within-cell sign assignments have passed the same lock.
    labels = mp._answer_index(root, actor="user_a")
    return dict(freeze_sha256_lf=FREEZE_SHA,
                scorer_sha256_lf=pre.fingerprint(Path(__file__)),
                scope="single public synthetic development archive, frozen local outputs",
                **evaluation(payload, mp, labels))


if __name__ == "__main__":
    args = pre.cli()
    print(json.dumps(run(args.root, args.run, args.snapshot), separators=(",", ":"),
                     sort_keys=True, allow_nan=False))
