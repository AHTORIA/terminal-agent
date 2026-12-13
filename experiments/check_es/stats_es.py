"""Paired estimates for frozen retrieval contrasts and separately labeled diagnostics."""
from __future__ import annotations

from collections import Counter
from itertools import product
from math import fsum
from statistics import mean

import numpy as np

from integrity_es import RESULTS, document, r09, require


def check(observed, expected):
    require(bool(np.allclose(observed, expected, rtol=0, atol=2.1e-8)), "Published statistic disagrees")


def interval(values):
    return np.quantile(values, [.025, .975]).tolist()


def flip(values):
    values = np.asarray(values)
    outcomes = np.array(list(product((-1., 1.), repeat=len(values))))
    permutations = (outcomes * values).sum(axis=1)
    return float(np.mean(np.abs(permutations) >= abs(sum(values)) - 1e-12))


def paired(values, blocks, seed=1729, *, extra=False):
    """values contains one difference per eligible question, including zeros."""
    grouped = [[values[k] for k in keys if k in values] for keys in blocks]
    grouped = [g for g in grouped if g]
    sizes = np.array(list(map(len, grouped)))
    numer = np.array(list(map(fsum, grouped)))
    avgs = numer / sizes
    n = len(sizes)
    draws = np.random.default_rng(seed).integers(0, n, (10_000, n))
    samples = numer[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    result = dict(n=len(values), people=n, delta=fsum(values.values())/len(values),
                  cluster_ci=interval(samples), person_delta=float(avgs.mean()),
                  person_ci=interval(avgs[draws].mean(axis=1)))
    if extra:
        data = np.array(list(values.values()))
        rng = np.random.default_rng(seed)
        # Deliberately ignore clusters for an IID sensitivity check, not for the primary CI.
        iid = np.concatenate([rng.choice(data, size=(250, len(data))).mean(axis=1) for _ in range(40)])
        omitted = (numer.sum()-numer) / (sizes.sum()-sizes)
        result.update(question_iid_ci=interval(iid),
                      leave_one_range=[float(omitted.min()), float(omitted.max())],
                      person_wtl=[sum(float(x) > 1e-12 for x in avgs), sum(abs(float(x)) <= 1e-12 for x in avgs),
                                  sum(float(x) < -1e-12 for x in avgs)],
                      row_wtl=[int(sum(data > 0)), int(sum(data == 0)), int(sum(data < 0))],
                      sum_flip_p=flip(numer), mean_flip_p=flip(avgs))
    return result


def cohorts(labels):
    pos = [k for k, row in labels.items() if row["kind"] != "abstention"]
    neg = [k for k in labels if labels[k]["kind"] == "abstention"]
    full = [k for k in pos if labels[k]["indices"] and not labels[k]["invalid"]]
    part = [k for k in pos if labels[k]["indices"] and labels[k]["invalid"]]
    none = [k for k in pos if not labels[k]["indices"]]
    return pos, neg, full, part, none


def credits(labels, predictions, keys):
    return {k: len(set(labels[k]["indices"]).intersection(predictions[k]))
            / max(1, labels[k]["unique_count"]) for k in keys}


def coverage(labels):
    pos, neg, full, part, none = cohorts(labels)
    failures = Counter()
    for k in pos:
        failures.update(labels[k]["invalid"])
    return dict(total=len(labels), positive=len(pos), abstention=len(neg),
                full=len(full), partial=len(part), no_visible=len(none),
                no_declared=sum(labels[k]["unique_count"] == 0 for k in pos),
                abstention_declared=sum(labels[k]["unique_count"] > 0 for k in neg),
                abstention_visible=sum(bool(labels[k]["indices"]) for k in neg),
                full_over_five=sum(labels[k]["unique_count"] > 5 for k in full),
                visible_slots=sum(len(labels[k]["indices"]) for k in pos),
                distinct_per_question_summed=sum(labels[k]["unique_count"] for k in pos),
                unavailable=failures)


def compare(split, labels, predictions, blocks, panel):
    audit = document(r09(split, "-audit"))
    main = document(r09(split))
    ranks = document(r09(split, "-rank"))
    pos, neg, full, partial, none = cohorts(labels)
    scores = {name: credits(labels, order, pos) for name, order in predictions.items()}
    stats = {}
    for name, table in scores.items():
        s = dict(recall=mean(table.values()), person=mean(mean(table[k] for k in person if k in table)
                                                          for person in blocks),
                 full=mean(table[k] for k in full), partial=mean(table[k] for k in partial),
                 any=sum(v > 0 for v in table.values()), complete=sum(v == 1 for v in table.values()))
        stats[name] = s
        if name in audit["methods"]:
            source = audit["methods"][name]
            check(s["full"], source["visible"]["recall_at_5"])
            check(s["recall"], source["all_positive"]["recall_at_5"])
        if name.startswith("pair_"):
            source = panel["metrics"][name[5:]]
        elif name in main["ranking"]:
            source = main["ranking"][name]
        else:
            continue
        active = source["all_positive"]
        check(s["full"], source["fully_visible_positive"]["recall_at_5"])
        check([s["recall"], s["person"], s["any"], s["complete"]],
              [active["recall_at_5"], active["persona_macro"], active["any_hit"]["count"],
               active["all_hit"]["count"]])
    if split == "holdout":
        esm = document(RESULTS / "esmemeval/holdout.json")
        require(all(esm["methods"][m]["all_positive"] == main["ranking"][m]["all_positive"]
                    for m in ("bge", "bm25", "rrf")), "ESM1 and R09 disagree")

    def diff(a, b, selected=pos, *, op="recall", group=blocks, seed=1729, extra=False):
        def f(r):
            return r if op == "recall" else int(r == 1) if op == "complete" else int(r > 0)

        d = {k: f(scores[a][k]) - f(scores[b][k]) for k in selected}
        return paired(d, group, seed, extra=extra)

    checks = {}
    for left, right in [("hybrid", k) for k in ("bge", "weighted_turn", "rrf", "full_peak", "full_lexical",
                                                "full_hybrid50", "ce", "ce_base")] + [
            ("ce_hybrid40", "hybrid"), ("ce_hybrid40", "ce_base"), ("ce+P", "ce"),
            ("ce+P", "ce+bge"), ("ce_I", "ce_base")]:
        key = left + "_minus_" + right
        out = diff(left, right, extra=key in {"hybrid_minus_bge", "hybrid_minus_weighted_turn"})
        if key in audit["contrast"]:
            ref = audit["contrast"][key]["recall"]
        else:
            table = main["rank_contrasts"] if left == "ce+P" else ranks["contrasts"]
            ref = table[key]["recall_at_5"]
        check(out["cluster_ci"], ref["ci95"])
        check(out["delta"], ref["difference"])
        checks[key] = out
    focus = checks["hybrid_minus_bge"]
    known = audit["contrast"]["hybrid_minus_bge"]
    for row, side in (("sum_flip_p", "person_sum_flip"), ("mean_flip_p", "person_mean_flip")):
        check(focus[row], known[side]["p_two_sided"])
    check(focus["person_delta"], known["persona_macro_delta"])
    checks["visible_hybrid_minus_bge"] = diff("hybrid", "bge", full)
    check(checks["visible_hybrid_minus_bge"]["cluster_ci"], known["visible"]["ci95"])
    checks["complete_hybrid_minus_bge"] = diff("hybrid", "bge", op="complete")
    checks["any_hybrid_minus_bge"] = diff("hybrid", "bge", op="any")
    checks["partial_hybrid_minus_bge"] = diff("hybrid", "bge", partial)
    passed = (focus["delta"] >= .02 and focus["cluster_ci"][0] > 0
              and checks["visible_hybrid_minus_bge"]["delta"] >= -.01
              and all(checks["hybrid_minus_"+m]["delta"] > 0
                      for m in ["weighted_turn", "rrf", "full_peak", "full_lexical"]))
    require(passed == audit["passed"], "Transfer decision")
    ranking = all(checks["ce+P_minus_"+m]["delta"] >= .02
                  and checks["ce+P_minus_"+m]["cluster_ci"][0] > 0
                  and stats["ce+P"]["full"] - stats[m]["full"] >= -.01 for m in ("ce", "ce+bge"))
    require(ranking == main["passes"]["ranking"], "Projection decision")
    require(not ranks["passes"] and checks["ce_I_minus_ce_base"]["delta"] < .02,
            "Unexpected date influence result")

    r04 = {}
    # R04 resamples in first appearance order in the released annotations file.
    for task, subset, op in (("all_positive", pos, "recall"), ("fully_visible", full, "recall"),
                             ("all_sources", pos, "complete")):
        owners = dict.fromkeys(labels[k]["actor"] for k in subset)
        panel_blocks = [[k for k in subset if labels[k]["actor"] == person] for person in owners]
        references = document(RESULTS / ("r04-esm-"+split) / ("bounded_minus-"+task+".json"))
        values = {}
        for method, official in references.items():
            point = diff("pair_bounded", "pair_"+method, subset, op=op,
                         group=panel_blocks, seed=20261213, extra=(method == "expanded"))
            check([point["delta"], point["person_delta"]], [official["delta"], official["block_delta"]])
            check(point["cluster_ci"], official["ci95"])
            check(point["person_ci"], official["block_ci95"])
            if method in {"expanded", "max-window", "half"}:
                values[method] = point
        r04[task] = values

    type_deltas = {}
    for category in sorted({labels[k]["kind"] for k in pos}):
        keys = [k for k in pos if labels[k]["kind"] == category]
        type_deltas[category] = diff("hybrid", "bge", keys)
    multi = {}
    for name, selected in (("one", [k for k in pos if labels[k]["unique_count"] == 1]),
                           ("multiple", [k for k in pos if labels[k]["unique_count"] >= 2])):
        multi[name] = dict(n=len(selected),
                           counts={m: sum(scores[m][k] == 1 for k in selected)
                                 for m in ("pair_bounded", "pair_expanded", "pair_max-window", "hybrid", "bge")},
                           delta=diff("pair_bounded", "pair_expanded", selected, op="complete"))
    return dict(rates=stats, effects=checks, r04=r04, r04_complete_counts=multi, types=type_deltas,
                passed=dict(ranking=ranking, transfer=passed, date_influence=False))
