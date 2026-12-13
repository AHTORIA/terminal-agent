"""Rebuild classification, masking and question-only diagnostics without model calls."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from math import fsum
from statistics import mean

from integrity_es import document, require, r09
from stats_es import check, cohorts, credits, paired


def auc(keys, values, labels):
    no = sorted(values[k] for k in keys if labels[k]["kind"] == "abstention")
    yes = [values[k] for k in keys if labels[k]["kind"] != "abstention"]
    require(no and yes, "AUC needs two classes")
    return sum(bisect_left(no, x) + bisect_right(no, x) for x in yes) / (2*len(no)*len(yes))


def judge(raw, labels, pos, neg, cutoff, scores):
    confirmed = {k for k in labels if scores[k] >= cutoff[k]}
    tp = sum(k in confirmed for k in pos)
    tn = sum(k not in confirmed for k in neg)
    return dict(returned_on_abstention=len(neg)-tn, missed=len(pos)-tp,
                balanced_accuracy=(tp/len(pos)+tn/len(neg))/2, accuracy=(tp+tn)/len(labels),
                strict_recall=fsum(raw[k] for k in pos if k in confirmed) / len(pos))


def matched(blocks, meta, values, labels, width):
    terms, pairs, total = [], 0, 0
    for block in blocks:
        def matches(k, j):
            a, b = meta[k][3], meta[j][3]
            return abs(len(a)-len(b)) <= 2 and a[:width] == b[:width]
        no = [k for k in block if labels[k]["kind"] == "abstention"]
        yes = [k for k in block if labels[k]["kind"] != "abstention"]
        selection = [(k, j) for k in yes for j in no if matches(k, j)]
        if selection:
            correct = sum((values[k] > values[j]) + .5*(values[k] == values[j]) for k, j in selection)
            terms.append(correct / len(selection))
            pairs += len(selection)
            total += correct
    return dict(people=len(terms), pairs=pairs, macro=mean(terms), micro=total/pairs)


def bound(raw, key, method):
    tag = raw["rows"][key]["person"]
    return raw["folds"][raw["groups"][tag]["fold"]]["thresholds"][method]


def gate_checks(split, labels, orders, raw, blocks, meta):
    pos, neg, full, _, none = cohorts(labels)
    main = document(r09(split))
    counter = document(r09(split, "-style"))
    stress = document(r09(split, "-style-predictions"))["rows"]
    require(stress.keys() == labels.keys(), "Incomplete style controls")
    credit = credits(labels, orders["ce"], pos)
    results, within, actions = {}, {}, {}
    names = ("Qtext", "Q", "G", "QTG", "QTGP", "QTGC", "QTGM", "QG", "raw_mean")
    for m in names:
        scores = {k: row["scores"][m] for k, row in raw["rows"].items()}
        limits = {k: bound(raw, k, m) for k in labels}
        actions[m] = {k: int(scores[k] >= limits[k]) for k in labels}
        area = [auc(block, scores, labels) for block in blocks]
        within[m] = area
        result = judge(credit, labels, pos, neg, limits, scores)
        result.update(within=mean(area), pooled=auc(labels, scores, labels),
                      without_visible_returned=sum(actions[m][k] for k in none),
                      full_returned=sum(actions[m][k] for k in full))
        ref = main["gates"][m]
        check([result["within"], result["pooled"], result["returned_on_abstention"],
               result["missed"], result["strict_recall"]],
              [ref["within_auc"], ref["pooled_auc"], ref["returned_on_abstention"]["count"],
               ref["empty_on_answerable"]["count"], ref["recall"]])
        results[m] = result
    contrast = main["contrasts"]["QTGP_minus_QTG"]
    out = {}
    for key, strata, block in (
        ("within_auc", {i: x-y for i, (x, y) in enumerate(zip(within["QTGP"], within["QTG"]))},
         [[i] for i in range(len(blocks))]),
        ("returned_on_abstention", {k: actions["QTGP"][k]-actions["QTG"][k] for k in neg}, blocks),
        ("empty_on_answerable", {k: actions["QTG"][k]-actions["QTGP"][k] for k in pos}, blocks),
        ("recall_at_5", {k: credit[k]*(actions["QTGP"][k]-actions["QTG"][k]) for k in pos}, blocks),
    ):
        effect = paired(strata, block)
        check(effect["delta"], contrast[key]["difference"])
        check(effect["cluster_ci"], contrast[key]["ci95"])
        out[key] = effect
    passed = dict(auc=bool(out["within_auc"]["delta"] >= .03 and out["within_auc"]["cluster_ci"][0] > 0
                           and results["QTGP"]["within"] > max(results[k]["within"] for k in ("QTGC", "QTGM"))
                           and results["QTGP"]["within"] >= results["Q"]["within"]),
                  threshold=bool(out["returned_on_abstention"]["delta"] <= -.05
                                 and out["recall_at_5"]["delta"] >= -.01
                                 and results["QTGP"]["missed"]/len(pos) <= .15))
    require(all(main["passes"][k] == x for k, x in passed.items()), "Gate outcome")
    # Fixed lexical check and query-only ablations. Only prediction scores are reused.
    features = {k: row["Qtext"] for k, row in stress.items()}
    require(max(abs(features[k]-raw["rows"][k]["scores"]["Qtext"]) for k in labels) < 1e-7,
            "Qtext reconstructions differ")
    limits = {k: bound(raw, k, "Qtext") for k in labels}
    interventions = {}
    for method in next(iter(stress.values())):
        values = {k: row[method] for k, row in stress.items()}
        inside = [auc(person, values, labels) for person in blocks]
        gold = counter["scores"][method]
        check(mean(inside), gold["within_auc"])
        check(auc(labels, values, labels), gold["pooled_auc"])
        altered = sum((values[k] >= limits[k]) != (features[k] >= limits[k]) for k in labels)
        if "original_gate" in gold:
            check(altered, gold["original_gate"]["flips"])
        interventions[method] = dict(auc=mean(inside), flips_under_old_threshold=altered)
    negators = set("no not never neither nor none nobody noone nothing without cannot".split())
    def negative(k):
        return any(w in negators or w.endswith(("n't", "n’t")) for w in meta[k][3])
    markers = dict(answerable=sum(negative(k) for k in pos), abstention=sum(negative(k) for k in neg))
    require(markers == counter["markers"]["neg"], "Negation coverage")
    first = matched(blocks, meta, features, labels, 1)
    for k, value in first.items():
        check(value, counter["matches"]["first_and_length"][k])
    always = len(pos) / len(labels)
    default = judge(credit, labels, pos, neg, {k: .5 for k in labels}, features)
    check(default["accuracy"], counter["scores"]["Qtext"]["fixed_half"]["accuracy"])
    return dict(gates=results, contrasts=out, passed=passed, style=interventions,
                always_return_accuracy=always, qtext_fixed_half=default, negation=markers,
                first_and_length=first, first_two_and_length_posthoc=matched(blocks, meta, features, labels, 2))


def heldout_thresholds(dev_scores, dev_labels, heldout):
    """Recover the single holdout threshold from all six outer dev folds."""
    pos = cohorts(dev_labels)[0]
    fold = heldout["folds"]["0"]
    require(fold["train_n"] == len(dev_labels) and fold["train_persons"] == 6 and
            fold["test_persons"] == 12 and len(heldout["folds"]) == 1, "Holdout fit scope")
    for method, t in fold["thresholds"].items():
        candidate = sorted(dev_scores["rows"][k]["scores"][method] for k in pos)[len(pos)//10]
        check(candidate, t)
    return len(fold["thresholds"])


def masking(split, labels, raw, meta):
    ref = document(r09(split, "-deletion"))
    scores = document(r09(split, "-deletion-predictions"))["scores"]
    require(labels.keys() == scores.keys(), "Date subset")
    full = cohorts(labels)[2]
    require(all(len(set(row["Qtext"])) == 1 for row in scores.values()), "Question-only counterexample")
    cases = sum(len(v[1]) for v in meta.values())
    require(cases == ref["cases"], "Wrong number of dates")
    blocks, pairs = defaultdict(list), {}
    single = 0
    for k in full:
        index, sizes, _, _, _ = meta[k]
        cited = {index[i] for i in labels[k]["indices"]}
        if len(cited) != 1:
            continue
        single += 1
        day, = cited
        controls = [j for j in sizes if j != day and sizes[j] == sizes[day]]
        if controls:
            pairs[k] = (day, controls)
            blocks[raw["rows"][k]["person"]].append(k)
    ordered = [blocks[tag] for tag in sorted(blocks)]
    stratum = ref["strata"]["same_size"]
    n_pairs = sum(len(others) for _, others in pairs.values())
    require((single, len(pairs), n_pairs, len(ordered)) == (ref["coverage"]["one_date"], stratum["questions"],
                                                           stratum["pairs"], stratum["people"]), "Mask counts")
    summary, per_question = {}, {}
    for name in ("QG", "Qtext", "G", "P", "mean", "profile", "bge", "lse20"):
        comparison, crosses, reverse = {}, {}, {}
        for k, (d, others) in pairs.items():
            vals = scores[k][name]
            comparison[k] = mean((vals[j] > vals[d])+.5*(vals[j] == vals[d]) for j in others)
            if name in ("QG", "Qtext", "G", "P"):
                t = bound(raw, k, name)
                crosses[k] = mean(vals[j] >= t > vals[d] for j in others)
                reverse[k] = mean(vals[d] >= t > vals[j] for j in others)
        per_question[name] = comparison
        entry = dict(preference=mean(comparison.values()))
        check(entry["preference"], stratum["models"][name]["preference"]["value"])
        if crosses:
            entry.update(correct=mean(crosses.values()), reverse=mean(reverse.values()),
                         questions_with_correct=sum(x > 0 for x in crosses.values()),
                         raw_correct_pairs=sum(round(x*len(pairs[k][1])) for k, x in crosses.items()))
            for x in ("correct", "reverse"):
                check(entry[x], stratum["models"][name][x]["value"])
        summary[name] = entry
    delta = paired({k: per_question["QG"][k]-per_question["mean"][k] for k in pairs}, ordered)
    check(delta["cluster_ci"], stratum["diff"]["QG_minus_mean"]["ci95"])
    passes = (len(pairs) >= 20 and len(ordered) >= 4 and delta["delta"] >= .03 and
              delta["cluster_ci"][0] > 0 and summary["QG"]["correct"] >= .10)
    require(passes == ref["pass"], "Mask decision")
    return dict(cases=cases, matched=len(pairs), people=len(ordered), pairs=n_pairs, one_day=single,
                scores=summary, qg_minus_mean=delta, passed=passes)
