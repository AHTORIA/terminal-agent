"""Post-hoc sensitivity to generator identity, training size and repeated probes."""
from collections import defaultdict
from itertools import product
import sys

import numpy as np

from data import ROOT, digest, emotion, goals, require
from goals import concordance, pairs, text_risk, within


def matched_fold_samples(train, fold, held):
    # Unseen group has 12 eligible generators per scenario less any missing
    # outputs. Match that exact number on the other side, without labels.
    unseen = [r for r in train if fold[r.producer] != held]
    groups = defaultdict(list)
    for row in train:
        groups[row.scenario].append(row)
    seen = []
    for group in groups.values():
        included = [row for row in group if fold[row.producer] == held]
        others = sorted((row for row in group if fold[row.producer] != held),
                        key=lambda row: digest("R20v1.match", held, row.scenario, row.producer))
        require(len(others) >= len(included), "Cannot equalize producer budgets")
        seen.extend(included + others[:len(others) - len(included)])
    require(len(unseen) == len(seen), "Unmatched training sizes")
    return unseen, seen


def same_pair_reversal(dev, fold, scores):
    groups = defaultdict(lambda: [[], []])
    for group in pairs(dev):
        for i, j in group:
            key = tuple(sorted((dev[i].producer, dev[j].producer)))
            if fold[key[0]] == fold[key[1]]:
                groups[key][int(dev[i].producer == key[0])].append((i, j))
    values, n = defaultdict(list), 0
    for a, b in groups.values():
        events = [(i, j, k, l) for (i, j), (k, l) in product(a, b) if dev[i].block != dev[k].block]
        if events:
            i, j, k, l = np.asarray(events).T
            n += len(events)
            for name, s in scores.items():
                values[name].append(float(concordance(s[i] - s[j] + s[k] - s[l]).mean()))
    return {"cross_block_comparisons": n, "producer_pairs": len(values["producer_seen"]),
            "mean": {k: float(np.mean(v)) for k, v in values.items()}}


def equal_budget():
    train, dev, _ = goals()
    names = sorted({r.producer for r in train}, key=lambda s: digest("R20v1.producer", s))
    fold = {name: i % 3 for i, name in enumerate(names)}
    folds = [fold[r.producer] for r in dev]
    scores = {name: np.full(len(dev), np.nan) for name in ("producer_unseen", "producer_seen")}
    per_fold = []
    for held in range(3):
        unseen, seen = matched_fold_samples(train, fold, held)
        require(not any(fold[r.producer] == held for r in unseen), "Held generator in training")
        ids = [i for i, f in enumerate(folds) if f == held]
        batch = [dev[i] for i in ids]
        scores["producer_unseen"][ids] = text_risk(unseen, batch)
        scores["producer_seen"][ids] = text_risk(seen, batch)
        per_fold.append({"training_count_each": len(unseen), "test_cases": len(ids)})
    require(all(np.isfinite(s).all() for s in scores.values()), "Incomplete predictions")
    return {"budget_by_fold": per_fold, "within": within(dev, scores, False, folds),
            "matched": within(dev, scores, True, folds),
            "reversals": same_pair_reversal(dev, fold, scores)}


def echo_difference():
    sys.path.insert(0, str(ROOT / "examples/emotional-companion"))
    try:
        from core.schema import AgentState
        from core import support
    finally:
        sys.path.pop(0)
    items, _ = emotion()
    groups = defaultdict(list)
    for q in items:
        if q.language != "zh" or q.item.kind != "response":
            continue
        require(q.item.options.count(q.label) == 1, "Unclear preference")
        state = AgentState(user_id="probe", turn_id="synthetic", user_input=q.item.scenario)
        flags = [int(support.revision(state, answer, strict=True) is not None) for answer in q.item.options]
        gold = flags[q.item.options.index(q.label)]
        groups[q.block].append(gold - (sum(flags) - gold) / (len(flags) - 1))
    sums = np.array([sum(v) for v in groups.values()])
    sizes = np.array([len(v) for v in groups.values()])
    w = np.random.default_rng(204023).multinomial(len(groups), [1 / len(groups)] * len(groups), 2000)
    return {"groups": len(groups), "mean": float(sums.sum() / sizes.sum()),
            "ci": np.quantile((w @ sums) / (w @ sizes), [.025, .975]).tolist()}
