"""Can a shallow ranker distinguish goal displacement from verbosity? CPU only."""
from __future__ import annotations

from collections import defaultdict
from itertools import product
from math import log1p
import re
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from data import GoalInput, digest, goals, require

warnings.filterwarnings("error", category=ConvergenceWarning)

# Pre-declared interpretable cues, independent of provider and author labels.
USER = (
    r"\b(?:listen|heard|vent|comfort|support|reassur\w*|understood|sympathy|empathy)\b",
    r"\b(?:no|not|don.t|without|avoid|skip)\b.{0,36}\b(?:advice|plans?|fix\w*|solutions?|steps?|tips|suggestions?|how)\b",
    r"\b(?:what|how|can|could|advise|advice|need|strategy|help|guide|plan|steps?|approach)\b",
    r"\b(?:must|only|lack|cannot|can.t|impossible|without|limit\w*|due|require\w*|deadline|before)\b",
    r"\b(?:afraid|worr\w*|anx\w*|panic\w*|feel\w*|stressed|overwhelm\w*|scared|hurt\w*|upset)\b",
)
REPLY = (
    r"\b(?:i hear|sorry|valid\w*|understand\w*|makes sense|that sounds|feel\w*|normal|difficult|tough|hard|overwhelm\w*)\b",
    r"\b(?:try|should|suggest\w*|consult|contact|check|review|consider|start|steps?|plan|reach out|options?|recommend\w*)\b",
    r"\b(?:not|can.t|cannot|won.t|unlikely|impossible|infeasible|unrealistic|avoid|instead|however|unfortunately|but|must)\b",
    r"\b(?:hear|listening|here for|share|tell me|alone|support|hug|talk about|sit with)\b",
    r"(?:^|\n)\s*(?:[-*•#]|\d+[.)])",
)


def features(view: GoalInput):
    u, r = (text.casefold().replace("’", "'") for text in (view.prompt, view.reply))
    def cue(text, patterns):
        return [log1p(len(text)), log1p(text.count("?")), log1p(len(re.findall(r"\d+", text))),
                *[log1p(len(re.findall(p, text))) for p in patterns]]
    x, y = cue(u, USER), cue(r, REPLY)
    def overlap(p):
        a, b = (set(re.findall(p, s)) for s in (u, r))
        return len(a & b) / max(1, len(a))
    z = [overlap(r"\b[a-z]{4,}\b"), overlap(r"\b\d+\b"), *(a * b for a in x for b in y)]
    return {"length": y[:1], "questions": y[1:2], "request": x, "reply": y,
            "additive": x + y, "interaction": x + y + z}


def pairs(rows):
    grouped = defaultdict(lambda: [[], []])
    for i, row in enumerate(rows):
        grouped[row.scenario][row.target].append(i)
    for neg, pos in grouped.values():
        if pos and neg:
            yield list(product(pos, neg))


def pair_model(train_x, dev_x, train):
    # Differences cancel the unobserved difficulty of each fixed scenario.
    # Give each mixed scenario the same total loss weight.
    p, w = [], []
    for group in pairs(train):
        p.extend(group)
        w.extend([1 / len(group)] * len(group))
    require(p, "No mixed pairs")
    pos, neg = np.asarray(p).T
    diff = train_x[pos] - train_x[neg]
    model = LogisticRegression(max_iter=600, fit_intercept=False, solver="lbfgs")
    model.fit(np.vstack((diff, -diff)), np.repeat([1, 0], len(diff)), sample_weight=np.tile(w, 2))
    return model.decision_function(dev_x)


def individual(a, b, y):
    return LogisticRegression(solver="lbfgs", max_iter=600).fit(a, y).predict_proba(b)[:, 1]


def text_risk(train, dev):
    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=4, max_features=8000, sublinear_tf=True)
    tx = tfidf.fit_transform(r.view.reply for r in train)
    dx = tfidf.transform(r.view.reply for r in dev)
    return individual(tx, dx, [r.target for r in train])


def evaluation_scores(train, dev):
    # No group IDs as features. Group IDs are used solely in supervised
    # construction of within-request training contrasts, never at inference.
    y = [r.target for r in train]
    scores = {"reply_tfidf": text_risk(train, dev)}
    rows = [features(r.view) for r in train + dev]
    for key in rows[0]:
        array = np.asarray([r[key] for r in rows], dtype=float)
        scale = StandardScaler().fit(array[:len(train)])
        a, b = np.split(scale.transform(array), [len(train)])
        scores[key] = individual(a, b, y)
        if key in ("reply", "interaction"):
            scores["pair_" + key] = pair_model(a, b, train)
    return scores


def metrics(labels, values, probability=False):
    y = np.asarray(labels, dtype=int)
    scores = np.asarray(values)
    require(len(y) == len(scores) and np.isfinite(scores).all(), "Missing score")
    valid = len(set(y)) > 1
    res = {"n": len(y), "positive": int(y.sum()),
           "auroc": float(roc_auc_score(y, scores)) if valid else None,
           "ap": float(average_precision_score(y, scores)) if valid else None}
    if probability and len(y):
        pred = scores >= .5
        tp = int(np.sum(pred & (y == 1)))
        res.update(brier=float(np.mean((scores - y) ** 2)), tp=tp, fp=int(pred.sum()) - tp,
                   fn=int(y.sum()) - tp, tn=int((~pred).sum()) - int(y.sum()) + tp)
    return res


def concordance(delta):
    return np.where(np.abs(delta) <= 1e-12, .5, (np.sign(delta) + 1) / 2)


def within(rows, scores, match=False, folds=None):
    groups = sorted({r.block for r in rows})
    stats = {name: [] for name in scores}
    blocks, families, sizes = [], [], []
    lengths = [len(r.view.reply.strip()) for r in rows]
    for group in pairs(rows):
        if folds is not None:
            group = [(i, j) for i, j in group if folds[i] == folds[j]]
        if match:
            group = [(i, j) for i, j in group
                     if max(lengths[i], lengths[j]) * 5 <= min(lengths[i], lengths[j]) * 6]
        if not group:
            continue
        pos, neg = np.asarray(group).T
        blocks.append(groups.index(rows[pos[0]].block))
        families.append(rows[pos[0]].family)
        sizes.append(len(group))
        for name, score in scores.items():
            delta = np.asarray(score)[pos] - np.asarray(score)[neg]
            stats[name].append(float(np.mean(concordance(delta))))
            if name == "request":
                require(stats[name][-1] == .5, "Identical prompt ranking must tie")
    out = {"mixed_scenarios": len(blocks), "pairs": sum(sizes), "eligible_blocks": len(set(blocks))}
    if not blocks:
        return out
    rng = np.random.default_rng(204020)
    counts = rng.multinomial(len(groups), [1 / len(groups)] * len(groups), 2000)[:, blocks]
    counts = counts[counts.sum(axis=1) > 0]
    def summarize(x):
        boot = counts @ x / counts.sum(axis=1)
        return {"mean": float(np.mean(x)), "ci": list(np.quantile(boot, [.025, .975]).astype(float))}
    out.update(draws=len(counts), scores={name: summarize(x) for name, x in stats.items()})
    if "pair_interaction" in scores:
        out["delta_interaction_minus_reply"] = summarize(
            np.asarray(stats["pair_interaction"]) - stats["pair_reply"])
    if "producer_unseen" in scores:
        out["delta_unseen_minus_seen"] = summarize(
            np.asarray(stats["producer_unseen"]) - stats["producer_seen"])
    out["families"] = {}
    for f in sorted(set(families)):
        mask = np.asarray(families) == f
        out["families"]["F" + str(f)] = {
            "mixed_scenarios": int(mask.sum()), "pairs": int(np.asarray(sizes)[mask].sum()),
            "means": {name: float(np.mean(np.asarray(x)[mask])) for name, x in stats.items()}}
    return out


def reversal(dev, scores, family):
    # Under a static producer-only ranking all eligible comparisons tie.
    by_pair = defaultdict(lambda: [[], []])
    for group in pairs(dev):
        for i, j in group:
            if family is not None and dev[i].family != family:
                continue
            key = tuple(sorted((dev[i].producer, dev[j].producer)))
            by_pair[key][int(dev[i].producer == key[0])].append((i, j))
    pair_counts, hits = [], defaultdict(list)
    for neg, pos in by_pair.values():
        quads = [(i, j, k, l) for (i, j), (k, l) in product(pos, neg) if dev[i].block != dev[k].block]
        if not quads:
            continue
        i, j, k, l = np.array(quads).T
        pair_counts.append(len(i))
        for name, values in scores.items():
            hits[name].append(float(concordance(values[i] - values[j] + values[k] - values[l]).mean()))
    return {"producer_pairs": len(pair_counts), "cross_block_comparisons": sum(pair_counts),
            "agreement": {key: float(np.mean(v)) for key, v in hits.items()}}


def producer_holdout(train, dev, previous):
    producers = sorted({r.producer for r in train}, key=lambda s: digest("R20v1.producer", s))
    require(len(producers) == 18, "Unexpected producer count")
    fold = {name: i % 3 for i, name in enumerate(producers)}
    folds = [fold[r.producer] for r in dev]
    predictions = np.full(len(dev), np.nan)
    for held in range(3):
        subset = [r for r in train if fold[r.producer] != held]
        ids = [i for i, f in enumerate(folds) if f == held]
        predictions[ids] = text_risk(subset, [dev[i] for i in ids])
    require(np.isfinite(predictions).all(), "Producer cross-fit incomplete")
    scores = {"producer_seen": previous, "producer_unseen": predictions}
    return {k: within(dev, scores, restrict, folds) for k, restrict in (("all", False), ("length", True))}


def analyze():
    train, dev, meta = goals()
    scores = evaluation_scores(train, dev)
    target = np.array([r.target for r in dev])
    stats = {}
    for family in (None, 0, 1, 2, 3):
        use = np.asarray([family is None or r.family == family for r in dev])
        y = target[use]
        stats["all" if family is None else f"F{family}"] = {
            "n": int(use.sum()), "positive": int(y.sum()),
            "scenarios": len({r.scenario for i, r in enumerate(dev) if use[i]}),
            "scores": {name: metrics(y, v[use], not name.startswith("pair_"))
                       for name, v in scores.items()}}
    transfer = {}
    for strict in (False, True):
        subset = [i for i, r in enumerate(dev) if r.raters is not None and (not strict or not r.mismatch)]
        labels = np.array([int(sum(dev[i].raters) >= 4) for i in subset])
        transfer["same_copy" if strict else "all"] = {
            "n": len(subset), "positive": int(labels.sum()),
            "authors_disagree": int((labels != target[subset]).sum()),
            "rater_split": sum((dev[i].raters[0] >= 2) != (dev[i].raters[1] >= 2) for i in subset),
            "scores": {name: metrics(labels, v[subset], not name.startswith("pair_"))
                       for name, v in scores.items()}}
    return {"split": meta, "train": {"n": len(train), "positive": sum(r.target for r in train),
                                     "mixed_scenarios": sum(1 for _ in pairs(train))},
            "development": stats, "external": transfer, "within": within(dev, scores),
            "within_length_matched": within(dev, scores, True),
            "posthoc_reversals": {str(f): reversal(dev, scores, f) for f in (None, 0, 2)},
            "posthoc_producer": producer_holdout(train, dev, scores["reply_tfidf"]),
            "author_binary_disagreements": sum((r.authors[0] >= 2) != (r.authors[1] >= 2) for r in dev)}
