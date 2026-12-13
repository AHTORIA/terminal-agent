"""Executable scoring contract. Retain all inputs and mark ineligible rows explicitly."""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
import math
import re
import string

import numpy as np

from public_data import Target


def locomo_metric(pred: str, gold: str, category: str) -> float:
    """Official LoCoMo stem-based score, including its asymmetric multi-answer convention."""
    if category == "5":
        return float(any(s in pred.lower() for s in ("no information available", "not mentioned")))
    if category == "3":
        gold = gold.split(";")[0].strip()
    if category != "1":
        return _f1(pred, gold)
    return float(np.mean([max(_f1(item.strip(), truth.strip()) for item in pred.split(","))
                          for truth in gold.split(",")]))


@lru_cache(maxsize=256)
def _stems(text: str):
    from nltk.stem import PorterStemmer
    s = text.lower().translate(str.maketrans("", "", string.punctuation))
    s = re.sub(r"\b(a|an|the|and)\b", " ", s)
    stemmer = PorterStemmer()
    return Counter(stemmer.stem(w) for w in s.split())


def _f1(prediction, gold):
    a, b = _stems(prediction), _stems(gold)
    n = sum((a & b).values())
    return 2 * n / (sum(a.values()) + sum(b.values())) if n else 0.0


def evaluate(target: Target, indices, *, locomo: bool, ks=(1, 5, 10)):
    order = [int(i) for i in indices]
    if len(set(order)) != len(order) or any(i < 0 or i >= len(target.identifiers) for i in order):
        raise ValueError("Invalid or duplicate prediction index")
    out = dict(key=target.key, block=target.block, kind=target.kind, abstain=target.abstain,
               included=bool(target.evidence) and not target.abstain, size=len(target.evidence),
               candidates=len(target.identifiers), malformed=len(set(target.evidence) - set(target.identifiers)))
    evidence = target.evidence
    good = set(evidence)
    if not evidence:
        return out
    ranked = [target.identifiers[i] for i in order]
    flags = [doc in good for doc in ranked]
    ideal_size = sum(i in good for i in target.identifiers)
    for k in ks:
        seen = set(ranked[:k])
        count = sum(doc in seen for doc in evidence)
        out[f"recall{k}"] = count / len(evidence)
        out[f"all{k}"] = int(count == len(evidence))
        out[f"any{k}"] = int(bool(count))
        out[f"mrr{k}"] = next((1 / (i + 1) for i, take in enumerate(flags[:k]) if take), 0.0)
        # LongMemEval's released code gives both ranks 1 and 2 unit weight.
        weights = [1 / math.log2(i + 2 if locomo else max(2, i + 1)) for i in range(k)]
        ideal = sum(weights[:min(k, len(good) if locomo else ideal_size)])
        out[f"ndcg{k}"] = sum(w for w, ok in zip(weights, flags) if ok) / ideal if ideal else 0.0
    return out


def summary(values):
    rows = [r for r in values if r["included"]]
    if not rows:
        return {"n": 0}
    fields = [k for k in rows[0] if re.fullmatch(r"(recall|all|any|mrr|ndcg)\d+", k)]
    return dict(n=len(rows), **{k: float(np.mean([r[k] for r in rows])) for k in fields})
