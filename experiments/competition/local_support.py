"""R09 pointwise retrieval. One history, its date vector and one question.

This file intentionally does not load labels, other questions or model weights.
Index values always refer to the original, allowed seeker-turn ordering.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import groupby
import math
import re
import numpy as np

EPS = 1e-10
K = 5


def check(value, message):
    if not value:
        raise ValueError(message)


def unit(x):
    length = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, length, out=np.zeros_like(x, dtype=float), where=length > EPS)


def terms(text):
    return re.findall(r"\w+", text.casefold())


def ngrams(query):
    words = terms(query)
    chars = query.casefold()
    return (
        Counter(tuple(words[i:i + n]) for n in (1, 2) for i in range(len(words) - n + 1)),
        Counter(chars[i:i + n] for n in (3, 4, 5) for i in range(len(chars) - n + 1)),
    )


def order(values, *, prefer_recent=True, k=K):
    check(len(values) >= k and all(math.isfinite(float(v)) for v in values.values()), "Bad ranking")
    return sorted(values, key=lambda i: (-values[i], -i if prefer_recent else i))[:k]


def rr(scores):
    ranked = order(scores, k=len(scores))
    result = {}
    start = 0
    for _, group in groupby(ranked, key=scores.__getitem__):
        equal = list(group)
        val = sum(1.0 / (60 + i + 1) for i in range(start, start + len(equal))) / len(equal)
        result.update(dict.fromkeys(equal, val))
        start += len(equal)
    return result


def fusion(ce, values):
    first = rr(ce)
    second = rr({idx: values[idx] for idx in ce})
    return order({i: first[i] + second[i] for i in first})


def head(x, n=K):
    return np.sort(x)[-n:][::-1]


@dataclass
class Feature:
    # The protected query-only representation is used in memory, never saved to disk.
    question: np.ndarray
    counts: tuple[Counter, Counter]
    numeric: dict
    confidence: dict
    ranking: dict


class History:
    def __init__(self, texts, dates, vectors):
        n = len(texts)
        self.x = x = np.asarray(vectors, dtype=np.float64)
        check(x.ndim == 2 and n == len(dates) == len(x) and n >= 10 and np.isfinite(x).all()
              and np.allclose(np.linalg.norm(x, axis=1), 1.0, atol=2e-6)
              and list(dates) == sorted(dates), "Misaligned history or non-unit embeddings")
        self.lexicon = {t for text in texts for t in terms(text)}
        _, index = np.unique(dates, return_inverse=True)
        groups = np.bincount(index)
        check(len(groups) >= 2, "Need independent dates")
        self.days = days = [np.flatnonzero(index == j) for j in range(len(groups))]
        means = np.stack([x[d].mean(axis=0) for d in days])
        self.mu = means.mean(axis=0)
        self.u = unit(self.mu)
        self.centered = unit(x - self.mu)
        self.residual = unit(x - np.outer(x @ self.u, self.u))
        # Background control. A shift in this direction is only a diagnostic.
        repeated = int(np.argmax(unit(means) @ self.u))
        self.repeated_u = unit((means.sum(axis=0) + 9 * means[repeated]) / (len(means) + 9))
        self.repeated_docs = unit(x - np.outer(x @ self.repeated_u, self.repeated_u))
        self.balanced_u = unit(np.average(means, axis=0))  # Same individual day, counted once.
        # For hub density, exclude the entire day, not just the current turn.
        sims = x @ x.T
        self.density = np.array([head(row[index != index[i]], 10).mean() for i, row in enumerate(sims)])
        self.frequent = (self.density >= np.median(self.density)).tolist()

    def evidence(self, q, dense):
        def residual(u, directions):
            return dense.copy() if np.linalg.norm(u) < EPS else directions @ unit(q - (q @ u) * u)

        centered = self.centered @ unit(q - self.mu)
        projected = residual(self.u, self.residual)
        perturbed = residual(self.repeated_u, self.repeated_docs)
        check(np.allclose(self.balanced_u, self.u, atol=1e-12), "Balanced background drift")
        csls = 2 * dense - head(dense, 10).mean() - self.density
        return {"M": centered, "P": projected, "P10": perturbed, "csls": csls}

    def summaries(self, row):
        return [row.max(), head(row).mean(), row.std(), np.mean([row[d].max() for d in self.days])]

    def features(self, query, vector, scores, ce, empty):
        q = np.asarray(vector, dtype=float)
        check(q.shape == self.u.shape and np.isfinite(q).all() and abs(np.linalg.norm(q) - 1) < 2e-6,
              "Bad query vector")
        n = len(self.x)
        initial = {k: np.asarray(scores[k], dtype=float) for k in ("bge", "bm25", "rrf")}
        check(all(len(v) == n and np.isfinite(v).all() for v in initial.values()), "Bad score vector")
        dense = initial["bge"]
        err = float(np.max(np.abs(dense - self.x @ q)))
        check(err < 1e-5, "BGE embeddings do not reconstruct the source plan")
        check(math.isfinite(empty) and all(type(i) is int and 0 <= i < n for i in ce), "Bad CE indices")
        ranking = {"ce": order(ce, prefer_recent=False)}
        vals = self.evidence(q, dense)
        for name, value in (initial | vals).items():
            ranking[name] = order(dict(enumerate(value)))
            if name not in ("bm25", "rrf"):
                ranking["ce+" + name] = fusion(ce, value)

        words = terms(query)
        present = len(set(words) & self.lexicon) / max(len(set(words)), 1)
        h, c = head(dense), head(list(ce.values()))
        num = {
            "Q": [len(words), len(query), empty],
            "T": [initial["bm25"].max(), h[0], c[0], c[0] - empty],
            "G": [dense.mean(), dense.std(), q @ self.u, present],
            "C": [h.mean(), h[0] - h[-1], h[0] * h.std(), c[0] - c[-1]],
            **{k: self.summaries(vals[k]) for k in ("P", "M", "csls")},
        }
        raw = {
            "tokens": len(words), "characters": len(query), "empty_ce": empty, "ce": c[0],
            "ce_minus_empty": c[0] - empty, "bm25": initial["bm25"].max(), "bge": h[0],
            "mean": dense.mean(), "top5_minus_mean": h.mean() - dense.mean(),
            "max_z": (h[0] - dense.mean()) / max(EPS, dense.std()), "profile": q @ self.u,
            "coverage": present, "gap5": h[0] - h[-1], "lsmv": h[0] * h.std(),
            **{k: val.max() for k, val in vals.items()},
        }
        return Feature(q, ngrams(query), num, {k: float(v) for k, v in raw.items()}, ranking), err
