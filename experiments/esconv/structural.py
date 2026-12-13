"""Eight-way support strategy predictors from strictly earlier categorical actions."""
from __future__ import annotations

import bisect
from collections import defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache
import itertools
import json
import math
from pathlib import Path
import random

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from prepare import NAMES, SPLIT_SIZES, local_path, sha

K = len(NAMES)
SEEDS = (13, 37, 97)
DIGESTS = {
    "train": "44a2df9d43343b6ed832585d3c017d5a26521b7d69f93f0a16c7122dcb03e95c",
    "valid": "ce2a84d73de47f69d1c32feb4382245b7b8ffe1cc7f022fbbf4c260f0bbed4f9",
    "test": "502b1e467712a60b0a0d13871be6a124a3573d84fa0d277155a3e67bfdcb9722",
}


def load_split(cache: Path, split: str):
    blob = (local_path(cache) / f"{split}.jsonl").read_bytes()
    if sha(blob) != DIGESTS[split]:
        raise ValueError(f"Incorrect {split} digest")
    rows = tuple(tuple(json.loads(line)) for line in blob.splitlines())
    if len(rows) != SPLIT_SIZES[split] or any(
        type(a) is not int or a not in range(-1, K) for row in rows for a in row
    ):
        raise ValueError(f"Expected the authors' {split} categorical format")
    return rows


@dataclass(frozen=True)
class Sample:
    prefixes: tuple[tuple[int, ...], ...]
    labels: np.ndarray
    group: np.ndarray
    dialogues: int

    @classmethod
    def make(cls, rows):
        contexts, labels, groups = [], [], []
        for group, row in enumerate(rows):
            for i, y in enumerate(row):
                if i > 0 and y != -1:
                    contexts.append(tuple(row[:i]))
                    labels.append(y)
                    groups.append(group)
        if set(groups) != set(range(len(rows))):
            raise ValueError("A conversation contains no eligible supporter response")
        return cls(tuple(contexts), np.asarray(labels), np.asarray(groups), len(rows))


@dataclass(frozen=True)
class History:
    prev: tuple[int, ...]  # Most recent first.
    stage: int
    gap: int
    weighted: np.ndarray


@lru_cache(maxsize=40000)
def history(prefix: tuple[int, ...]) -> History:
    prev = tuple(x for x in reversed(prefix) if x != -1)
    stage = bisect.bisect_right((1, 2, 3, 5, 9, 17), len(prev))
    gap = sum(1 for _ in itertools.takewhile(lambda x: x == -1, reversed(prefix)))
    weighted = np.bincount(prev, weights=np.power(0.7, np.arange(len(prev))), minlength=K)
    return History(prev, stage, min(2, gap), weighted)


def prior(y):
    return (np.bincount(y, minlength=K) + .5) / (len(y) + .5*K)


@dataclass(frozen=True)
class Config:
    family: str
    depth: int = 0
    alpha: float = 0.0
    beta: float | None = None  # None denotes no within-conversation blending.
    stage: bool = True
    gap: bool = True
    param: float = 0.0
    tilt: float = 0.0


def grid():
    yield "majority", Config("majority")
    yield "repeat", Config("repeat")
    for k in (1, 2, 3, 5):
        yield f"markov{k}", Config("markov", depth=k)
    for alpha in (4, 16, 64):
        yield "interpolated3", Config("markov", depth=3, alpha=alpha)
        yield "stage_gap", Config("prefix", alpha=alpha)
    for c in (.1, 1):
        yield "logit", Config("logit", param=c)
        yield "roles_logit", Config("roles_logit", param=c)
    for leaf in (5, 20):
        yield "extra_trees", Config("extra_trees", param=leaf)
    for leaves in (7, 15):
        yield "boosted", Config("boosted", param=leaves)
    for depth, alpha, beta in itertools.product((1, 3), (4, 16, 64), (None, 12)):
        yield "prefix", Config("prefix", depth, alpha, beta)


def keys(past: History, c: Config):
    if c.family == "markov":
        if not past.prev:
            yield ()
        for k in range(1, min(c.depth, len(past.prev)) + 1):
            yield past.prev[:k]
        return
    key = ()
    if c.stage:
        key += (past.stage,)
        yield key
    if c.gap:
        key += (past.gap,)
        yield key
    for label in past.prev[:c.depth]:
        key += (label,)
        yield key


class Transitions:
    """All data-dependent counts come from the training set only."""

    def __init__(self, train: Sample, config: Config):
        self.config = config
        self.pi = prior(train.labels)
        self.counts = defaultdict(lambda: np.zeros(K, dtype=float))
        for prefix, y in zip(train.prefixes, train.labels):
            for key in keys(history(prefix), config):
                self.counts[key][y] += 1

    def probabilities(self, prefix: tuple[int, ...]):
        c = self.config
        past = history(prefix)
        p = self.pi
        if c.family in {"majority", "repeat"}:
            if c.family == "repeat" and past.prev:
                return np.eye(K)[past.prev[0]]
            return p
        for key in keys(past, c):
            counts = self.counts.get(key)
            if counts is None:
                break
            if c.alpha:
                p = (counts + c.alpha*p) / (counts.sum() + c.alpha)
            else:
                p = (counts + .5) / (counts.sum() + .5*K)
        if c.beta is not None:
            p = (c.beta*p + past.weighted) / (c.beta + past.weighted.sum())
        return p

    def predict(self, prefixes):
        return np.stack([self.probabilities(x) for x in prefixes])


def features(prefix: tuple[int, ...], rich: bool):
    past = history(prefix)
    m = len(past.prev)
    leading_role = prefix[-1] == -1 if prefix else False
    run = sum(1 for _ in itertools.takewhile(lambda x: (x == -1) == leading_role, reversed(prefix)))
    row = {"turn": math.log1p(len(prefix)), "support": math.log1p(m),
           "seek": math.log1p(len(prefix) - m), "run": math.log1p(run),
           "support_ratio": m / max(1, len(prefix)),
           "roles": "".join("u" if v == -1 else "s" for v in prefix[-4:]),
           "phase": str(past.stage), "gap": str(past.gap),
           "phase_gap": f"{past.stage}:{past.gap}"}
    if rich:
        counts = np.bincount(past.prev, minlength=K) / max(1, m)
        decay = past.weighted / max(1, past.weighted.sum())
        for i in range(K):
            row[f"count{i}"], row[f"recent{i}"] = counts[i], decay[i]
        for i in range(3):
            row[f"lag{i}"] = str(past.prev[i]) if i < m else "BOS"
        row.update(pair=f"{row['lag0']}:{row['lag1']}", phase_prev=f"{past.stage}:{row['lag0']}",
                   gap_prev=f"{past.gap}:{row['lag0']}")
    return row


def fit_predict(train, target, c: Config) -> dict[str, np.ndarray]:
    """Return probabilities before class-prior correction, plus forest seed controls."""
    if c.family not in {"logit", "roles_logit", "extra_trees", "boosted"}:
        return {"mean": Transitions(train, c).predict(target.prefixes)}
    vectorizer = DictVectorizer(sparse=c.family != "boosted")
    def matrix(sample):
        return (features(p, c.family != "roles_logit") for p in sample.prefixes)
    x = vectorizer.fit_transform(matrix(train))
    x_eval = vectorizer.transform(matrix(target))
    if c.family == "boosted":
        model = HistGradientBoostingClassifier(learning_rate=.08, max_iter=80, max_leaf_nodes=int(c.param),
                                              l2_regularization=4, min_samples_leaf=32, random_state=13,
                                              early_stopping=False)
    elif c.family == "extra_trees":
        estimates = {}
        for seed in SEEDS:
            model = ExtraTreesClassifier(n_estimators=128, min_samples_leaf=int(c.param),
                                         random_state=seed, max_features="sqrt", n_jobs=1)
            estimates[str(seed)] = model.fit(x, train.labels).predict_proba(x_eval)
        return {**estimates, "mean": np.mean(list(estimates.values()), axis=0)}
    else:
        # The protocol's inverse strength C is 1/alpha in the pinned sklearn API.
        model = LogisticRegression(alpha=1/c.param, max_iter=1000, random_state=13)
    return {"mean": model.fit(x, train.labels).predict_proba(x_eval)}


def decide(prob, pi, tilt):
    return (prob / np.power(pi, tilt)).argmax(axis=-1)


def rollout(train: Sample, role_streams, config: Config):
    """Only role presence is needed. All past supporter actions are this model's own."""
    predictor = Transitions(train, config)
    output = []
    for roles in role_streams:
        suffix = []
        for supporter in roles:
            if supporter:
                p = predictor.probabilities(tuple(suffix))
                if suffix:
                    output.append(p)
                suffix.append(int(decide(p, predictor.pi, config.tilt)))
            else:
                suffix.append(-1)
    return np.stack(output)


def shuffled(sample: Sample) -> Sample:
    rng = random.Random(13)
    result = []
    for prefix in sample.prefixes:
        past = [x for x in prefix if x != -1]
        rng.shuffle(past)
        labels = iter(past)
        result.append(tuple(-1 if x == -1 else next(labels) for x in prefix))
    return replace(sample, prefixes=tuple(result))
