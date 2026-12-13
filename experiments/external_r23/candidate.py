"""R23A. Surface-form diagnostics, with only aggregates exported."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import math
import re

import numpy as np
from sources import contract, require


@dataclass(frozen=True)
class Candidate:
    index: int
    score: float
    features: tuple
    token: bytes


@dataclass(frozen=True)
class Group:
    source: bytes
    conversation: bytes
    turn: bytes
    prompt: tuple
    members: tuple[Candidate, ...]

    @property
    def fold(self):
        return int.from_bytes(self.source[:8], "big") % 5


def token(s: str) -> bytes:
    if not isinstance(s, str):
        raise ValueError("Unexpected character data")
    return sha256(s.encode("utf-8")).digest()


def features(x):
    return (len(x), math.log1p(len(x)), x.count("\n"), x.count("?") + x.count("？"),
            x.count("<svg"), x.count("<path"), x.count(chr(96)*3), len(re.findall("[0-9]", x)))


def project(rows):
    bins, count = defaultdict(lambda: defaultdict(list)), Counter()
    count.update(rows=0, bad_key=0, bad_prompt=0, conflicting_keys=0, invalid=0,
                 repeated_index=0, single=0, flat=0, informative=0, repeated_text=0)
    for row in rows:
        count["rows"] += 1
        if not all(isinstance(row[k], str) and row[k] for k in ("artifact_id", "conv_id", "turn_id")):
            count["bad_key"] += 1
            continue
        key = tuple(token(row[k]) for k in ("artifact_id", "conv_id", "turn_id"))
        try:
            prompt = tuple((entry["role"], token(entry["content"])) for entry in row["prompt"])
            require(all(isinstance(role, str) for role, _ in prompt), "Invalid role")
        except (TypeError, ValueError, KeyError):
            count["bad_prompt"] += 1
            continue
        item = None
        i, s, x = row["assistant_index"], row["score"], row["completion"]
        if (isinstance(i, int) and isinstance(s, (float, int)) and math.isfinite(s)
                and isinstance(x, str)):
            item = Candidate(i, s, features(x), token(x))
        bins[key][prompt].append(item)
    groups, eligible = [], []
    count["nominal_groups"] = len(bins)
    for key, variants in bins.items():
        count["conflicting_keys"] += int(len(variants) > 1)
        for prompt, rows in variants.items():
            if None in rows:
                count["invalid"] += 1
                continue
            if len({m.index for m in rows}) != len(rows):
                count["repeated_index"] += 1
                count["invalid"] += 1
                continue
            g = Group(*key, prompt, tuple(rows))
            groups.append(g)
            if len({m.token for m in rows}) != len(rows):
                count["repeated_text"] += 1
            if len(rows) == 1:
                count["single"] += 1
            elif len({m.score for m in rows}) == 1:
                count["flat"] += 1
            else:
                eligible.append(g)
                count["informative"] += 1
    count["groups_after_split"] = len(groups) + count["invalid"]
    count["valid_groups"] = len(groups)
    count["valid_artifacts"] = len({g.source for g in groups})
    count["valid_dialogues"] = len({(g.source, g.conversation) for g in groups})
    count["informative_artifacts"] = len({g.source for g in eligible})
    count["eligible_rows"] = sum(len(g.members) for g in eligible)
    count["n_distribution"] = dict(sorted(Counter(str(len(g.members)) for g in groups).items()))
    count["fold_sizes"] = [sum(g.fold == f for g in eligible) for f in range(5)]
    prompt_folds = defaultdict(set)
    for g in eligible:
        prompt_folds[g.prompt].add(g.fold)
    count["cross_fold_prompt_groups"] = sum(len(prompt_folds[g.prompt]) > 1 for g in eligible)
    return groups, eligible, dict(count)


def rows(path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    columns = ("artifact_id", "conv_id", "turn_id", "assistant_index",
               "completion", "score", "prompt")
    pf = pq.ParquetFile(path, pre_buffer=False)
    require(pf.metadata.num_rows == contract()["A"]["rows"], "Unexpected train row count")
    require(set(columns) <= set(pf.schema_arrow.names), "Schema changed")
    for batch in pf.iter_batches(batch_size=64, columns=list(columns), use_threads=False):
        yield from batch.to_pylist()


def standard(x):
    x = np.asarray(x, dtype=np.float64)
    sd = x.std(axis=0)
    return (x - x.mean(axis=0)) / np.where(sd > 0, sd, 1.0)


def design(group, with_index):
    return standard([m.features + ((m.index,) if with_index else ()) for m in group.members])


def ridge(groups, with_index=False):
    # Each candidate group has unit weight. Held fold outcomes never enter the fit.
    matrices = [design(g, with_index) for g in groups]
    scores = [None] * len(groups)
    for fold in range(5):
        xx = np.eye(matrices[0].shape[1])
        xy = np.zeros(xx.shape[0])
        for g, x in zip(groups, matrices):
            if g.fold != fold:
                y = standard([m.score for m in g.members])
                xx += x.T @ x / len(y)
                xy += x.T @ y / len(y)
        weight = np.linalg.solve(xx, xy)
        for i, (g, x) in enumerate(zip(groups, matrices)):
            if g.fold == fold:
                scores[i] = x @ weight
    return scores


def score(group, prediction):
    y = np.asarray([m.score for m in group.members])
    p = np.asarray(prediction)
    require(y.shape == p.shape and np.isfinite(p).all(), "Bad ranking predictions")
    i, j = np.where(y[:, None] > y[None, :])
    require(i.size > 0, "Flat group")
    picked = p == p.max()
    auc = ((p[i] > p[j]).mean() + 0.5 * (p[i] == p[j]).mean())
    top = (y[picked] == y.max()).mean()
    return float(auc), float(top)


def summarize(groups, scores):
    by_source = defaultdict(list)
    for g, metric in zip(groups, scores, strict=True):
        by_source[g.source].append(metric)
    if not groups:
        return None
    return {"artifact": np.mean([np.mean(values, axis=0) for values in by_source.values()],
                                axis=0).tolist(),
            "group": np.mean(scores, axis=0).tolist()}


def predictions(groups):
    if not groups:
        return {}
    result = {}
    policies = {"chance": lambda m: 0, "long": lambda m: m.features[0],
                "short": lambda m: -m.features[0], "questions": lambda m: m.features[3],
                "low_index": lambda m: -m.index, "high_index": lambda m: m.index}
    for name, rule in policies.items():
        result[name] = summarize(groups, [score(g, [rule(m) for m in g.members]) for g in groups])
    for with_index in [False, True]:
        y = ridge(groups, with_index)
        result["ridge_index" if with_index else "ridge"] = summarize(
            groups, [score(g, p) for g, p in zip(groups, y, strict=True)])
    return result


def continuation(valid, eligible):
    # Future prefixes are an audit only. This runs after all predictions are scored.
    extensions = defaultdict(list)
    for g in valid:
        p = g.prompt
        if len(p) >= 2 and p[-2][0] == "assistant" and p[-1][0] == "user":
            extensions[g.source, g.conversation, p[:-2]].append((g.turn, p[-2][1]))
    count = Counter(absent=0, ambiguous=0, unmatched=0, connected=0, chosen_top=0)
    keep, hits = [], []
    for g in eligible:
        links = [digest for key, digest in extensions[g.source, g.conversation, g.prompt]
                 if key != g.turn]
        matches = [m for m in g.members if m.token in links]
        if not links:
            count["absent"] += 1
        elif len(links) > 1 or len(matches) > 1:
            count["ambiguous"] += 1
        elif not matches:
            count["unmatched"] += 1
        else:
            count["connected"] += 1
            high = max(m.score for m in g.members)
            hit = int(matches[0].score == high)
            count["chosen_top"] += hit
            keep.append(g)
            hits.append([hit, sum(m.score == high for m in g.members) / len(g.members)])
    require(sum(count[k] for k in ("absent", "ambiguous", "unmatched", "connected")) ==
            len(eligible), "Continuation mass lost")
    return {"counts": dict(count), "top_and_chance": summarize(keep, hits)}


def analyze(valid, eligible, counts):
    return {"input": counts, "columns": ["pair_accuracy", "top_hit"],
            "predict": predictions(eligible), "continuation": continuation(valid, eligible)}
