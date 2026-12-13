"""Post-result R23A checks. No private source material or per-example exports."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import replace

import numpy as np
from sources import require


def direct_match(path):
    """Independent check: compare actual generated strings, no hashes or text output."""
    import pyarrow.parquet as pq
    keys = ["artifact_id", "conv_id", "turn_id", "assistant_index",
            "prompt", "completion", "score"]
    table = pq.read_table(path, columns=keys, use_threads=False, pre_buffer=False)
    dialogs = defaultdict(lambda: defaultdict(list))
    for record in table.to_pylist():
        dialogs[record["artifact_id"], record["conv_id"]][record["turn_id"]].append(record)
    total, strata, connected = Counter(), defaultdict(Counter), defaultdict(set)
    for (artifact, _), turns in dialogs.items():
        for values in turns.values():
            prefix = values[0]["prompt"]
            n = len(prefix)
            require(len(values) == 2 and prefix == values[1]["prompt"] and
                    values[0]["score"] != values[1]["score"], "Follow-up group changed")
            scores = {v["completion"]: v["score"] for v in values}
            require(len(scores) == 2, "Duplicate responses")
            options = set()
            for other in turns.values():
                p = other[0]["prompt"]
                if (len(p) >= n + 2 and p[:n] == prefix and p[n]["role"] == "assistant"
                        and p[n+1]["role"] == "user"):
                    options.add((len(p)-n, p[n]["content"]))
            selected = {entry for _, entry in options if entry in scores}
            kind = "absent"
            hit = None
            if options and len(selected) != 1:
                kind = "ambiguous_or_no_match"
            elif len(selected) == 1:
                chosen, = selected
                kind = "direct" if (2, chosen) in options else "distant_only"
                hit = scores[chosen] == max(scores.values())
                connected[kind].add(artifact)
            for target in (total, strata[str(n)]):
                target["groups"] += 1
                target[kind] += 1
                if hit is not None:
                    target[kind + "_top"] += int(hit)
    return {"all": dict(total), "by_prefix_length": {k: dict(v) for k, v in strata.items()},
            "covered_artifacts": {k: len(v) for k, v in connected.items()},
            "covered_any": len(set().union(*connected.values()))}


def partition(groups):
    """Link repeated prompts OR repeated candidates transitively; use smallest source hash."""
    parent = {g.source: g.source for g in groups}

    def root(x):
        while x != parent[x]:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    representative = {}
    for g in groups:
        for key in [g.prompt, *(item.token for item in g.members)]:
            a, b = root(g.source), root(representative.setdefault(key, g.source))
            if a != b:
                parent[max(a, b)] = min(a, b)
    return {source: root(source) for source in parent}


def cluster_interval(groups, labels, components):
    """Resample whole components, maintaining equal weights per source artifact."""
    source_scores = defaultdict(list)
    for g, values in zip(groups, labels, strict=True):
        source_scores[g.source].append(values)
    by_component = defaultdict(list)
    for source, items in source_scores.items():
        by_component[components[source]].append(np.mean(items, axis=0))
    ordered = sorted(by_component)
    counts = np.array([len(by_component[k]) for k in ordered])
    totals = np.array([np.sum(by_component[k], axis=0) for k in ordered])
    rng = np.random.Generator(np.random.PCG64(23003))
    values = []
    for _ in range(50):
        indices = rng.integers(len(ordered), size=(100, len(ordered)))
        values.append(totals[indices].sum(axis=1)/counts[indices].sum(axis=1, keepdims=True))
    return np.percentile(np.concatenate(values), [2.5, 97.5], axis=0).T.tolist()


def report(path, groups):
    from candidate import score, summarize, ridge
    if not groups:
        return {}
    components = partition(groups)
    blocked = [replace(g, source=components[g.source]) for g in groups]
    sizes = Counter(components.values())
    result = {
        "note": "exploratory-after-first-results",
        "components": len(sizes), "largest": max(sizes.values()),
        "fold_sizes": [sum(g.fold == f for g in blocked) for f in range(5)],
        "reconnect": direct_match(path),
    }
    labels = defaultdict(list)
    for g in groups:
        labels["long"].append(score(g, [m.features[0] for m in g.members]))
        labels["questions"].append(score(g, [m.features[3] for m in g.members]))
    for key, flag in [("ridge", False), ("ridge_index", True)]:
        for g, predictions in zip(groups, ridge(blocked, flag), strict=True):
            labels[key].append(score(g, predictions))
    intervals = cluster_interval(groups, np.array(list(labels.values()))[:, :, 0].T, components)
    result["metrics"] = {
        key: {"artifact_pair": summarize(groups, values)["artifact"][0], "interval": bounds}
        for (key, values), bounds in zip(labels.items(), intervals, strict=True)}
    informative = [x[0] for x in labels["questions"] if x[0] != 0.5]
    result["question_decisive"] = {"count": len(informative),
                                   "hits": sum(v == 1. for v in informative)}
    return result
