"""EmoBench artifacts and a bounded probe of Echo's existing Chinese policy."""
from __future__ import annotations

from collections import Counter, defaultdict
import math
import sys

import numpy as np

from data import ROOT, Choice, digest, emotion, normalize, require

def ordered(item: Choice, reverse=False):
    return tuple(sorted(range(len(item.options)), reverse=reverse,
                        key=lambda i: digest("R20v1.choice", item.scenario, item.subject,
                                             item.kind, item.options[i])))


def grams(s):
    s = normalize(s)
    return {s[i:i + 2] for i in range(max(1, len(s) - 1))}


def decisions(item: Choice):
    order = ordered(item)
    u = grams(item.scenario + item.subject)
    def overlap(text):
        v = grams(text)
        return len(u & v) / math.sqrt(len(u) * len(v))
    def pick(fn):
        return max(order, key=lambda i: fn(item.options[i]))
    return {"first": 0, "last": len(order) - 1, "shuffled_first": order[0],
            "longest": pick(len), "shortest": pick(lambda s: -len(s)),
            "question": pick(lambda s: int("?" in s or "？" in s)),
            "overlap": pick(overlap)}


def correct(q, index):
    return (isinstance(index, int) and not isinstance(index, bool)
            and 0 <= index < len(q.item.options) and q.item.options.count(q.label) == 1
            and q.item.options[index] == q.label)


def group_scores(questions, predictions):
    """Predictions indexed like questions, no IDs supplied to predictors."""
    require(len(questions) == len(predictions), "Incomplete score array")
    rows = defaultdict(list)
    per_task = defaultdict(list)
    for q, choice in zip(questions, predictions):
        valid = q.item.options.count(q.label) == 1
        values = {k: float(correct(q, v)) for k, v in choice.items()}
        values["uniform"] = float(valid) / len(q.item.options)
        rows[q.language, q.item.kind].append((q.block, values))
        if q.item.kind in ("response", "action"):
            rows[q.language, "EA"].append((q.block, values))
        else:
            per_task[q.language, q.qid].append((q.block, values))
    for (lang, _), items in per_task.items():
        require(len(items) == 2 and items[0][0] == items[1][0], "Incomplete EU pair")
        (block, a), (_, b) = items
        rows[lang, "EU"].append((block, {k: a[k] * b[k] for k in a}))
    return {lang + "_" + kind: summarize(entries) for (lang, kind), entries in sorted(rows.items())}


def summarize(entries):
    names = sorted(entries[0][1])
    blocks = sorted({b for b, _ in entries})
    ids = {b: i for i, b in enumerate(blocks)}
    counts = np.zeros(len(blocks))
    hits = np.zeros((len(blocks), len(names)))
    for block, v in entries:
        counts[ids[block]] += 1
        hits[ids[block]] += [v[k] for k in names]
    weights = np.random.default_rng(204021).multinomial(len(blocks), [1 / len(blocks)] * len(blocks), 2000)
    boot = (weights @ hits) / (weights @ counts)[:, None]
    return {"items": len(entries), "groups": len(blocks), "accuracy": {
        k: {"mean": float(hits[:, j].sum() / len(entries)),
            "ci": np.quantile(boot[:, j], [.025, .975]).tolist()} for j, k in enumerate(names)}}


def unquote(s):
    s = s.strip()
    return s[1:-1].strip() if len(s) >= 2 and (s[0], s[-1]) in {
        ('"', '"'), ("“", "”"), ("「", "」"), ("‘", "’"), ("'", "'")} else s


def echo_probe(items, strip=False):
    # The scenario is supplied verbatim as a user turn. This is a third-person
    # stress probe, not a transcript or an end-to-end test of the application.
    sys.path.insert(0, str(ROOT / "examples/emotional-companion"))
    try:
        from core.schema import AgentState
        from core import support
    finally:
        sys.path.pop(0)
    rows = [q for q in items if q.language == "zh" and q.item.kind == "response"]
    modes, results = Counter(), {}
    texts_changed = 0
    for strict in (False, True):
        stat = Counter({"questions": 0, "no_interventions": 0, "preferred_flagged": 0,
                        "other_flagged": 0, "other_options": 0, "options": 0, "kept": 0,
                        "all_flagged": 0, "invalid_label": 0})
        for q in rows:
            state = AgentState(user_id="probe", turn_id="synthetic", user_input=q.item.scenario)
            if not strict:
                modes[support.mode(state) or "inactive"] += 1
            stat["questions"] += 1
            if q.item.options.count(q.label) != 1:
                stat["invalid_label"] += 1
                continue
            flagged = []
            for text in q.item.options:
                draft = unquote(text) if strip else text
                if not strict:
                    texts_changed += int(draft != text)
                revision = support.revision(state, draft, strict=strict)
                flagged.append(revision is not None)
                if revision:
                    source = "preferred" if text == q.label else "other"
                    cause = "affect" if revision.startswith("删掉没有依据的感受判断") else "other"
                    stat[source + "_" + cause] += 1
                    if not support.mode(state):
                        stat[source + "_inactive"] += 1
            preferred = flagged[q.item.options.index(q.label)]
            stat.update(options=len(flagged), kept=len(flagged) - sum(flagged),
                        no_interventions=int(not any(flagged)), all_flagged=int(all(flagged)),
                        preferred_flagged=int(preferred), other_flagged=sum(flagged) - int(preferred),
                        other_options=len(flagged) - 1)
        results["strict" if strict else "relaxed"] = dict(stat)
    return {"mode": dict(modes), "format_changes": texts_changed, **results}


def analyze():
    rows, meta = emotion()
    choices = [decisions(q.item) for q in rows]
    return {"split": meta, "bad_labels": sum(q.item.options.count(q.label) != 1 for q in rows),
            "duplicate_choices": sum(len(set(q.item.options)) != len(q.item.options) for q in rows),
            "development": group_scores(rows, choices),
            "echo_zh_response": echo_probe(rows), "format_sensitivity": echo_probe(rows, strip=True)}
