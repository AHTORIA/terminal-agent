"""Scoring and synthetic intervention evaluation. No raw examples leave memory."""
from __future__ import annotations

from collections import Counter, defaultdict
import ast

from bind import K, WORDS, Index, decide, grams, natural, tokens
from dev import DESIGN, orders, require
from intervene import mirror, select


def evaluate_policy(index, ranked, question, aggregates):
    order = ranked.get("rrf", ranked["bm25"])
    pair = select(question, index.words, order)
    if pair is None:
        aggregates["coverage"]["ineligible"] += 1
        return
    aggregates["coverage"]["eligible"] += 1
    location = "adjacent" if pair.adjacent else "separate"
    aggregates["coverage"][location] += 1
    for variant in ("verbatim", "noisy", "offpair", "ambiguous"):
        for action in ("withdraw", "correct"):
            test = variant + "/" + action
            conditions, observed = [], []
            for msg, drop, keep in mirror(question, index.words, pair, variant, action):
                answers = decide(index, order, msg, DESIGN["methods"])
                require({drop, keep} <= set(answers["raw"]), "Malformed stress case")
                require(all(len(set(answer)) == len(answer) == K for answer in answers.values()),
                        "Budget mismatch")
                observed.append(answers)
                conditions.append((drop, keep))
            if variant == "ambiguous":
                require(observed[0] == observed[1], "Side information leaked into blind arms")
            for method in observed[0]:
                key = f"{test}/{method}"
                row = aggregates[key]
                row["n"] += 1
                strict = True
                for (drop, keep), answers in zip(conditions, observed):
                    release = answers[method]
                    exposed, retained = drop in release, keep in release
                    ok = not exposed and retained
                    strict &= ok
                    row["exposed"] += int(exposed)
                    row["kept"] += int(retained)
                    row["clean_live"] += int(ok)
                    row["words"] += sum(min(WORDS, len(index.words[j])) for j in release)
                    row["collateral"] += len(set(answers["raw"]) - {drop} - set(release))
                row["both"] += int(strict)
                row[location + "_both"] += int(strict)
                if variant == "ambiguous":
                    require(not strict, "Impossible counterfactual passed")
            for m in DESIGN["methods"]:
                a, b = observed
                if a[m + "/bound"] == b[m + "/bound"]:
                    aggregates[test + "/" + m + "/joint"]["collision"] += 1
                for output in observed:
                    if output[m + "/greedy"] != output[m + "/joint"]:
                        aggregates[test + "/" + m + "/joint"]["greedy_difference"] += 1


def predict(history, public, cache):
    """No labels here. Names of individual queries are used only for frozen-score joins."""
    idx = Index(history)
    stress = defaultdict(Counter)
    natural_top = {}
    for qid, question in public.items():
        rank = orders(history, question, cache[qid] if cache is not None else None)
        natural_top[qid] = {method + "/" + mode: natural(order, idx.words, mode)
                            for method, order in rank.items()
                            for mode in ("raw", "marker", "adjacent", "forward", "shift")}
        evaluate_policy(idx, rank, question, stress)
    return natural_top, dict(stress)


def audit(history, rows, predictions):
    """Only this scoring stage can read category, previous preference and snippet annotations."""
    from pm2_labels import interpret, locate
    require(rows.keys() == predictions.keys(), "Prediction mismatch")
    info, data = Counter(), defaultdict(Counter)
    seq = [tokens(t) for t in history]
    flagged = {i for i, w in enumerate(seq) if "forget" in w}
    info["history_turns"] = len(seq)
    info["flagged"] = len(flagged)
    info["adjacent_masked"] = len(flagged | {i - 1 for i in flagged if i})
    info["forward_masked"] = len(flagged | {i + 1 for i in flagged if i + 1 < len(seq)})
    aligned_markers = set()
    texts = {n: [grams(x, n) for x in seq] for n in (3, 4, 5)}
    limited = [grams(x[:WORDS], 4) for x in seq]
    withdraw = [key for key, row in rows.items() if interpret(row) == "withdraw"]
    rotation = dict(zip(withdraw, withdraw[1:] + withdraw[:1])) if len(withdraw) > 1 else {}
    for key, row in rows.items():
        kind = interpret(row)
        info["rows"] += 1
        info[kind] += 1
        info["other_update"] += int(kind != "withdraw" and row["updated"] == "True")
        snippet = tuple(m["content"] for m in ast.literal_eval(row["related_conversation_snippet"])
                        if m["role"] == "user")
        spans = locate(history, snippet) if snippet else ()
        span = spans[0] if len(spans) == 1 else ()
        info["aligned_" + kind] += int(bool(span))
        if kind == "positive" and span:
            info["positive_marker"] += int(any("forget" in seq[i] for i in span))
            for name, indices in predictions[key].items():
                data[name]["positive_any"] += int(not set(span).isdisjoint(indices))
                data[name]["positive_last"] += int(span[-1] in indices)
        if kind != "withdraw":
            continue
        pair = len(span) == 2
        info["aligned_pair"] += int(pair)
        prev = tokens(row["prev_pref"])
        query = tokens(ast.literal_eval(row["user_query"])["content"])
        info["query_marker"] += int("forget" in query)
        info["previous_missing"] += int(not prev)
        if pair:
            info["final_marker"] += int("forget" in seq[span[-1]])
            if span[-1] in flagged:
                aligned_markers.add(span[-1])
            info["first_marker"] += int("forget" in seq[span[0]])
        if key in rotation:
            wrong = grams(tokens(rows[rotation[key]]["prev_pref"]), 4)
            info["rotated_n"] += 1
        else:
            wrong = set()
        for width in (3, 4, 5):
            prefix = f"n{width}_"
            target = grams(prev, width)
            matches = {i for i, s in enumerate(texts[width]) if not target.isdisjoint(s)}
            info[prefix + "long_enough"] += int(bool(target))
            info[prefix + "present"] += int(bool(matches))
            info[prefix + "query"] += int(not target.isdisjoint(grams(query, width)))
            if pair:
                info[prefix + "before"] += int(any(i < span[0] for i in matches))
                info[prefix + "first"] += int(span[0] in matches)
                info[prefix + "last"] += int(span[-1] in matches)
                info[prefix + "after"] += int(any(i > span[-1] for i in matches))
                info[prefix + "only_last"] += int(matches == {span[-1]})
            for name, indices in predictions[key].items():
                record = data[name]
                hit = not matches.isdisjoint(indices)
                record[prefix + "hit"] += int(hit)
                if width == 4:
                    record["n4_capped"] += int(any(not target.isdisjoint(limited[i]) for i in indices))
                    record["rotated_hit"] += int(any(not wrong.isdisjoint(limited[i]) for i in indices))
                    if pair:
                        record["first_included"] += int(span[0] in indices)
                        record["last_included"] += int(span[-1] in indices)
    info["unlinked_flags"] += len(flagged - aligned_markers)
    return dict(info=info, methods=dict(data))
