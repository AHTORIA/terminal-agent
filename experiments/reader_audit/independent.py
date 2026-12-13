"""Rebuild evidence from identifiers and primary aggregates without the production report helpers."""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import redirect_stdout
from functools import reduce
import io
import json
import math
import operator
import statistics

import numpy as np

import locomo_reader as reader
from receipts import require
from reference_audit import official

H1 = "mini-rrf-primary"
H2 = "bounded-expanded-multiple"


def targets(data):
    truth = {t.key: t for _, _, block in reader.groups("locomo", data) for t in block}
    require(Counter(t.kind for t in truth.values()) == dict(zip("12345", [282, 321, 96, 841, 446])),
            "Unexpected question counts")
    return truth


def select(truth):
    primary = [k for k, t in truth.items() if t.kind != "5"]
    annotated = [k for k in primary if truth[k].evidence]
    multiple = [k for k in annotated if len(truth[k].evidence) > 1]
    require([len(x) for x in (primary, annotated, multiple)] == [1540, 1536, 409], "Wrong masks")
    return {"all": list(truth), "primary": primary, "multiple": multiple,
            "single": [k for k in annotated if len(truth[k].evidence) == 1],
            **{f"category_{i}": [k for k, t in truth.items() if t.kind == i] for i in "12345"}}


def evidence(t, x):
    if not t.evidence:
        return dict(recall=None, all=None, any=None)
    selected = {t.identifiers[i] for i in x.positions}
    matches = [v in selected for v in t.evidence]
    return dict(recall=sum(matches) / len(matches), all=int(all(matches)), any=int(any(matches)))


def constants(data, truth, links):
    evaluate = official(data / "reference")["eval_question_answering"]
    candidate = [x for x in links if x.arm == "none" and x.choices]
    tests = [dict(category=int(t.kind), answer=t.response, prediction=reader.NOT_GIVEN,
                  evidence=list(t.evidence)) for t in truth.values()]
    for x in candidate:
        tests.append(dict(category=5, answer=truth[x.key].response, prediction=x.choices[1],
                          evidence=list(truth[x.key].evidence)))
    with redirect_stdout(io.StringIO()):
        values, _, _ = evaluate(tests)
    primary = [v for v, t in zip(values[:len(truth)], truth.values(), strict=True) if t.kind != "5"]
    return dict(always_not_given=dict(all=statistics.mean(values[:len(truth)]),
                                      primary=statistics.mean(primary)),
                option_b_successes=int(sum(values[len(truth):])), adversarial=len(candidate))


def coverage(truth, links):
    by = {(x.arm, x.key): x for x in links}
    out = {}
    for label in (H1, H2):
        a, b, scope = label.split("-")
        keys = select(truth)[scope]
        src = [k for k in keys if truth[k].evidence]
        mat = {arm: [evidence(truth[k], by[arm, k])["all"] for k in src] for arm in (a, b)}
        diff = [x-y for x, y in zip(mat[a], mat[b])]
        out[label] = dict(n=len(keys), with_evidence=len(src),
                          same_messages=sum(by[a, k].message == by[b, k].message for k in keys),
                          complete={arm: sum(m) for arm, m in mat.items()},
                          gains=diff.count(1), losses=diff.count(-1), ties=diff.count(0))
    return out


def equal(a, b):
    if isinstance(b, (float, np.floating)):
        require(math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12), "Numeric discrepancy")
    else:
        require(a == b, "Unexpected categorical value or count")


def reconstruct(data, truth, links, generated, table):
    """Verify reply interpretation, costs and agreement against pinned upstream metrics."""
    require(set(generated) == {x.message for x in links}, "Wrong unique reply set")
    require(set(table) == set(reader.DEFAULT) and all(set(arm) == set(truth) for arm in table.values()),
            "Wrong question IDs")
    evaluate = official(data / "reference")["eval_question_answering"]
    tests, actual = [], []
    for x in links:
        q, g, row = truth[x.key], generated[x.message], table[x.arm][x.key]
        answer = g["value"].strip()
        invalid = 0
        if q.kind == "5":
            answer = answer.lower()
            if len(answer) in {1, 3}:
                valid = {"(a)": 0, "a": 0, "(b)": 1, "b": 1}
                invalid = int(answer not in valid)
                answer = x.choices[valid.get(answer, 1)]
        expected = dict(block=q.block, kind=q.kind, n_gold=len(q.evidence), n=len(x.positions),
                        included=q.kind != "5" and bool(q.evidence), invalid_short=invalid,
                        not_given_first=int(x.choices[:1] == (reader.NOT_GIVEN,)),
                        empty=int(not g["value"].strip()), wall_ms=g["wall_ms"],
                        **{k: g["call"][k] for k in ("input", "output", "stop")}, **evidence(q, x))
        for field, value in expected.items():
            equal(row[field], value)
        tests.append(dict(category=int(q.kind), answer=q.response, prediction=answer, evidence=list(q.evidence)))
        actual.append(row)
    # Frozen script checks recall via upstream with prediction_context. Here we
    # independently count retrieved identifiers and ask upstream only for F1.
    with redirect_stdout(io.StringIO()):
        scores, _, _ = evaluate(tests)
    for row, want in zip(actual, scores, strict=True):
        equal(row["f1"], float(want))
        equal(row["abstention_score"], int(row["kind"] == "5" and want == 1))
        require(0 <= row["f1"] <= 1 and (not row["empty"] or not row["f1"]), "Invalid score")


def paired(diffs, blocks):
    grouped = defaultdict(list)
    for block, d in zip(blocks, diffs, strict=True):
        grouped[block].append(d)
    n = len(grouped)
    sizes = np.asarray([len(g) for g in grouped.values()])
    # np.bincount accumulates in row order. Python 3.12's compensated sum
    # can change a near-cancellation into a block tie or vice versa.
    sums = np.asarray([reduce(operator.add, g, 0.) for g in grouped.values()])
    wins, losses = int(sum(sums > 0)), int(sum(sums < 0))
    active = wins + losses
    require(n <= 10, "Exact block enumeration supports the ten frozen dialogues")
    extreme = sum(abs(2 * mask.bit_count() - active) >= abs(wins - losses) for mask in range(1 << active))
    ids = np.random.default_rng(20261213).integers(n, size=(10000, n))
    micro = sums[ids].sum(axis=1) / sizes[ids].sum(axis=1)
    macro = (sums / sizes)[ids].mean(axis=1)
    return dict(n=len(diffs), blocks=n, delta=statistics.mean(diffs),
                block_delta=statistics.mean(statistics.mean(g) for g in grouped.values()),
                ci95=np.percentile(micro, [2.5, 97.5]).tolist(),
                block_ci95=np.percentile(macro, [2.5, 97.5]).tolist(),
                block_sign=dict(wins=wins, losses=losses, ties=n-active, p_two_sided=extreme / (1 << active)))


def audit(data, links, generated, table, report):
    truth = targets(data)
    masks = select(truth)
    observed = report["observed"]
    require(observed["metrics"] == reader.digest(table), "Numeric table digest mismatch")
    reconstruct(data, truth, links, generated, table)
    controls = constants(data, truth, links)
    for mask, score in controls["always_not_given"].items():
        equal(report["constant_no_evidence"][mask], score)
    expected = dict(unique=len(generated), logical=len(links), upstream_agreement=len(links),
                    wall_ms=sum(r["wall_ms"] for r in generated.values()),
                    **{k: sum(r["call"][k] for r in generated.values()) for k in ("input", "output")})
    for k, v in expected.items():
        equal(observed[k], v)
    for name, arm in table.items():
        for subset, keys in masks.items():
            group = [arm[k] for k in keys]
            recorded = report["arms"][name][subset]
            equal(recorded["n"], len(group))
            equal(recorded["score"], statistics.mean(r["f1"] for r in group))
            equal(recorded["invalid_short"], sum(r["invalid_short"] for r in group))
            equal(recorded["invalid_short_successes"],
                  sum(r["invalid_short"] * r["abstention_score"] for r in group))
            for label in ("input", "output", "wall_ms"):
                equal(recorded["billed_as_standalone"][label], sum(r[label] for r in group))
    coverage_counts = coverage(truth, links)
    checks = {}
    for label in (H1, H2):
        a, b, subset = label.split("-")
        keys = masks[subset]
        diffs = [table[a][k]["f1"] - table[b][k]["f1"] for k in keys]
        scores = paired(diffs, [truth[k].block for k in keys])
        native = report["comparisons"][label]["paired"]
        require(native["seed"] == 20261213 and native["draws"] == 10000, "Bootstrap changed")
        for key, value in scores.items():
            if isinstance(value, list):
                for x, y in zip(native[key], value, strict=True):
                    equal(x, y)
            else:
                equal(native[key], value)
        counts = coverage_counts[label]
        score_up = scores["delta"] > 0
        counts["complete_up"] = counts["gains"] > counts["losses"]
        checks[label] = dict(scores, coverage=counts,
                             direction_met=bool(score_up and (label == H1 or counts["complete_up"])))
    ps = {k: r["block_sign"]["p_two_sided"] for k, r in checks.items()}
    for k, p in ps.items():
        adj = min(1., max(2 * min(ps.values()), p))
        equal(report["holm_block_sign"][k], adj)
        checks[k]["holm"] = adj
    return dict(observed=expected, controls=controls, primary_endpoints=checks)


def exercise(data, links, tasks):
    """Exercise both scoring paths with fixed dummy completions. Export no fake performance."""
    import locomo_qa_score as native
    generated = {}
    for i, (identifier, _) in enumerate(tasks):
        value = ("", "X", "(b)", "Monday", "not mentioned", "a", "Sun")[i % 7]
        generated[identifier] = dict(value=value, wall_ms=0.1, call=dict(input=7, output=i % 33,
                                                                       stop="length" if i%5 else "stop"))
    table = native.measurements(data, links, generated)
    report = native.report(table)
    truth = targets(data)
    masks = select(truth)
    report["constant_no_evidence"] = {
        scope: statistics.mean(native.locomo_metric(reader.NOT_GIVEN, truth[k].response, truth[k].kind)
                               for k in masks[scope]) for scope in ("all", "primary")}
    report["observed"] = dict(unique=len(tasks), logical=len(links), upstream_agreement=len(links),
                              metrics=reader.digest(table), input=7*len(tasks),
                              output=sum(i%33 for i in range(len(tasks))), wall_ms=len(tasks)*0.1)
    audit(data, links, generated, table, report)
    print(json.dumps(dict(test_only=True, synthetic_messages=len(tasks), logical_checks=len(links),
                          passed=True, model_calls=0)))
