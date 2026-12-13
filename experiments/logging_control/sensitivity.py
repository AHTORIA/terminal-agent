"""Post-hoc logging-policy diagnostics. No preference labels or judge calls."""
from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
from itertools import permutations
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from logging_control import evaluate as ev
from logging_control import policy as model

DELTA = "lag_minus_plain"
NO_BIAS = "pa_without_intercept"


def convolve(a, b):
    result = Counter()
    for x, nx in a.items():
        for y, ny in b.items():
            result[x + y] += nx * ny
    return result


def pa_without_intercept(rows, query, options):
    weights = {k: Counter() for k in options}

    def vector(text):
        x = model._vector(text, None)
        del x["#bias"]
        return x

    def scores(x):
        return {k: model._dot(w, x) for k, w in weights.items()}

    for text, y in rows:
        x = vector(text)
        if not x:
            continue
        values = scores(x)
        good = values.pop(y)
        rival = model._best(values)
        amount = min(1., max(0., 1. - good + values[rival]) / (2 * model._dot(x, x)))
        for key in x:
            weights[y][key] += amount * x[key]
            weights[rival][key] -= amount * x[key]
    return model._best(scores(vector(query)))


def simulate(openings, actions, options, *, queries=None, extra=False):
    if queries is None:
        queries = openings
    keys = model.ARMS + ((NO_BIAS,) if extra else ())
    outputs = {k: [] for k in keys}
    past = []
    for old, request, y in zip(openings, queries, actions, strict=True):
        q = SimpleNamespace(opening=request, options=options)
        if past:  # before appending current action
            for key in keys:
                answer = (model._select(key, q, past) if key != NO_BIAS
                          else pa_without_intercept(past, request, options))
                outputs[key].append(answer)
        past.append(model.Example(old, y))
    return outputs


def hits(actions, guesses):
    values = {k: sum(a == b for a, b in zip(actions[1:], guess, strict=True)) for k, guess in guesses.items()}
    values[DELTA] = values["log_pa_lag"] - values["log_pa"]
    return values


def measure(groups):
    names = model.ARMS + (DELTA, NO_BIAS)
    normal_counts = Counter()
    distributions = {key: Counter({0: 1}) for key in names}
    checks = defaultdict(lambda: {k: Counter(hits=0, changed=0) for k in names if k != DELTA})
    openings_changed = 0
    for attribute, events in sorted(groups.items()):
        options = ev.mp.SETTINGS[attribute]
        regular, strict, actions = zip(*events)
        openings_changed += sum(a != b for a, b in zip(regular, strict, strict=True))
        blank = ("",) * len(actions)
        base = simulate(regular, actions, options, extra=True)
        normal_counts.update(hits(actions, base))
        for name, prior, query in (("strict_query", regular, strict), ("strict_everywhere", strict, strict),
                                   ("strip_text", blank, blank)):
            outputs = simulate(prior, actions, options, queries=query, extra=True)
            for key, guesses in outputs.items():
                checks[name][key].update(hits=sum(a == b for a, b in zip(actions[1:], guesses, strict=True)),
                                         changed=sum(a != b for a, b in zip(base[key], guesses, strict=True)))
        local = {key: Counter() for key in names}
        ev.require(len(actions) <= 8, "Enumeration restricted to the fixed short development stream")
        for permutation in sorted(set(permutations(actions))):
            score = hits(permutation, simulate(regular, permutation, options, extra=True))
            for key, n in score.items():
                local[key][n] += 1
        for key in names:
            distributions[key] = convolve(distributions[key], local[key])
    evidence = {}
    for key, dist in distributions.items():
        actual = normal_counts[key]
        total = sum(dist.values())
        tail = sum(n for score, n in dist.items() if score >= actual)
        ev.require(dist[actual] >= 1, "Observed statistic outside permutation support")
        evidence[key] = {"observed": actual, "mean": sum(x*n for x, n in dist.items()) / total,
                         "inclusive_upper": tail / total, "tail_n": str(tail), "total": str(total)}
    return dict(order_null=evidence, query_text_changes=opened_count(groups, openings_changed), ablations=checks)


def opened_count(groups, changes):
    return {"all_changed": changes, "all_action_records": sum(map(len, groups.values())),
            "warm_actions": sum(len(v) - 1 for v in groups.values())}


def strict_before(session):
    before = []
    for row in session.messages:
        if row["role"] == "assistant" and model.ACTION.search(row["content"]):
            break
        before.append(row)
    cut = ev.obs.compact(ev.mp.Session(tuple(before)))
    return model.before_actions(cut)[0]


def compute(root):
    ev.require(ev.mp.HASHES[ev.ACTOR] == ev.ARCHIVE, "Archive version changed")
    ev.require((root / "user_a.tar.gz").resolve() == root.resolve() / "user_a.tar.gz", "Unexpected archive alias")
    sessions, _ = ev.mp.load(root, actor=ev.ACTOR)
    groups = defaultdict(list)
    for s in sessions:
        text, marks = model.before_actions(ev.obs.compact(s))
        if marks:
            strict = strict_before(s)
            for key, action in marks:
                groups[key].append((text, strict, action))
    results = measure(groups)
    # Aggregate-only cross-check against the direct API run, after deriving all outputs.
    primary = json.loads((HERE / "dev.json").read_text("utf8"))["action_prediction"]
    for key in model.ARMS:
        ev.require(primary["hit_total"][key]["warm"][0] == results["order_null"][key]["observed"],
                   "Action simulation differs from prefix API")
    ev.require(math.isclose(primary["conditional_repeats"]["p_upper"],
                            results["order_null"]["log_last"]["inclusive_upper"]), "Null distribution mismatch")
    code = ev.sources()
    for name in ("SENSITIVITY.md", "sensitivity.py"):
        code[name] = sha256((HERE / name).read_text("utf-8").encode()).hexdigest()
    return dict(code_sha256=code, archive_sha256=ev.ARCHIVE, **results)


if __name__ == "__main__":
    cli = ev.argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ev.CACHE)
    cli.add_argument("--write-dev", action="store_true")
    args = cli.parse_args()
    obj = compute(args.root)
    raw = (json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    target = HERE / "sensitivity.json"
    if args.write_dev:
        with target.open("xb") as stream:
            stream.write(raw)
    else:
        ev.require(json.loads(target.read_text("utf8")) == obj, "Post-hoc aggregate changed")
    print("sensitivity", sha256(raw).hexdigest())
    print(json.dumps(obj["order_null"], sort_keys=True))
    print(json.dumps(obj["query_text_changes"]))
    print(json.dumps(obj["ablations"], sort_keys=True))
