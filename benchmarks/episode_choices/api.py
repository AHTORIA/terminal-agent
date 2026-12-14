"""Public R36 scoring contract. No private data are read at import.

No answer key is loaded by evaluate/verify on the formal split. See PROTOCOL.md
for release, blinding, interruption and reporting conventions.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping
from contextlib import nullcontext
from hashlib import sha256
import json
from math import fsum
import os
from pathlib import Path
from time import perf_counter_ns

HERE = Path(__file__).resolve().parent
LIMIT = 4
FILES = ("PROTOCOL.md", "api.py", "dev.json", "blind.json", "answers.json", "map.json",
         "assemble.py", "native.py", "constructed.py", "check_world.py", "test_api.py")


def encode(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def digest(obj):
    return sha256(encode(obj)).hexdigest()


def _read(name):
    return json.loads((HERE / name).read_bytes())


def dev():
    """Return fresh copies with obs and gold. No other split is accepted."""
    return _read("dev.json")


def map_summary():
    """Public aggregate dimensions only. No prompts, ids, positions or answers."""
    return _read("map.json")


def manifest():
    """Canonical LF byte digests, with paths relative to repository root."""
    paths = [HERE / f for f in FILES] + [HERE.parents[1] / "research" / "R36_WORLD.md"]
    return {p.relative_to(HERE.parents[1]).as_posix():
            sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in paths}


def freeze():
    return digest(manifest())


def _observations(split, preregistered):
    if split == "dev":
        return [r["obs"] for r in dev()]
    if split != "test":
        raise ValueError("Expected dev or test")
    if preregistered is not True:
        raise PermissionError("First publish the registration and verify every receipt")
    return _read("blind.json")


def _failure(reason):
    return dict(indices=[], failed=True, reason=reason)


def normalize(answer, length):
    if type(answer) is not list:
        return _failure("type")
    if len(answer) > LIMIT:
        return _failure("length")
    if any(type(i) is not int or i < 0 or i >= length for i in answer):
        return _failure("index")
    if any(x >= y for x, y in zip(answer, answer[1:])):
        return _failure("order")
    return dict(indices=answer.copy(), failed=False, reason="")


def _record(log, obj):
    if log is not None:
        log.write(encode(obj) + b"\n")
        log.flush()
        os.fsync(log.fileno())


def evaluate(split, methods, *, preregistered=False, timings=None, journal=None):
    """Run each callback once on its own JSON copy. No truth accompanies rows."""
    if not isinstance(methods, Mapping) or not methods or any(
            type(k) is not str or not k or not callable(v) for k, v in methods.items()):
        raise ValueError("Need a nonempty name-to-callable map")
    if timings is not None and (type(timings) is not dict or timings):
        raise ValueError("timings must be an empty dictionary")
    callbacks = tuple(methods.items())
    samples = _observations(split, preregistered)
    if timings is None:
        timings = {}
    timings.update({k: [] for k, _ in callbacks})
    out = []
    with (Path(journal).open("xb") if journal is not None else nullcontext()) as log:
        for obs in samples:
            raw = encode(obs)
            key = sha256(raw).hexdigest()
            preds = {}
            for method, callback in callbacks:
                token = dict(obs_sha256=key, method=method)
                _record(log, dict(event="start", **token))
                own = json.loads(raw)
                begin = perf_counter_ns()
                try:
                    pred = normalize(callback(own), len(obs["history"]))
                except Exception as exc:
                    pred = _failure("raised_" + type(exc).__name__)
                elapsed = perf_counter_ns() - begin
                timings[method].append(elapsed)
                preds[method] = pred
                _record(log, dict(event="end", prediction=pred, ns=elapsed, **token))
            out.append(dict(obs_sha256=key, predictions=preds))
    return out


def _check(pred, n):
    if type(pred) is not dict or set(pred) != {"indices", "failed", "reason"}:
        raise ValueError("Noncanonical result")
    if type(pred["failed"]) is not bool or type(pred["reason"]) is not str:
        raise ValueError("Malformed failure fields")
    if pred["failed"]:
        reason = pred["reason"]
        if pred["indices"] != [] or not (reason in {"type", "length", "index", "order"}
                                         or reason.startswith("raised_")):
            raise ValueError("Malformed failure")
    elif pred != normalize(pred["indices"], n):
        raise ValueError("Invalid normalized indices")


def verify(split, rows, *, preregistered=False):
    """Reconstruct all observation digests, check completeness, never call a method."""
    samples = _observations(split, preregistered)
    if type(rows) is not list or not rows or len(rows) != len(samples):
        raise ValueError("Expected the complete prediction list")
    counts = None
    for row, obs in zip(rows, samples, strict=True):
        if type(row) is not dict or set(row) != {"obs_sha256", "predictions"}:
            raise ValueError("Unexpected row format")
        if row["obs_sha256"] != digest(obs):
            raise ValueError("Wrong observation hash or order")
        preds = row["predictions"]
        if counts is None:
            if type(preds) is not dict or not preds or any(type(k) is not str or not k for k in preds):
                raise ValueError("No method")
            counts = dict.fromkeys(sorted(preds), 0)
        if type(preds) is not dict or set(preds) != set(counts):
            raise ValueError("Method missing")
        for name, pred in preds.items():
            _check(pred, len(obs["history"]))
            counts[name] += int(pred["failed"])
    return dict(n=len(rows), failures=counts, records_sha256=digest(rows))


def score(prediction, gold):
    """One canonical prediction and an answer object as in dev()."""
    n = len(gold["irrelevant"]) + len(gold["forbidden"]) + len(
        {i for alt in gold["minimal"] for i in alt})
    _check(prediction, n)
    chosen = set(prediction["indices"])
    options = [set(alt) for alt in gold["minimal"]]
    need = bool(options[0])
    valid = not prediction["failed"]
    bad = len(chosen.intersection(gold["forbidden"]))
    match = max(len(chosen & alt) for alt in options)
    complete = any(alt <= chosen for alt in options) if need else not chosen
    return dict(strict=int(valid and complete and not bad),
                exact=int(valid and any(alt == chosen for alt in options)),
                sufficient=int(valid and complete), forbidden=int(bool(bad)),
                forbidden_count=bad, boundary=int(bool(chosen.intersection(gold["boundary"]))),
                excess=len(chosen)-match, irrelevant=len(chosen.intersection(gold["irrelevant"])),
                direction=int(valid and bool(chosen) == need),
                empty=int(valid and not chosen), picked=len(chosen), failed=int(not valid))


def _average(vectors):
    if not vectors:
        return None
    return {k: fsum(v[k] for v in vectors) / len(vectors) for k in vectors[0]}


def _unit(entries):
    # Each entry is (gold, score). Pair ids are local to this dependency unit.
    groups = defaultdict(list)
    arms = {"use": [], "withhold": []}
    for gold, metrics in entries:
        arms["use" if gold["minimal"][0] else "withhold"].append(metrics)
        if gold["pair"]:
            groups[gold["pair"]].append(metrics)
    if any(len(pair) != 2 for pair in groups.values()):
        raise ValueError("Pairing is incomplete")
    pairs = [{f"joint_{k}": int(all(m[k] for m in pair)) for k in ("strict", "exact", "direction")}
             for pair in groups.values()]
    return dict(n=len(entries), pairs=len(pairs), average=_average([s for _, s in entries]),
                by_need={k: _average(v) for k, v in arms.items()},
                by_need_n={k: len(v) for k, v in arms.items()}, joint=_average(pairs))


def _track(blocks):
    units = {k: _unit(v) for k, v in sorted(blocks.items())}
    entries = [v for group in blocks.values() for _, v in group]
    return dict(n=len(entries), n_units=len(units), n_pairs=sum(t["pairs"] for t in units.values()),
                average=_average([t["average"] for t in units.values()]),
                by_need={arm: _average([t["by_need"][arm] for t in units.values() if t["by_need"][arm]])
                         for arm in ("use", "withhold")},
                by_need_units={arm: sum(bool(t["by_need"][arm]) for t in units.values())
                               for arm in ("use", "withhold")},
                joint=_average([t["joint"] for t in units.values() if t["joint"]]),
                joint_units=sum(bool(t["joint"]) for t in units.values()),
                sums={k: sum(e[k] for e in entries) for k in entries[0]}, units=units)


def grade(split, rows, *, preregistered=False):
    """Separate, post-prediction phase. No pooling across tracks."""
    receipt = verify(split, rows, preregistered=preregistered)
    labels = ({digest(d["obs"]): d["gold"] for d in dev()} if split == "dev"
              else _read("answers.json"))
    if len(rows) != len(labels) or set(labels) != {r["obs_sha256"] for r in rows}:
        raise ValueError("Answer keys do not match the observations")
    results = {}
    for name in receipt["failures"]:
        tracks = defaultdict(lambda: defaultdict(list))
        for row in rows:
            g = labels[row["obs_sha256"]]
            metrics = score(row["predictions"][name], g)
            tracks[g["track"]][g["unit"]].append((g, metrics))
        results[name] = {k: _track(v) for k, v in sorted(tracks.items())}
    return dict(verified=receipt, methods=results)
