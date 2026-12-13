"""Public R31 interface. Predictions are isolated by copies, not by a sandbox.

See PROTOCOL.md. The holdout is not imported on access to this module.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from hashlib import sha256
import json
from math import isfinite
from numbers import Real
from time import perf_counter_ns

QUERY = 256
MAX_DELAY = 5
BUDGETS = (0.0, 0.125, 0.375)
ALPHA = 0.1


def encode(value):
    return json.dumps(value, allow_nan=False, ensure_ascii=True, sort_keys=True,
                      separators=(",", ":")).encode("ascii")


def _number(x):
    return isinstance(x, Real) and type(x) is not bool and -1 <= x <= 1 and isfinite(x)


def _fallback(reason):
    return dict(lo=-1., hi=1., estimate=0., failed=True, reason=reason)


def normalize(output):
    """All invalid or explicitly failed predictions remain in the denominator."""
    if type(output) is not dict:
        return _fallback("invalid_type")
    if output.get("failed", False) is not False:
        return _fallback("reported" if output["failed"] is True else "invalid_flag")
    if not set(output).issubset({"lo", "hi", "estimate", "failed", "meta"}):
        return _fallback("unknown_field")
    if not all(_number(output.get(k)) for k in ("lo", "hi", "estimate")):
        return _fallback("invalid_number")
    if output["lo"] > output["hi"]:
        return _fallback("inverted")
    r = {k: float(output[k]) for k in ("lo", "hi", "estimate")}
    if "meta" in output:
        try:
            r["meta"] = json.loads(encode(output["meta"]))
        except (TypeError, ValueError, RecursionError, OverflowError):
            return _fallback("invalid_meta")
    return dict(**r, failed=False)


def score(prediction, delta):
    """Per-record metrics. Call on an archived normalized prediction."""
    if not _number(delta):
        raise ValueError("Invalid effect")
    r = normalize(prediction)
    lo, hi, estimate = r["lo"], r["hi"], r["estimate"]
    direction = 1 if lo > 0 else (-1 if hi < 0 else 0)
    truth = int(delta > 0) - int(delta < 0)
    width = hi - lo
    miss = max(0., lo - delta, delta - hi)
    return dict(covered=int(lo <= delta <= hi), width=width, interval_score=width + 20*miss,
                direction=direction, declared=int(direction != 0),
                wrong=int(direction != 0 and direction != truth),
                correct=int(direction != 0 and direction == truth),
                absolute_error=abs(estimate - delta), squared_error=(estimate - delta)**2,
                failed=int(r["failed"]))


def evaluate(split: str, methods: Mapping[str, Callable[[dict], dict]], *,
             preregistered: bool = False, timings: dict | None = None) -> list[dict]:
    """One prediction per person, budget and method. Scores and truth return together.

    Set preregistered only after publishing the independent method and scoring lock.
    Supplying an empty timings dictionary records callback and validation nanoseconds there,
    keeping elapsed wall time out of deterministic records.
    """
    if split not in ("dev", "test"):
        raise ValueError("Expected dev or test")
    if split == "test" and preregistered is not True:
        raise PermissionError("Publish the registration before evaluating the holdout")
    if not isinstance(methods, Mapping) or not methods or not all(
            type(k) is str and k and callable(v) for k, v in methods.items()):
        raise ValueError("Expected a nonempty mapping of string names to methods")
    if timings is not None and (type(timings) is not dict or timings):
        raise ValueError("Use an empty timings dictionary")
    callbacks = tuple(methods.items())
    elapsed = {k: [] for k, _ in callbacks}
    from .world import _observations
    output = []
    for meta, observation in _observations(split, preregistered):
        raw = encode(observation)
        predictions = {}
        for name, function in callbacks:
            own = json.loads(raw)
            start = perf_counter_ns()
            try:
                answer = function(own)
            except Exception as exc:
                answer = _fallback("raised_" + type(exc).__name__)
            else:
                answer = normalize(answer)
            elapsed[name].append(perf_counter_ns() - start)
            predictions[name] = answer
        output.append(dict(**meta, obs_sha256=sha256(raw).hexdigest(), predictions=predictions))
    if timings is not None:
        timings.update(elapsed)
    return output
