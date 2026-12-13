"""Recompute synthetic development checks. No test or null execution path.

Run from this directory with Python 3.12: python -B development.py
The only output is deterministic JSON on stdout. There are no CLI options.
"""

import json
import sys
from collections import Counter, deque
from hashlib import sha256
from statistics import fmean

if __package__:
    from . import stream
else:
    import stream


_DEV = ("dev", "dev-null")
_METHODS = {"all": None, "last7": 7}
_UNIT = 60  # divisible by every admissible candidate count


class Tally:
    """A transparent diagnostic. Scores and declaration cutoffs are uncalibrated."""

    def __init__(self, width: int | None):
        self.history = deque(maxlen=width)

    def predict(self):
        # Each (direction, explicit assertion) is computed from completed days.
        result = []
        for c in range(2):
            v = sum(vote[c] for vote, _ in self.history)
            n = sum(mass[c] for _, mass in self.history)
            firm = n >= 4 * _UNIT and 2 * abs(v) >= n + 2 * _UNIT
            result.append((int(v > 0), firm))
        return tuple(result)

    def observe(self, moves, cues):
        vote, mass = [0, 0], [0, 0]
        for positive, sources, _ in cues:
            w = _UNIT // len(sources)
            for source in sources:
                c, a = moves[source]
                supports_one = a if positive else 1 - a
                vote[c] += w if supports_one else -w
                mass[c] += w
        self.history.append((tuple(vote), tuple(mass)))


def forecasts(days, width):
    model, outputs = Tally(width), []
    for day in range(len(days)):
        outputs.append(model.predict())
        moves, cues, _ = days[day]
        model.observe(moves, cues)
    return tuple(outputs)


def measures(days, predictions):
    labels = tuple(truth for _, _, truth in days)
    known = labels[0][0] is not None
    if any((v is not None) != known for truth in labels for v in truth):
        raise ValueError("mixed presence of truth inside a subject")
    if len(days) != len(predictions):
        raise ValueError("missing or extra forecast")

    claims = wins = wrong_claims = 0
    spans = []
    switches = []
    longest = [0, 0]
    run = [0, 0]
    changed = [None, None]
    for day, pair in enumerate(predictions):
        for c, (direction, firm) in enumerate(pair):
            claims += int(firm)
            if not firm:
                run[c] = 0
            elif day and predictions[day - 1][c][0] == direction:
                run[c] += 1
            else:
                run[c] = 1
            longest[c] = max(longest[c], run[c])
            if not known:
                continue
            target = labels[day][c]
            right = direction == target
            wins += int(right)
            wrong_claims += int(firm and not right)
            if day and labels[day - 1][c] != target:
                changed[c] = day
            age = None if changed[c] is None else day - changed[c]
            if age is not None and age < 7:
                switches.append(right)
            if day >= 14 and (age is None or age >= 14):
                spans.append(right and predictions[day - 14][c][0] == target)

    total = 2 * len(days)
    result = {
        "assertion_fraction": claims / total,
        "ever_asserted": int(claims > 0),
        "ever_same_direction_firm_7": int(max(longest) >= 7),
    }
    if known:
        result.update({
            "accuracy": wins / total,
            "wrong_assertion_fraction": wrong_claims / total,
            "both_endpoints_correct_14": fmean(spans) if spans else None,
            "first7_after_change": fmean(switches) if switches else None,
        })
    return result


def _counts(days):
    totals = Counter()
    for moves, cues, _ in days:
        totals.update(
            days=1, moves=len(moves), cues=len(cues),
            empty_days=int(not moves), active_silent_days=int(bool(moves) and not cues),
            positive=sum(p for p, _, _ in cues),
            ambiguous=sum(len(src) > 1 for _, src, _ in cues),
            hinted=sum(hint is not None for _, _, hint in cues),
            capped_or_exactly_eight=int(len(cues) == 8),
        )
    return totals


def _rollup(rows):
    counts = Counter()
    for row in rows:
        counts.update(row["counts"])
    models = {}
    for model in _METHODS:
        metrics = {}
        for name in rows[0][model]:
            valid = [r[model][name] for r in rows if r[model][name] is not None]
            metrics[name] = {"n": len(valid), "mean": fmean(valid) if valid else None}
        models[model] = metrics
    return {"people": len(rows), "counts": dict(counts), **models}


def evaluate(split):
    if split not in _DEV:
        raise ValueError("development only")
    raw, audit, rows = sha256(), sha256(), []
    for uid, code, days in stream.users(split):
        raw.update(_line((uid, code, days)))
        row = {"code": code, "counts": _counts(days)}
        for model, width in _METHODS.items():
            predictions = forecasts(days, width)
            audit.update(_line((uid, model, predictions)))
            row[model] = measures(days, predictions)
        rows.append(row)
    return {
        "rows_sha256": raw.hexdigest(),
        "forecasts_sha256": audit.hexdigest(),
        "overall": _rollup(rows),
        "by_scene": {
            code: _rollup([r for r in rows if r["code"] == code])
            for code in sorted({r["code"] for r in rows})
        },
    }


def _line(record):
    return (json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n").encode("ascii")


def report():
    return {split: evaluate(split) for split in _DEV}


if __name__ == "__main__":
    if len(sys.argv) != 1:
        raise SystemExit("No arguments supported. Runs dev and dev-null only.")
    output = json.dumps(report(), indent=2, sort_keys=True, allow_nan=False)
    sys.stdout.buffer.write((output + "\n").encode("ascii"))
