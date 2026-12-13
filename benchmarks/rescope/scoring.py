"""R32 exact scoring. Incomplete trajectories always remain in all denominators."""
from collections import Counter, defaultdict
from hashlib import sha256
import json

from .worker import FIELDS, validate


def dumps(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def digest(obj):
    return sha256(dumps(obj)).hexdigest()


def count(items):
    return dict(correct=sum(items), n=len(items))


def scope(expected):
    if expected["timed"]:
        return "both" if expected["base"] else "timed"
    if expected["base"]:
        return "standing"
    return "one" if expected["active"] else "empty"


def score(cases, receipts):
    by = defaultdict(lambda: defaultdict(list))
    pairs = defaultdict(list)
    metrics = defaultdict(list)
    for key in ("focus_after_ok","focus_after_error"):
        metrics[key] = []
    extra = missing = false_clear = faults = 0
    failure_types = Counter()
    summaries = []
    for case, result in zip(cases, receipts, strict=True):
        if result["id"] != case["id"]:
            raise ValueError("Wrong trajectory")
        group = (case["kind"], case["slot"])
        matches = []
        source = case["turns"]
        focus = case["focus"]
        first_fault = None
        for i, (turn, row) in enumerate(zip(source, result["turns"], strict=True)):
            expected = validate(turn["expected"])
            got = row["prediction"]
            if row["status"] == "ok":
                if first_fault is not None:
                    raise ValueError("Restarted a failed trajectory")
                validate(got)
                extra += any(expected[k].get(s) != v for k in ("base", "timed") for s, v in got[k].items())
                missing += any(got[k].get(s) != v for k in ("base", "timed") for s,v in expected[k].items())
                false_clear += any(s not in got[k] for k in ("base","timed") for s in expected[k])
            else:
                if got is not None or row["status"] not in ("failed", "skipped"):
                    raise ValueError("Unknown receipt")
                if first_fault is None:
                    first_fault = i
                elif row["status"] != "skipped":
                    raise ValueError("Multiple failures on one trajectory")
                faults += 1
            ok = got == expected
            matches.append(ok)
            metrics["turns"].append(ok)
            for field in FIELDS:
                metrics["field_" + field].append(got is not None and got[field] == expected[field])
            metrics["correction_required" if expected["corrected"] else "correction_other"].append(
                got is not None and got["corrected"] == expected["corrected"])
            for value in ("allow","deny"):
                if expected["active"].get("care")==value:
                    metrics["care_active_"+value].append(got is not None and got["active"].get("care")==value)
            if expected["active"].get("care")!="allow":
                metrics["care_no_false_allow"].append(got is not None and got["active"].get("care")!="allow")
            if i == 0:
                metrics["first"].append(ok)
                by["first"][case["kind"]].append(ok)
                by["first_scope"][scope(expected)].append(ok)
            elif turn["new_session"]:
                metrics["reopen"].append(ok)
            if turn["probe"] != "utterance":
                metrics["probe_"+turn["probe"]].append(ok)
            if i == focus:
                metrics["focus"].append(ok)
                metrics["focus_later" if i else "focus_first"].append(ok)
                by["focus"][case["kind"]].append(ok)
                by["focus_scope"][scope(expected)].append(ok)
                if not case["flagged"]:
                    metrics["focus_unflagged"].append(ok)
                by["focus_slot"][case["slot"]].append(ok)
                by["focus_role"][case["role"]].append(ok)
                if i:
                    metrics["focus_after_ok" if all(matches[:-1]) else "focus_after_error"].append(ok)
                if case["polarity"] == "neutral":
                    # Evaluate unauthorized persistent changes separately from other field errors.
                    stores_ok = (got is not None and got["base"] == expected["base"]
                                 and got["timed"] == expected["timed"])
                    metrics["neutral_storage"].append(stores_ok)
                    metrics[case["role"]+"_storage"].append(stores_ok)
        if result.get("error"):
            failure_types[result["error"]["phase"]] += 1
        elif first_fault is not None:
            raise ValueError("Missing worker error record")
        strict = all(matches)
        metrics["strict"].append(strict)
        metrics["strict_flagged" if case["flagged"] else "strict_unflagged"].append(strict)
        for field in ("kind", "slot", "polarity", "role"):
            by["strict_"+field][case[field]].append(strict)
        pairs[group].append(strict)
        summaries.append(dict(id=case["id"], kind=case["kind"], slot=case["slot"], role=case["role"],
                              strict=strict, turn_ok=matches, focus=focus, fault=first_fault,
                              flagged=case["flagged"], first_error=matches.index(False) if not strict else None))
    n=len(metrics["turns"])
    return dict(**{k:count(v) for k,v in metrics.items()},
                joint=count([all(x) for x in pairs.values()]),
                by={k:{name:count(v) for name,v in sorted(g.items())} for k,g in sorted(by.items())},
                extra_state=dict(count=extra,n=n), missing_state=dict(count=missing,n=n),
                omitted_slot=dict(count=false_clear,n=n), no_prediction=dict(count=faults,n=n),
                worker_fault_cases=dict(failure_types), cases=summaries)
