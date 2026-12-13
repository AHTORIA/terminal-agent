"""Negative controls in memory only. Run with python -B benchmarks/arc/check_validator.py."""

from copy import deepcopy

from verify_arc import ROOT, rows_from_bytes, validate_actor, verify


def must_reject(action, case):
    try:
        action()
    except ValueError:
        return
    raise AssertionError(f"Validator accepted {case}")


def main():
    verify()
    actor = rows_from_bytes((ROOT / "holdout.jsonl").read_bytes(), "holdout")[0]
    edits = [
        ("events", 0, {"quote": "x"}),
        ("events", 0, {"day": True}),
        ("events", 0, {"day": -1}),
        ("events", 1, {"day": actor["events"][0]["day"]}),
        ("events", 1, {"id": actor["events"][0]["id"]}),
        ("events", 1, {"key": "Bad-Key"}),
        ("events", 1, {"key": "k" * 97}),
        ("queries", 0, {"day": actor["events"][0]["day"]}),
        ("queries", 0, {"terms": ["unexpected_search_term"]}),
        ("queries", 0, {"forbidden": [actor["events"][-1]["id"]]}),
        ("queries", 0, {"gold": [actor["events"][-1]["id"]]}),
        ("queries", 0, {"gold": ["e00"]}),
        ("queries", 0, {"kind": "recall", "gold": []}),
        ("queries", 0, {"kind": "unknown", "gold": ["e01"]}),
        ("queries", 0, {"kind": "multihop", "gold": ["e01"], "forbidden": []}),
        ("queries", 0, {"gold": ["e01"], "forbidden": ["e01"]}),
        ("queries", 0, {"gold": ["e01", "e01"]}),
        ("queries", 1, {"text": actor["queries"][0]["text"]}),
    ]
    for num, (key, index, values) in enumerate(edits, 1):
        row = deepcopy(actor)
        row[key][index].update(values)
        must_reject(lambda: validate_actor(row, "h", set(), set()), f"edit {num}")
    must_reject(lambda: validate_actor(actor, "o", set(), set()), "wrong split")
    must_reject(lambda: validate_actor(actor, "h", {actor["actor"]}, set()), "duplicate actor")
    must_reject(lambda: rows_from_bytes(b'{"actor":1,"actor":2}\n', "h"), "duplicate member")
    must_reject(lambda: rows_from_bytes(b"{}\r\n", "h"), "CRLF drift")
    print(f"ARC v1 data verified, {len(edits) + 4} negative controls rejected.")


if __name__ == "__main__":
    main()
