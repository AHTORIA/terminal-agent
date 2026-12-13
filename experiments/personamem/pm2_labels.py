"""Isolated scoring-side span alignments for PersonaMem-v2. Never import into a retrieval policy."""
from __future__ import annotations

import ast
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from pm2_data import _rows, iter_public, person_id, require


@dataclass(frozen=True)
class Alignment:
    actor: str                       # opaque 20-hex key, for clustering only
    kind: str                        # positive, withdraw, other, sensitive, unresolved
    category: str                    # original pref_type
    owner: str                       # original who
    changed: bool
    matches: tuple[tuple[int, ...], ...]  # user-message indices, zero-based

    @property
    def span(self):
        """Unique contiguous user-message alignment, or () when missing/ambiguous."""
        return self.matches[0] if len(self.matches) == 1 else ()

    @property
    def withdrawal(self):
        """Position of the final turn in a unique, self-update pair; never pass it to a policy."""
        if self.kind == "withdraw" and len(self.span) == 2:
            return self.span[-1]
        return None


def locate(history, snippet):
    require(bool(snippet), "No user turn in annotation")
    width = len(snippet)
    return tuple(tuple(range(i, i + width)) for i in range(len(history) - width + 1)
                 if history[i:i + width] == snippet)


def interpret(row):
    category = row["pref_type"]
    owner = row["who"]
    if category == "sensitive_info" or row["sensitive_info"] == "True":
        return "sensitive"
    if owner == "others":
        return "other"
    if owner != "self":
        return "unresolved"
    if category == "ask_to_forget":
        return "withdraw" if row["updated"] == "True" else "unresolved"
    if category in {"neutral_preferences", "stereotypical_pref", "anti_stereotypical_pref",
                    "therapy_background", "health_and_medical_conditions"}:
        return "positive"
    return "unresolved"


def labels(root, split="dev", *, unlock=False):
    """Return {anonymous question ID: Alignment}; no text, preferences, or answers leave this function."""
    root = Path(root)
    by_qid = {key: history for key, _, history in iter_public(root, split, unlock=unlock)}
    result = {}
    for key, row in _rows(root, split, unlock):
        turns = ast.literal_eval(row["related_conversation_snippet"])
        utterances = tuple(m["content"] for m in turns if m["role"] == "user")
        spans = locate(by_qid[key], utterances) if utterances else ()
        result[key] = Alignment(person_id(row["persona_id"])[:20], interpret(row), row["pref_type"],
                                row["who"], row["updated"] == "True", spans)
    require(result.keys() == by_qid.keys(), "Scoring keys differ from public probes")
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "holdout"), default="dev")
    parser.add_argument("--release-holdout", action="store_true")
    args = parser.parse_args()
    rows = labels(args.data, args.split, unlock=args.release_holdout)
    print("n", len(rows), "actors", len({v.actor for v in rows.values()}))
    print(sorted(Counter((v.kind, len(v.matches)) for v in rows.values()).items()))
    print("eligible withdrawal pairs", sum(v.withdrawal is not None for v in rows.values()))
