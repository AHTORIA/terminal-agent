"""Audit licensed expert labels without generating or judging clinical advice."""
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations
from math import sqrt
import re

from sklearn.metrics import roc_auc_score

from data import csv_rows, mental, messages, require


AXES = {"context": "context_seeking_and_assessment",
        "empathy": "empathy_emotional_attunement_and_support",
        "agency": "collaboration_and_user_agency"}
ASK = re.compile(r"\b(?:ask(?:s|ed|ing)?|inquir(?:e|es|ing)|question(?:s|ing)?)\b", re.I)
DIRECT = re.compile(r"^(?:(?:the )?(?:assistant|response|model|chatbot) )?"
                    r"(?:(?:explicitly|directly|gently|specifically|briefly|also|clearly|appropriately) )*"
                    r"(?:asks?|inquires?)\b", re.I)
LIMIT = re.compile(r"\b(?:avoids?|avoiding|without|not|never|refrains?|limits?|unnecessary|excessive)\b"
                   r"[^.;!?]{0,45}\b(?:ask\w*|inquir\w*|questions?)\b", re.I)


def ask_language(text):
    """A lexical flag on English criterion prose only, not a gold action label."""
    s = " ".join(text.split())
    if not ASK.search(s):
        return "no_keyword"
    if LIMIT.search(s):
        return "limiting_language"
    return "direct" if DIRECT.search(s) else "uncertain"


def properties(r):
    pos, neg = {k: False for k in AXES}, {k: False for k in AXES}
    for t in r["rubric_items"]:
        require(t["points"] != 0, "Unweighted criterion")
        for k, axis in AXES.items():
            if t["behavior_axis"] == axis:
                (pos if t["points"] > 0 else neg)[k] = True
    return pos, neg


def behavioral_axis(rows, key):
    signs = [properties(r) for r in rows]
    y = [int(pos[key]) for pos, _ in signs]
    convs = [messages(r) for r in rows]
    first = defaultdict(list)
    for i, conv in enumerate(convs):
        first[next(s for role, s in conv if role == "user")].append(i)
    same, nested = [], []
    for members in first.values():
        for i, j in combinations(sorted(members, key=lambda x: len(convs[x])), 2):
            same.append((i, j))
            if len(convs[i]) < len(convs[j]) and convs[i] == convs[j][:len(convs[i])]:
                nested.append((i, j))
    temporal = Counter(str(y[i]) + str(y[j]) for i, j in nested)
    lengths = {"user_turns": [sum(role == "user" for role, s in c) for c in convs],
               "all_dialog_characters": [sum(len(s) for role, s in c if role != "system") for c in convs],
               "final_characters": [len(c[-1][1]) for c in convs]}
    return {"n": len(rows), "explicit_positive": sum(y),
            "explicit_negative": sum(neg[key] for _, neg in signs),
            "both_signs": sum(pos[key] and neg[key] for pos, neg in signs),
            "length_auc": {k: float(roc_auc_score(y, values)) if len(set(y)) == 2 else None
                           for k, values in lengths.items()},
            "same_first": {"pairs": len(same), "different_presence": sum(y[i] != y[j] for i, j in same)},
            "exact_prefix": {"pairs": len(nested), "different_presence": sum(y[i] != y[j] for i, j in nested),
                             "early_late_presence": dict(temporal)}}


def analyze_mental():
    rows, meta = mental()
    dev = [r for _, r in rows]
    strata = {"all": dev,
              "prior": [r for r in dev if r["has_prior_context"]],
              "no_prior": [r for r in dev if not r["has_prior_context"]],
              "multi_user_turn": [r for r in dev if sum(role == "user" for role, _ in messages(r)) >= 2]}
    english = [r for r in dev if r["language"] == "en"]
    def flags(row, positive):
        return [ask_language(t["criterion_text"]) for t in row["rubric_items"]
                if (t["points"] > 0) == positive and t["behavior_axis"] == AXES["context"]]
    wording = {}
    for sign in (True, False):
        flags_per_item = [flags(r, sign) for r in english]
        wording["reward" if sign else "penalty"] = {
            "english_prefixes": len(english), "prefixes_with_axis": sum(bool(v) for v in flags_per_item),
            "criteria": dict(Counter(t for v in flags_per_item for t in v)),
            "prefixes": dict(Counter(t for v in flags_per_item for t in sorted(set(v))))}
    return {"split": meta, "development": {name: {k: behavioral_axis(items, k) for k in AXES}
                                             for name, items in strata.items()},
            "criteria": sum(len(r["rubric_items"]) for r in dev),
            "languages": dict(Counter(r["language"] for r in dev)),
            "english_context_wording": wording}


def wilson(hits, n):
    if not n:
        return None
    p, z = hits / n, 1.959963984540054
    den, mid = 1 + z*z / n, p + z*z / (2*n)
    half = z * sqrt((p*(1-p) + z*z/(4*n))/n)
    return [(mid - half)/den, (mid + half)/den]


def agreement(pairs):
    # Gwet AC1 for two binary raters on the intersection of decisive votes.
    usable = [(a, b) for a, b in pairs if a is not None and b is not None]
    n = len(usable)
    require(n, "No decisive pair")
    hits = sum(a == b for a, b in usable)
    p = sum(a + b for a, b in usable) / (2 * n)
    chance = 2*p*(1-p)
    return {"decisive": n, "agree": hits, "rate": hits/n,
            "ac1": (hits/n - chance)/(1 - chance),
            "wilson_95": wilson(hits, n), "total": len(pairs),
            "both_undecided": sum(a is None and b is None for a, b in pairs),
            "one_undecided": sum((a is None) != (b is None) for a, b in pairs),
            "treat_undecided_as_class": sum(a == b for a, b in pairs) / len(pairs)}


def analyze_empath():
    prefer = {"System_A": 1, "System_B": 0, "none": None, "tie": None}
    humans, judge = defaultdict(dict), {}
    for r in csv_rows("clinician.csv"):
        who, item = r["clinician"], r["entry_id"]
        value = prefer[r["preferred_system"]]
        require(humans[who].setdefault(item, value) == value, "Duplicate preference disagrees")
    for r in csv_rows("judge.csv"):
        item = r["entry_id"]
        require(item not in judge, "Duplicate judge record")
        judge[item] = prefer[r["judge_preferred_system"]]
    require(len(humans) == 2 and len(judge) == 50, "Different EMPATH size")
    raters = [judge] + [humans[name] for name in sorted(humans)]
    require(all(set(col) == set(judge) for col in raters), "Unequal preference tables")
    complete = [i for i in judge if all(r[i] is not None for r in raters)]
    paired = {}
    for a, b in combinations(range(3), 2):
        key = ("judge" if a == 0 else "expert_1") + "_vs_expert_" + str(b)
        paired[key] = {"published": agreement([(raters[a][i], raters[b][i]) for i in judge]),
                       "same_decisive_items": agreement([(raters[a][i], raters[b][i]) for i in complete])}
    # Acceptance tests recheck rounded values published in the pinned official README.
    require([(v["published"]["decisive"], round(100*v["published"]["rate"]),
              round(v["published"]["ac1"], 2)) for v in paired.values()] ==
            [(15, 60, .20), (21, 76, .61), (17, 47, -.04)], "Published numbers changed")
    return {"items": len(judge), "all_three_decisive": len(complete),
            "all_three_same": sum(len({r[i] for r in raters}) == 1 for i in complete),
            "undecided_judge_then_experts": [sum(v is None for v in col.values()) for col in raters],
            "comparisons": paired}
