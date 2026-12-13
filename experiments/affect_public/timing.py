"""Secondary descriptive checks on English MentalHealthBench rubric wording."""
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
from sklearn.metrics import roc_auc_score

from data import mental, messages, require
from rubrics import AXES, ask_language


def direct_count(r, positive=True):
    return sum(t["behavior_axis"] == AXES["context"] and (t["points"] > 0) == positive
               and ask_language(t["criterion_text"]) == "direct" for t in r["rubric_items"])


def visible_signals(conv):
    """Only past turns. The first system message is background, not a turn."""
    users = [s for role, s in conv if role == "user"]
    previous = [s for role, s in conv if role == "assistant"]
    last = users[-1]
    return {"user_turns": len(users), "last_user_chars": len(last),
            "last_user_questions": last.count("?") + last.count("？"),
            "previous_assistant_questions": sum(s.count("?") + s.count("？") for s in previous[-1:])}


def analyze():
    rows, _ = mental()
    english = [(b, r, messages(r)) for b, r in rows if r["language"] == "en"]
    counts = [direct_count(r) for _, r, _ in english]
    rewards = [int(count > 0) for count in counts]
    penalties = [int(direct_count(r, False) > 0) for _, r, _ in english]
    xs = [visible_signals(c) for _, _, c in english]
    by_start = defaultdict(list)
    for i, (_, _, c) in enumerate(english):
        by_start[next(s for role, s in c if role == "user")].append(i)
    nested = []
    for ids in by_start.values():
        for i, j in combinations(sorted(ids, key=lambda t: len(english[t][2])), 2):
            a, b = english[i][2], english[j][2]
            if len(a) < len(b) and a == b[:len(a)]:
                require(english[i][0] == english[j][0], "Nested prompts assigned to different groups")
                nested.append((i, j))
    transition = Counter(f"{rewards[i]}{rewards[j]}" for i, j in nested)
    unequal = [(i, j) for i, j in nested if rewards[i] != rewards[j]]
    blocks = sorted({english[i][0] for i, _ in unequal})
    indices = [blocks.index(english[i][0]) for i, _ in unequal]
    rng = np.random.default_rng(204022)
    result = {}
    if blocks:
        weights = rng.multinomial(len(blocks), [1 / len(blocks)] * len(blocks), 2000)[:, indices]
        for key in xs[0]:
            d = np.array([(xs[i][key] - xs[j][key]) * (rewards[i] - rewards[j]) for i, j in unequal])
            hits = (np.sign(d) + 1) / 2
            result[key] = {"all_auc": float(roc_auc_score(rewards, [x[key] for x in xs])),
                           "within_changed": float(np.mean(hits)), "matched_ties": int((d == 0).sum()),
                           "ci": np.quantile((weights @ hits) / weights.sum(axis=1), [.025, .975]).tolist()}
    return {"english_only": len(english), "direct_reward": sum(rewards),
            "two_or_more_reward_criteria": sum(n >= 2 for n in counts),
            "direct_penalty": sum(penalties), "both": sum(p * y for p, y in zip(penalties, rewards)),
            "nested_pairs": len(nested), "changed": len(unequal), "changed_blocks": len(blocks),
            "early_late_terms": dict(transition), "signals": result}
