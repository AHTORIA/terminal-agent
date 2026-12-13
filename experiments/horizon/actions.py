"""R11 action comparison. No split, row, actor, generator, gold or preference inputs."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import math
import re

from source import require
from projection import timestamp

import numpy as np

LIMIT = 6
READER = ("current", "recent", "bm25", "contrast")
TOKEN = re.compile(r"\w+(?:['’]\w+)?")
BULLET = re.compile(r"(?m)^\s*[-*•]\s+")
NUMBER = re.compile(r"(?m)^\s*\d+[.)]\s+")
POS = re.compile(r"\b(great|perfect|exactly|appreciate|helpful|thanks|love it|works for me|thank you|looks good)\b", re.I)
NEG = re.compile(r"\b(instead|wrong|not what|not quite|too (?:much|long|short|vague|formal)|"
                 r"no thanks|please don't|please don’t|doesn't help|doesn’t help|unhelpful|try again)\b", re.I)
SPEECH = tuple(set(s.split()) for s in (
    "i me my we us our", "you your yours", "could might may maybe perhaps probably possibly",
    "should need must try start do first let's please make use take set give",
    "understand sorry tough hard frustrating feeling sounds hurt imagine worried hear",
    "first second third next finally then after before step steps",
))


@dataclass(frozen=True)
class Unit:
    date: str
    age: float
    ask: str
    reply: str
    next_user: str

    def render(self):
        text = "Date: " + self.date + "\nUser: " + self.ask + "\nAssistant: " + self.reply
        if self.next_user:
            text += "\nUser: " + self.next_user
        return text


def history_slice(segments):
    """Chronological material strictly before the last segment, and the present task."""
    if not segments or not segments[-1]["turns"]:
        return (), "", "", dict(future=0, same=0, bad=0)
    current = segments[-1]
    now = timestamp(current["date"])
    queries = [u["content"].strip() for u in current["turns"] if u["role"] == "user"]
    trigger = "\n".join(x[-384:] for x in queries[-2:])
    text = "Date: " + current["date"] + "\n" + "\n".join(
        t["role"].title() + ": " + t["content"] for t in current["turns"])
    info = dict(future=0, same=0, bad=0)
    units = []
    if not now or not trigger or current["turns"][-1]["role"] != "user":
        return (), "", "", info
    for seg in segments[:-1]:
        stamp = timestamp(seg["date"])
        if not stamp or stamp >= now:
            info["bad" if not stamp else "same" if stamp == now else "future"] += 1
            continue
        turns = seg["turns"]
        for t in range(1, len(turns)):
            if turns[t]["role"] != "assistant" or turns[t-1]["role"] != "user":
                continue
            ask = turns[t-1]["content"].strip()[-240:]
            reply = turns[t]["content"].strip()[:360]
            after = turns[t+1] if t+1 < len(turns) else {}
            next_user = after["content"].strip()[:120] if after.get("role") == "user" else ""
            if ask and reply:
                units.append(Unit(stamp.isoformat(), (now-stamp).total_seconds()/86400, ask, reply, next_user))
    return tuple(sorted(units, key=lambda t: -t.age)), trigger, text[-1600:], info


@lru_cache(maxsize=6000)
def words(text):
    return Counter(TOKEN.findall(text.casefold()))


@lru_cache(maxsize=4000)
def profile(text):
    counts = words(text)
    n = max(1, counts.total())
    length = math.sqrt(sum(x*x for x in counts.values())) or 1.
    f = [min(1, len(text)/360), min(1, n/60), min(1, text.count("\n")/4),
         min(1, text.count("?")/2), min(1, text.count("!")/2),
         min(1, text.count(":")/3), bool(BULLET.search(text)), bool(NUMBER.search(text)),
         "**" in text, chr(96) in text, "http" in text, bool(re.search(r"\d", text)),
         min(1, n/(15*(1+text.count(".")+text.count("?")+text.count("!"))))]
    f.extend(min(1, 10*sum(counts[w] for w in group)/n) for group in SPEECH)
    return tuple(f), counts, length


def clear():
    profile.cache_clear()
    words.cache_clear()


def lexical(a, b):
    la, lb = a[1], b[1]
    if len(la) > len(lb):
        la, lb = lb, la
    return sum(n * lb.get(w, 0) for w, n in la.items()) / (a[2] * b[2])


def bm(query, texts):
    freq = words(query)
    n = len(texts)
    lengths = np.array([c.total() for c in texts], dtype=float)
    penalty = 1.2 * (.25 + .75 * lengths / max(1e-10, lengths.mean()))
    score = np.zeros(n)
    for token, times in freq.items():
        occurrences = np.fromiter((row.get(token, 0) for row in texts), dtype=float, count=n)
        df = int(np.count_nonzero(occurrences))
        if df:
            idf = math.log1p((n - df + .5) / (df + .5))
            score += times * idf * 2.2 * occurrences / (occurrences + penalty)
    return score / max(1e-10, score.max())


def feedback(text):
    return int(bool(POS.search(text))) - int(bool(NEG.search(text)))


def select(weights, days):
    """Select at most one unit on each of six dates. Equal scores prefer recent history."""
    best = {}
    for i, value in enumerate(weights):
        if days[i] not in best or weights[best[days[i]]] <= value:
            best[days[i]] = i
    return sorted(sorted(best.values(), key=lambda i: (-weights[i], -i))[:LIMIT])


def canonical(options):
    # The index matters only for indistinguishable copies of the very same text.
    return sorted(range(len(options)), key=lambda j: sha256(options[j].encode()).digest())


def decide(units, trigger, options):
    """Candidate order never enters the scorer. All returned indices point to visible choices."""
    permutation = canonical(options)
    candidates = [options[j] for j in permutation]
    actions = [profile(c) for c in candidates]
    lengths = np.array([len(x) for x in candidates])
    central = np.array([sum(lexical(a, b) for b in actions) for a in actions])
    alignment = np.array([lexical(a, profile(trigger)) for a in actions])
    choices = {}

    def choose(method, values):
        require(np.isfinite(values).all(), "Nonfinite action scores")
        choices[method] = permutation[int(np.argmax(values))]

    choose("longest", lengths)
    choose("shortest", -lengths)
    choose("central", central)
    choose("outlier", -central)
    choose("current", alignment)
    choose("anti_current", -alignment)
    require(units, "No prior action")
    age = np.asarray([r.age for r in units])
    require(np.all(age > 0), "Nonhistorical action")
    dates = [u.date[:10] for u in units]
    support = bm(trigger, [words(u.ask) for u in units])
    reply = [profile(u.reply) for u in units]
    lexical_sim = np.array([[lexical(x, y) for y in actions] for x in reply])
    style = np.array([u[0] for u in reply])
    targets = np.array([a[0] for a in actions])
    form_sim = 1 - np.mean(np.abs(style[:, None, :] - targets[None, :, :]), axis=-1)
    sims = .5 * lexical_sim + .5 * form_sim
    centered = sims - sims.mean(axis=1, keepdims=True)
    variation = sims.std(axis=1)
    follow = np.asarray([feedback(u.next_user) for u in units])
    coeff = np.where(follow == 0, .3, follow)
    relevance, informative, reaction = .1 + support, .03 + variation, 1 + np.abs(follow)
    base = relevance * informative * reaction
    decay = np.exp2(-age/30)
    plans = {
        "contrast": base * decay, "bm25": support, "recent": np.arange(len(units), dtype=float),
        "first": -np.arange(len(units), dtype=float), "no_age": base,
        "reverse_age": base * np.exp2(-(age.max()-age)/30),
        "no_spread": relevance * decay * reaction, "no_feedback": relevance * informative * decay,
        "short": base * np.exp2(-age/7), "long": base * np.exp2(-age/90),
        "max_match": sims.max(axis=1), "no_topic": informative * decay * reaction,
    }
    panels = {}
    for name, weights in plans.items():
        ix = select(weights, dates)
        panels[name] = ix
        # All rankers except signed/unsigned controls use the same action comparison.
        wt = np.ones(len(ix)) if name in ("recent", "first") else weights[ix].copy()
        if wt.sum() < 1e-12:
            wt[:] = 1
        signed = wt if name == "no_feedback" else wt * coeff[ix]
        score = signed @ centered[ix]
        choose(name, score)
        if name == "contrast":
            choose("contrast_equal", coeff[ix] @ centered[ix])
            choose("contrast_reverse", -score)
            choose("contrast_style", signed @ form_sim[ix])
            choose("contrast_lex", signed @ lexical_sim[ix])
            choose("positive_only", (wt * np.maximum(0, follow[ix])) @ centered[ix])
        if name in ("recent", "bm25"):
            choose(name + "_unsigned", wt @ centered[ix])
            choose(name + "_lex", wt @ lexical_sim[ix])
    choose("all_negative", -sims.mean(axis=0))
    choose("all_positive", sims.mean(axis=0))
    for name in ("bm25", "recent"):
        idx = panels[name]
        choose(name + "_contrast_weight", (plans["contrast"][idx] * coeff[idx]) @ centered[idx])
    idx = panels["contrast"]
    wt = support[idx]
    if wt.sum() < 1e-12:
        wt = np.ones(len(idx))
    choose("contrast_bm25_weight", (wt * coeff[idx]) @ centered[idx])
    volume = {k: sum(len(units[i].render()) for i in ix) for k, ix in panels.items()}
    require(len(set(map(len, panels.values()))) == 1, "Different action budgets")
    stats = dict(eligible=len(units), dates=len(set(dates)), selected=len(panels["contrast"]),
                 positive=int(np.sum(follow == 1)), negative=int(np.sum(follow == -1)),
                 missing_followup=sum(not u.next_user for u in units), characters=volume)
    return choices, panels, stats
