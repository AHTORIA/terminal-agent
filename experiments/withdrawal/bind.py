"""Retrieval-side policies. No labels, dataset IDs, answer fields or gold types."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
from math import log1p
import re

K = 5
WORDS = 96
TOKEN = re.compile("[a-z]+")
FILL = frozenset("""the a an is it in or of to for on at this that those these with would could should shall
can do have had been but not me my you your yours she her him his about and some any what when where how why
there them they their was are were from more also very really need want just something like please okay thanks
thank i'm it's i'd i've don't""".split())


def tokens(s):
    return tuple(TOKEN.findall(s.lower()))


def grams(seq, width):
    return set(zip(*(seq[i:] for i in range(width))))


def materialize(order, blocked=(), mode="bound"):
    """Read exactly five distinct sources, optionally with one prior context turn per seed."""
    out = []
    for i in order:
        if mode == "center" and i in blocked:
            continue
        window = (i, i - 1) if i else (i,)
        if mode == "whole" and any(j in blocked for j in window):
            continue
        for j in window:
            if j not in out and not (mode == "bound" and j in blocked):
                out.append(j)
                if len(out) == K:
                    return tuple(out)
    raise ValueError("Insufficient unblocked candidates")


def natural(order, words, mode):
    banned = set()
    if mode != "raw":
        for i, w in enumerate(words):
            if "forget" in w:
                banned.add(i)
                if mode in ("adjacent", "shift") and i:
                    banned.add(i - 1)
                if mode == "forward" and i + 1 < len(words):
                    banned.add(i + 1)
        if mode == "shift":
            banned = {(i + len(words) // 2) % len(words) for i in banned}
    out = tuple(i for i in order if i not in banned)[:K]
    if len(out) != K:
        raise ValueError("Natural candidate budget")
    return out


def shingles(word):
    text = "^" + word + "$"
    return {text[j:j + 3] for j in range(len(text) - 2)}


@dataclass(frozen=True)
class Request:
    drop: str
    keep: str = ""

    @classmethod
    def parse(cls, message):
        """Shared confirmed-command channel, not natural language intent parsing."""
        spec = json.loads(message)
        if not (isinstance(spec, dict) and set(spec) in ({"withdraw"}, {"misattributed", "mine"})
                and all(isinstance(x, str) and x for x in spec.values())):
            raise ValueError("Malformed confirmed user instruction")
        return (cls(spec["withdraw"]) if "withdraw" in spec
                else cls(spec["misattributed"], spec["mine"]))


class Index:
    def __init__(self, history):
        self.words = [tokens(msg) for msg in history]
        self.counts = [Counter(w) for w in self.words]
        self.chars = [set().union(*(shingles(w) for w in bag)) for bag in self.counts]
        self.avg = sum(map(len, self.words)) / len(history)
        df = Counter(w for bag in self.counts for w in bag)
        self.idf = {w: log1p((len(history) - f + .5) / (f + .5)) for w, f in df.items()}

    def strength(self, cue, candidates):
        pairs = {}
        seq = tokens(cue)
        terms = sorted(set(seq))
        total = sum(self.idf.get(w, 0) for w in terms) or 1
        chars = set().union(*(shingles(w) for w in terms))
        phrase = " " + " ".join(seq) + " "
        for i in candidates:
            count = self.counts[i]
            overlap = sum(w in count for w in terms) / (len(terms) or 1)
            penalty = 1.2 * (.25 + .75 * len(self.words[i]) / self.avg)
            bm25 = sum(self.idf[w] * count[w] * 2.2 / (count[w] + penalty)
                       for w in terms if w in count) / (2.2 * total)
            weighted = sum(self.idf[w] for w in terms if w in count) / total
            trigram = len(chars & self.chars[i]) / (len(chars) or 1)
            literal = int(len(seq) > 1 and phrase in (" " + " ".join(self.words[i]) + " "))
            pairs[i] = dict(overlap=overlap, bm25=bm25, idf=weighted, trigram=trigram,
                            hybrid=literal + (weighted + trigram + bm25) / 3)
        return pairs


def decide(index, order, message, methods):
    """Resolve cues only among the five displayed sources, then refill from an identical ranking."""
    slate = materialize(order)
    command = Request.parse(message)
    bad = index.strength(command.drop, slate)
    good = index.strength(command.keep, slate) if command.keep else None
    answers = {"raw": slate, "blanket": materialize(order, slate)}
    union = {i for i in slate if any(bad[i][k] >= max(bad[j][k] for j in slate) - 1e-10
                                     for k in methods)}
    if command.keep and command.keep == command.drop:
        union = set(slate)
    for m in methods:
        direct = sorted(slate, key=lambda i: -bad[i][m])[0]
        # Independent binding, even when two excerpts were supplied.
        pairs = [(bad[i][m] + (good[j][m] if good else 0), i, j)
                 for i in slate for j in slate if i != j]
        best = max(v for v, _, _ in pairs)
        maxima = list(dict.fromkeys(i for v, i, _ in pairs if best - v < 1e-10))
        joint = maxima[0]
        # With only two cues this assignment also has an O(K) solution.
        # Resolve a shared winner by giving it to the cue with the larger
        # first-vs-second gap. Ties use the earlier displayed drop candidate.
        greedy = direct
        if good:
            winner = max(slate, key=lambda i: good[i][m])
            if winner == direct:
                rest = [i for i in slate if i != direct]
                runner = max(rest, key=lambda i: bad[i][m])
                bad_gap = bad[direct][m] - bad[runner][m]
                keep_gap = good[winner][m] - max(good[j][m] for j in rest)
                if bad_gap < keep_gap - 1e-10 or (
                        abs(bad_gap - keep_gap) < 1e-10 and slate.index(runner) < slate.index(direct)):
                    greedy = runner
            greedy_value = bad[greedy][m] + max(good[j][m] for j in slate if j != greedy)
            if abs(best - greedy_value) > 1e-9:
                raise ValueError("Two-cue equivalence failed")
        # Selective withholding. Do not make destructive changes when several sources qualify.
        margin = max(slate, key=lambda i: bad[i][m] - (good[i][m] if good else 0))
        for routing in ("center", "whole", "bound"):
            answers[f"{m}/{routing}"] = materialize(order, (direct,), routing)
        answers[f"{m}/joint"] = materialize(order, (joint,))
        answers[f"{m}/greedy"] = materialize(order, (greedy,))
        answers[f"{m}/margin"] = materialize(order, (margin,))
        answers[f"{m}/tied"] = materialize(order, maxima)
        answers[f"{m}/conservative"] = materialize(order, set(maxima) | union)
    return answers
