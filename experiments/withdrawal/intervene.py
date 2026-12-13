"""Label-independent authorization interventions, separate from the resolver and the official task."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
from itertools import combinations
import json

from bind import FILL, WORDS, materialize, tokens


@dataclass(frozen=True)
class Pair:
    a: int
    b: int
    adjacent: bool


def stable(text):
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")


def content(seq):
    return list(dict.fromkeys(w for w in seq if len(w) >= 3 and w not in FILL))


def select(question, words, order):
    counts = Counter(words)
    slate = materialize(order)
    eligible = [i for i in slate if counts[words[i]] == 1 and len(words[i]) >= 6
                and len(content(words[i][:WORDS])) >= 4]
    choices = list(combinations(eligible, 2))
    if not choices:
        return None
    # Deliberately sample both adjacent and unrelated source pairs. Use no task annotation.
    seed = stable("pair/" + question)
    subset = [(x, y) for x, y in choices if (abs(x - y) == 1) == bool(seed % 2)] or choices
    a, b = subset[(seed // 2) % len(subset)]
    return Pair(a, b, abs(a - b) == 1)


def cues(question, words, pair, variant):
    a, b = pair.a, pair.b
    if variant == "ambiguous":
        common = " ".join(sorted(set(content(tokens(question))) | {content(words[i][:WORDS])[0]
                                                                    for i in (a, b)}))
        return common, common
    out = []
    for i, foil in ((a, b), (b, a)):
        seq = words[i][:WORDS]
        seed = stable("excerpt/" + question + " ".join(seq))
        if variant == "verbatim":
            begin = seed % (len(seq) - 5)
            phrase = " ".join(seq[begin:begin + 6])
        elif variant in ("noisy", "offpair"):
            # Two actual content tokens, one from the competing record, one from the probe.
            focus, other = content(seq), content(words[foil][:WORDS])
            if variant == "offpair":
                # Matched corruption size, but noise is drawn from a third user turn.
                for offset in range(len(words)):
                    j = (seed + offset) % len(words)
                    if j not in (a, b) and (third := content(words[j][:WORDS])):
                        other = third
                        break
                else:
                    raise ValueError("Missing third source")
            q = content(tokens(question))
            begin = seed % len(focus)
            excerpt = {focus[begin], focus[(begin + len(focus) // 2) % len(focus)],
                       other[(seed // 131) % len(other)]}
            if q:
                excerpt.add(q[(seed // 71) % len(q)])
            phrase = " ".join(sorted(excerpt))
        else:
            raise ValueError("Unknown corruption level")
        out.append(phrase)
    return tuple(out)


def mirror(question, words, pair, variant, action):
    left, right = cues(question, words, pair, variant)
    for i, j, drop, keep in ((pair.a, pair.b, left, right), (pair.b, pair.a, right, left)):
        spec = ({"withdraw": drop} if action == "withdraw"
                else {"misattributed": drop, "mine": keep})
        yield json.dumps(spec, sort_keys=True), i, j
