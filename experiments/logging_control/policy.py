"""Action imitation controls. No scorer, persistent state, I/O or model access."""
from __future__ import annotations

from collections import Counter, defaultdict
import math
import re
import sys
from typing import NamedTuple

ARMS = ("log_last", "log_majority", "log_bm25", "log_ctw", "log_pa", "log_pa_lag")
ACTION = re.compile(r"^\[action: ([a-z_]+)=([A-Za-z -]+)\]$", re.MULTILINE)
WORD = re.compile("[a-z]+")
STOP = frozenset("this that would could which should were with from your have just like what when then been want "
                 "about where how many before after take please need there these those them also more only into know "
                 "than done each while does some very already still right tell make user assistant".split())
DEPTH = 2
EPS = 1e-12


class Example(NamedTuple):
    opening: str
    action: str


def before_actions(view):
    """Return context before the first logged action and all successful visible choices.

    Freeze at the first action even when a later action concerns a different
    attribute. A later user turn could otherwise carry feedback on the first.
    """
    inputs, choices = [], []
    for row in view.messages:
        role, text = row["role"], row["content"]
        if role == "assistant":
            marks = ACTION.findall(text)
            if marks:
                choices.extend(marks)
            elif not choices and text.startswith("[environment event]"):
                inputs.append(text)
        elif role == "user" and not choices:
            inputs.append(text)
    return " ".join(inputs), tuple(choices)


def history(q, views):
    # Cutoff is a contract check only, never a feature or an index into a longer tape.
    if len(views) != q.cutoff:
        raise ValueError("Expected an already truncated prefix")
    if len(q.options) < 2 or len(set(q.options)) != len(q.options):
        raise ValueError("Invalid option set")
    out = []
    for view in views:
        text, marks = before_actions(view)
        for attribute, action in marks:
            if attribute == q.attribute:
                if action not in q.options:
                    raise ValueError("Historical choice outside menu")
                out.append(Example(text, action))
    return tuple(out)


def words(text):
    # Same tokenizer as the existing R14P lexical control, without its import-time I/O.
    return tuple(w for w in WORD.findall(text.lower()) if len(w) > 3 and w not in STOP)


def bm25(query, documents):
    docs = [Counter(words(doc)) for doc in documents]
    if not docs:
        return []
    lengths = [sum(row.values()) for row in docs]
    average = sum(lengths) / len(docs) or 1.0
    df = Counter(term for row in docs for term in row)
    terms = sorted(set(words(query)))
    idf = {w: math.log1p((len(docs) - df[w] + .5) / (df[w] + .5)) for w in terms}
    return [sum(idf[w] * 2.2 * d[w] / (d[w] + 1.2 * (.25 + .75 * n / average)) for w in terms)
            for d, n in zip(docs, lengths, strict=True)]


def _best(scores):
    high = max(scores.values())
    return min(label for label, value in scores.items() if high - value <= EPS)


def _log_kt(counts, m):
    """Integrated multinomial likelihood of an ordered sequence, prior 1/2."""
    return (math.lgamma(m / 2) - math.lgamma(sum(counts.values()) + m / 2)
            + math.fsum(math.lgamma(v + .5) - math.lgamma(.5) for v in counts.values()))


def _tree_log_mass(sequence, m):
    counts = defaultdict(Counter)
    for i, symbol in enumerate(sequence):
        path = ()
        counts[path][symbol] += 1
        for lag in range(1, DEPTH + 1):
            # Padding belongs to context only, never the predicted alphabet.
            path += (sequence[i-lag] if i >= lag else None,)
            counts[path][symbol] += 1
    children = defaultdict(list)
    for path in counts:
        if path:
            children[path[:-1]].append(path)

    def mass(path):
        stop = _log_kt(counts[path], m)
        if len(path) == DEPTH or not children[path]:
            return stop
        split = math.fsum(mass(branch) for branch in children[path])
        hi, lo = max(stop, split), min(stop, split)
        return hi + math.log1p(math.exp(lo-hi)) - math.log(2.)
    return mass(())


def ctw(sequence, options):
    """Exact posterior predictive for a fixed depth-two padded context tree."""
    sequence = tuple(sequence)
    if not set(sequence).issubset(options):
        raise ValueError("Action outside alphabet")
    base = _tree_log_mass(sequence, len(options))
    probabilities = {a: math.exp(_tree_log_mass(sequence + (a,), len(options)) - base) for a in options}
    if not math.isclose(sum(probabilities.values()), 1., rel_tol=1e-9, abs_tol=1e-9):
        raise ArithmeticError("Unnormalized context tree")
    return probabilities


def _vector(text, previous):
    freq = Counter(words(text))
    values = {term: math.log1p(n) for term, n in freq.items()}
    norm = math.sqrt(math.fsum(v*v for v in values.values())) or 1.
    x = {term: value / norm for term, value in values.items()}
    x["#bias"] = 1.
    if previous is not None:
        x["#prev:" + previous] = 1.
    return x


def _dot(w, x):
    return math.fsum(w.get(k, 0.) * v for k, v in x.items())


def passive_aggressive(rows, query, options, *, lag):
    """Multiclass PA-I, one pass per prefix, margin one and C=1."""
    weights = {a: {} for a in options}
    previous = None
    for text, label in rows:
        x = _vector(text, previous)
        rival = _best({k: _dot(w, x) for k, w in weights.items() if k != label})
        gap = _dot(weights[label], x) - _dot(weights[rival], x)
        if gap < 1:
            # The feature difference has two nonzero blocks, x and -x.
            tau = min(1., (1 - gap) / (2 * _dot(x, x)))
            for term, value in x.items():
                for action, sign in ((label, 1), (rival, -1)):
                    w = weights[action]
                    w[term] = w.get(term, 0.) + sign * tau * value
        if lag:
            previous = label
    x = _vector(query, previous)
    return {k: _dot(w, x) for k, w in weights.items()}


def _select(arm, q, rows):
    if arm not in ARMS:
        raise ValueError("Unknown logging control")
    options = tuple(sorted(q.options))
    if not rows:
        return options[0]
    sequence = tuple(row.action for row in rows)
    if arm == "log_last":
        return sequence[-1]
    if arm == "log_majority":
        counts = Counter(sequence)
        return max(reversed(sequence), key=counts.get)
    if arm == "log_bm25":
        scores = bm25(q.opening, [row.opening for row in rows])
        nearest = max(range(len(rows)), key=lambda j: (scores[j], j))
        return sequence[nearest]
    if arm == "log_ctw":
        return _best(ctw(sequence, options))
    return _best(passive_aggressive(rows, q.opening, options, lag=arm == "log_pa_lag"))


def decide(arm: str, q, views: tuple) -> str:
    """Direct setting. Views must already be compact and truncated before the probe."""
    return _select(arm, q, history(q, views))


def guide(arm: str, q, views: tuple) -> str:
    """Use the caller's existing R14P renderer. No implicit loading of replay or data."""
    rows = history(q, views)
    choice = _select(arm, q, rows)
    for module in ("interface", "procedure_replay.interface", "experiments.procedure_replay.interface"):
        obs = sys.modules.get(module)
        if obs is not None and hasattr(obs, "guide") and hasattr(obs, "MAX_GUIDE"):
            text = obs.guide({("any", q.attribute): choice} if rows else {})
            if not 0 < len(text) <= obs.MAX_GUIDE:
                raise ValueError("Guide outside common budget")
            return text
    raise RuntimeError("Load the shared procedure_replay interface before requesting a guide")
