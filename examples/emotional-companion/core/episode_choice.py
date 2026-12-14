"""Request-local search over already authorized user quotes, no assistant statements.

Forest edges encode a possible need for the other endpoint, not an asserted
fact. Rebuilding them after filtering prevents deleted vertices from serving
as either bridges or negative examples.
"""
from __future__ import annotations

import math
import re
import statistics
import unicodedata
from collections import Counter
from dataclasses import dataclass
from datetime import date
from fractions import Fraction

from .evidence_forest import Link, Witness, optimize

# Closed classes of discourse markers. No reader should use them as authority
# to disclose a personal fact or perform a memory operation.
_EXTENDS = re.compile(
    r"^(?:那|她|他|它|这[件种回个]|其[实中]|还没|后来|结果|接着|果然|我[也就又还]|但是|"
    r"可我|不过|最后|现在|今天[又才]|终于|仍然|然后|反倒|对了|所以|"
    r"下次|每当|要是|遇到|为此|跟你说|再有|刚才|关于|上次|以后再)"
    r"|(?:这|那)[个种件回时天次]|这[样一]|[他她它]们|这事|那事|的时候|到时候|再说起|这方面")
_CHANGE = re.compile(r"更正|改[成到为了口]|改主意|取消|纠正|搞错|说错|不再|原来|后来|变成|"
                     r"算了|作废|不是.{0,22}(?:而是|是)|最终|结果|终于|换[成到为]|其实|反悔|不去|没去")
_INTENT = re.compile(r"提醒我|记住|记下|宁愿|以后|下次|每次|如果|要是|希望你|请你|我想让|我需要|"
                     r"先听|倾听|听我|陪我|建议|安慰|别给|不要给|不想听|不需要|别问|不要问|别说")
_RETURN = re.compile(r"上回|说过|想起|还记得|后来|那个|那件|那时候|上次|我们聊|接着|之前|"
                     r"原来|从前|关于|当初|怎么样了|又|再[一次]|接下来|帮我回|以前|还是|提醒我")
_TOKEN = re.compile(r"[\u3400-\u9fff]+|[a-z0-9]+")
_MUNDANE = frozenset(("这个 那个 这件 那件 今天 刚才 昨天 明天 现在 下次 以前 上次 已经 "
                     "还是 因为 所以 我是 我也 我的 你的 我在 我想 我要 不想 刚刚 但是 然后 "
                     "如果 后来 给我 帮我 真的 有点 觉得 有些 时候 怎么 可以 自己 还没 一个 "
                     "什么 记得 说过 说的 事情 那天 之前 那种 时候 之后 以后 这次 那次 这是 "
                     "希望 再次 一下 这边 有一 其实 今天 这几 那几 那个 又想 的时").split())


@dataclass(frozen=True, slots=True)
class Quote:
    day: date
    text: str


@dataclass(frozen=True, slots=True)
class Search:
    selected: Witness
    values: tuple[int, ...]
    links: tuple[Link | None, ...]


def compact(text):
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


def tokens(text):
    out = set()
    for s in _TOKEN.findall(compact(text)):
        if s.isascii():
            if len(s) > 1:
                out.add(s)
        else:
            out.update(s[j:j+2] for j in range(len(s)-1))
    return out - _MUNDANE


def _overlap(a, b, frequency, size):
    common = a & b
    if not common:
        return 0.
    w = sum(min(1., math.log((size+3)/(frequency[t]+.5))/1.8) for t in common)
    return min(1., w ** .65 / 2.15)


@dataclass(frozen=True)
class Signals:
    similarity: tuple[float, ...]
    related: tuple[tuple[float, ...], ...]
    exact: tuple[float, ...]
    names: tuple[tuple[float, ...], ...]


def signals(history: list[Quote], request: str, encoder=None) -> Signals:
    texts = [row.text for row in history]
    terms = [tokens(t) for t in texts]
    q = tokens(request)
    frequency = Counter(x for s in terms for x in s)
    n = len(terms)
    exact = tuple(_overlap(t, q, frequency, n) for t in terms)
    names = tuple(tuple(_overlap(t, u, frequency, n) for u in terms[:i])
                  for i, t in enumerate(terms))
    if encoder is not None:
        sim, pair = encoder.similarity(texts, request)
        return Signals(tuple(sim), tuple(tuple(row[:i]) for i, row in enumerate(pair)), exact, names)
    return Signals(tuple(.45 + .24 * e for e in exact),
                   tuple(tuple(.45 + .25 * e for e in row) for row in names), exact, names)


def _build(history, request, features, *, disclosure=0):
    """One earlier candidate per quote. Compare proximity against explicit recurrence."""
    n = len(history)
    if not n:
        return [], []
    q, pair, words, lexical = (features.similarity, features.related, features.exact, features.names)
    base = statistics.median(q) if n >= 8 else .435
    hurdle = max(.545, min(.63, base + .126)) + (.014 if n >= 18 else 0.)
    follows = bool(_RETURN.search(request))
    cue = [_INTENT.search(row.text) is not None for row in history]
    values = []
    for i in range(n):
        value = (q[i] - hurdle) * 116 + words[i] * 28
        value += (2.5 if follows else 0) + (3 if cue[i] else 0)
        values.append(round(max(-14, value)) - disclosure)
    # The topical score of a possible dependent may be low by construction.
    # Record the relation before using salience, so the request cannot change
    # the historical order of parenthood.
    incoming = []
    for j, row in enumerate(history):
        text = compact(row.text)
        bridge = bool(_EXTENDS.search(text))
        change = bool(_CHANGE.search(text))
        elliptic = len(text.rstrip("?!。.")) <= 10
        candidates = []
        for i in range(j):
            elapsed = (row.day - history[i].day).days
            proximity = math.exp(-.8 * (j - i - 1) - max(0, elapsed - 1) / 6)
            strength = pair[j][i] + .24 * lexical[j][i]
            strength += proximity * (.07 + .07 * bridge + .045 * cue[j] + .05 * change)
            if i == j - 1:
                strength += .139 * bridge * math.exp(-max(0, elapsed - 15) / 16)
                strength += .122 * elliptic * proximity
            if strength >= .625 or (j == i + 1 and elapsed <= 1 and strength >= .525):
                candidates.append((strength, i))
        if not candidates:
            incoming.append(None)
            continue
        affinity, i = max(candidates)
        confidence = min(1., max(.1, (affinity - .50) / .27))
        if bridge or cue[j] or change:
            confidence = min(1., confidence + .17)
        incoming.append((i, confidence, change, bridge or elliptic, cue[j]))
    # Endpoint credit is paid only inside a component containing a plausible
    # query anchor. Two passes let a short explanation reach an indirect cue.
    active = [min(1., max(0., (v + 2) / 9)) for v in values]
    for _ in range(2):
        new = list(active)
        for j, entry in enumerate(incoming):
            if not entry:
                continue
            i, c, *_ = entry
            new[i] = max(new[i], active[j] * math.sqrt(c))
            new[j] = max(new[j], active[i] * c)
        active = new
    links = []
    for j, entry in enumerate(incoming):
        if not entry:
            links.append(None)
            continue
        i, c, change, bridge, intent = entry
        mass = max(active[i], active[j]) * c
        need_old = round(mass * (5 + 15 * bridge))
        need_new = round(mass * (4 + 12 * change + 9 * intent))
        joint = round(mass * (12 + 9 * (bridge or intent or change)))
        risk = round(joint * (.7 - .5 * c))
        links.append(Link(i, -need_new, -need_old, joint, risk))
    return values, links


def choose(history: list[Quote], request: str, *, encoder=None, limit=4, measurements=None,
           gamma=Fraction(1), variant="forest", disclosure=0) -> Search:
    if variant not in {"forest", "unary", "no_cost", "bonus_only", "no_bonus", "nominal"}:
        raise ValueError("Unknown evidence policy")
    features = signals(history, request, encoder) if measurements is None else measurements
    values, links = _build(history, request, features, disclosure=disclosure)
    if variant == "unary":
        links = [None] * len(links)
    elif variant == "no_cost":
        values = [v + 14 + disclosure for v in values]
    elif variant == "bonus_only":
        links = [Link(e.parent, 0, 0, e.both, e.uncertain) if e else None for e in links]
    elif variant == "no_bonus":
        links = [Link(e.parent, e.earlier_only, e.later_only, 0, 0) if e else None for e in links]
    elif variant == "nominal":
        gamma = 0
    return Search(optimize(values, links, limit, gamma=gamma), tuple(values), tuple(links))
