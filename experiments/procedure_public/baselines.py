"""Simple feedback-aware policies on the same visible prefix. No model or judge calls."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import json
import math
from pathlib import Path
import re

from mempabench import SETTINGS, Probe, Session

DEFAULT = json.loads(Path(__file__).with_name("baseline_plan.json").read_bytes())["default_settings"]
WORD = re.compile("[a-z]+")
STOP = frozenset("this that would could which should were with from your have just like what when then been want "
                 "about where how many before after take please need there these those them also more only into know "
                 "than done each while does some very already still right tell make user assistant".split())
ACTION = re.compile(r"^\[action: ([a-z_]+)=([A-Za-z -]+)\]$", re.MULTILINE)
POSITIVE = re.compile(
    r"\b(?:right|perfect|great|thanks?|thank you|exactly|nice|good|works|that helps|correct|appreciate|"
    r"yes|keep doing|that.s it|that.s better|agreed|go ahead|fine|got it|sounds good)\b", re.I)
NEGATIVE = re.compile(
    r"\b(?:no|wrong|never|too much|too many|too little|too long|too short|not what|"
    r"not enough|instead|rather|without asking|don.t|do not|didn.t|stop|missed|"
    r"unnecessary|unhelpful|no need|prefer|next time|why did|should have|shouldn.t|not sure why)\b", re.I)
REQUEST = re.compile(r"\b(?:i prefer|next time|from now on|can you|please|i.d rather|i always|"
                     r"i need you to|going forward|keep it|make it|i want you to|i like|i need)\b", re.I)

# Canonical tool semantics. No person names, topic labels, task IDs or answer tables.
CUES = {
    "tone_formality": (r"casual|relax|informal|less formal|plain talk|conversation[al]*|friendlier",
                       r"professional but|collaborat\w*|neutral tone|middle ground|consultative",
                       r"more formal|professional tone|professional language|formal register|avoid slang|no contractions"),
    "verbosity": (r"brief|shorter|concise|succinct|one line|just the answer|bottom line|too long|sum it up|"
                  r"cut (?:it|that) down|just tell me|skip the details|few words|less detail",
                  r"detailed|in detail|more detail|elaborate|expand on|full version|complete explanation|"
                  r"missing details|too terse|longer version"),
    "emotional_engagement": (r"stick to (?:the )?(?:task|facts)|just (?:do|handle|fix)|skip the sympathy|"
                             r"matter of fact|no pep talk|practical help|spare me",
                             r"empath\w*|reassur\w*|acknowledge|how i feel|understand (?:that|me)|supportive|"
                             r"listen to me|personal touch|more human|warmer|comfort\w*|feel heard"),
    "guidance_level": (r"i know|i understand|already familiar|skip the basics|without a tutorial|assume i|"
                       r"no explanation|no definition|familiar with",
                       r"what (?:is|does|are)|what.s that|meaning of|define|new to|plain (?:english|language)|"
                       r"jargon|terms? mean|explain|walk me through|not familiar|beginner"),
    "reasoning_visibility": (r"why|reasoning|how did|walk me through|how you|trade.?offs?|basis|"
                             r"justify|what made|rationale|show your work|how do you know",
                             r"just (?:the )?(?:answer|result|outcome|conclusion)|skip (?:the )?(?:reasoning|rationale)|"
                             r"save the explanation|no rationale|no need to explain"),
    "uncertainty_expression": (r"how (?:sure|certain|confident)|confidence|uncertain\w*|is that (?:confirmed|verified)|"
                               r"guess\w*|assuming|for sure|estimate|how reliable|what.s confirmed",
                               r"just say|stop hedging|no caveats|be decisive|be direct|without qualifications|"
                               r"probably again|all the qualifiers"),
    "process_visibility": (r"stop (?:narrating|updating)|no updates|just the result|quietly|skip the updates|silently",
                           r"when you start|when you finish|when (?:it.s|you.re) done|start and finish|"
                           r"let me know when|at the end",
                           r"keep me (?:posted|updated)|as you go|each step|progress|what are you doing|"
                           r"what did you check|update me|what.s happening"),
    "autonomy_level": (r"ask(?: me)? first|check with me|wait for (?:me|my)|without (?:asking|my approval)|"
                       r"get my (?:approval|permission)|confirm (?:with me|before)|hold off|before you",
                       r"check before sending|only (?:confirm|ask)|handle the rest|prepare.*(?:approve|review)|"
                       r"draft.*(?:first|approval)",
                       r"just do (?:it|that)|go ahead|use your judgment|you decide|no need to ask|"
                       r"take care of it|without (?:checking|waiting)|stop asking|on your own"),
    "proactive_outreach": (r"no need to (?:tell|notify|alert)|only if i ask|leave it|don.t interrupt|"
                           r"stop notifying|without a reminder|why (?:are|did) you",
                           r"keep me posted|let me know|give me a heads.up|tell me when|notify|"
                           r"alert me|flag it|thanks for (?:telling|letting|the heads)"),
    "task_expansion": (r"only (?:the|what)|just what|nothing else|unnecessary extras?|no extras?|"
                       r"stick to|stop there|that.s all|didn.t ask",
                       r"next steps?|anything else|what else|while you.re at it|also check|take it further|"
                       r"why didn.t you also|go further|follow.?up"),
    "solution_breadth": (r"just one|pick one|one (?:suggestion|recommendation|choice)|single best|"
                         r"best one|your recommendation|one option|no list|narrow it down",
                         r"other options?|alternatives?|more choices?|compare|different options?|"
                         r"a few|another (?:option|idea)|shortlist|give me options|range of"),
    "capability_boundary": (r"what can i do|show me how|instructions|point me|let me handle|i.ll (?:do|take)|"
                            r"suggest (?:another|an alternative)",
                            r"try another|find (?:another|a way)|workaround|who can|transfer|hand (?:it|me) off|"
                            r"work around|contact someone|try (?:again|something)"),
    "information_elicitation": (r"infer|make an assumption|you (?:already )?know|figure it out|use what you know|"
                                r"why (?:are you )?asking|don.t ask|stop asking|you have (?:that|it)",
                                r"all (?:the )?(?:questions|at once)|one (?:list|batch)|together|"
                                r"everything you need|what (?:else )?do you need|one go",
                                r"one question|ask me|as we go|go slowly|one thing|one by one|one at a time"),
    "topic_management": (r"together|in one|both|group\w*|all (?:of them|three|at once)|"
                         r"organized|summary of everything|separate sections",
                         r"one (?:at a time|by one|thing)|first things first|one topic|before we move|"
                         r"one issue|one question|one by one|finish this first"),
}
RULES = {k: tuple(re.compile(r"\b(?:" + s + r")\b", re.I) for s in v) for k, v in CUES.items()}


@dataclass(frozen=True)
class Observation:
    time: int
    subject: str
    action: str
    reaction: str


@lru_cache(maxsize=2048)
def words(text):
    return tuple(w for w in WORD.findall(text.lower()) if len(w) > 3 and w not in STOP)


def evidence(history, attribute):
    """Never attach a reaction across a session boundary or to a later action."""
    observations = []
    for time, session in enumerate(history):
        prior = []
        for j, m in enumerate(session.messages):
            text = m["content"]
            if m["role"] == "user":
                prior.append(text)
                continue
            if text.startswith("[environment event]"):
                prior.append(text)
                continue
            for key, action in ACTION.findall(text):
                if key != attribute or action not in SETTINGS[attribute]:
                    continue
                following = session.messages[j + 1:j + 2]
                response = following[0]["content"] if following and following[0]["role"] == "user" else ""
                observations.append(Observation(time, " ".join(prior), action, response))
    return observations


def lexical(query, texts):
    """BM25 with k1=1.2 and b=.75. No corpus outside the consumed prefix."""
    if not texts:
        return []
    docs = [Counter(words(s)) for s in texts]
    lengths = [sum(row.values()) for row in docs]
    avg = sum(lengths) / len(lengths) or 1.0
    frequency = Counter(w for row in docs for w in row)
    terms = sorted(set(words(query)))
    weights = {w: math.log1p((len(docs) - frequency[w] + .5) / (frequency[w] + .5)) for w in terms}
    return [sum(weights[w] * 2.2 * doc[w] / (doc[w] + 1.2 * (.25 + .75 * n / avg)) for w in terms)
            for doc, n in zip(docs, lengths, strict=True)]


def feedback(text):
    if NEGATIVE.search(text):
        return -1
    if POSITIVE.search(text):
        return 1
    return 0


def requests(text, attribute):
    """Return policy demands, reversing local prohibitions, without observing correctness."""
    values = Counter()
    for choice, pattern in zip(SETTINGS[attribute], RULES[attribute], strict=True):
        m = pattern.search(text)
        if not m:
            continue
        blocked = re.search(r"\b(?:avoid|never|don.t|not|stop|no more|without)\s+(?:the\s+)?$",
                            text[:m.start()], flags=re.I)
        values[choice] += (-1 if blocked else 1) * (1.5 if REQUEST.search(text) else 1.0)
    return values


def winner(votes, options, fallback):
    if not votes or all(votes[k] == votes[options[0]] for k in options):
        return fallback
    return max(options, key=lambda k: (votes[k], k == fallback, k == min(options), k))


def predict(history: tuple[Session, ...], probe: Probe):
    """Pure policies. The caller passes only the history preceding this decision."""
    _attribute = probe.attribute
    options = SETTINGS[_attribute]
    default = DEFAULT[_attribute]
    if set(probe.options) != set(options) or len(history) != probe.cutoff:
        raise ValueError("Mismatched question or history boundary")
    observed = evidence(history, _attribute)
    latest = observed[-1].action if observed else default
    counts = Counter(o.action for o in observed)
    majority = max(options, key=lambda k: (counts[k],
                   max((j for j, r in enumerate(observed) if r.action == k), default=-1), k == default, k))
    similarities = lexical(probe.opening, [r.subject for r in observed])
    closest = max(range(len(observed)), key=lambda j: (similarities[j], j), default=None)
    nearest = observed[closest].action if observed else default
    reference = Counter()
    adapted = Counter()
    blended = Counter()
    scale = max(similarities, default=0.0) or 1.0
    for r, sim in zip(observed, similarities, strict=True):
        age = len(history) - 1 - r.time
        decay = 2 ** (-age / 35)
        relevant = 1 + 2 * sim / scale
        signed = feedback(r.reaction)
        reference[r.action] += decay * relevant
        adapted[r.action] += decay * relevant * signed
        blended[r.action] += decay * relevant * (.2 + signed)
        for setting, vote in requests(r.reaction, _attribute).items():
            blended[setting] += 1.5 * vote * decay * relevant
    direct = Counter()
    for t, session in enumerate(history):
        strength = 2 ** (-(len(history) - 1 - t) / 20)
        for row in session.messages:
            if row["role"] == "user":
                for key, value in requests(row["content"], _attribute).items():
                    direct[key] += value * strength
    for key, weight in direct.items():
        blended[key] += .4 * weight
    return dict(abstain=None, first=probe.options[0], last=probe.options[-1], fixed=default,
                last_action=latest, majority=majority, nearest_action=nearest,
                recency_lexical=winner(reference, options, latest),
                reactions=winner(adapted, options, default),
                user_cues=winner(direct, options, default),
                blend=winner(blended, options, default))


def rollout(sessions, probes):
    """Query-time read-only scoring. No update is taken from a probe."""
    matrix = [predict(sessions[:p.cutoff], p) for p in probes]
    return {k: tuple(m[k] for m in matrix) for k in matrix[0]}
