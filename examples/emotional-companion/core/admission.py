"""Query-local choice between evidence and abstention, with an explicit version graph.

Only authorized, currently retained sources may enter this module. An expired claim may
identify the subject without ever becoming answer evidence. Permanently erased claims
must never be passed, even as negative examples.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Iterable, Sequence


@dataclass(frozen=True)
class Version:
    score: float
    born: int
    last_day: int | None = None


_HISTORICAL = re.compile(
    r"\b(?:originally|original|previous(?:ly)?|formerly|old|initially|initial|prior|before|used to"
    r"|in the past|earlier|back then|at first|history of|first time)\b|原先|原来|起初|最初|一开始|曾经|以往|之前|以前|原本|旧的|过去|当时|最早",
    re.I,
)


def historical_intent(question: str) -> bool:
    return bool(_HISTORICAL.search(question))


def components(n: int, links: Iterable[tuple[int, int]]) -> tuple[list[int], set[int]]:
    """Union only known revision edges. Edges point from the older version to its replacement."""
    parents, sizes = list(range(n)), [1] * n
    overridden = set()

    def find(i):
        while i != parents[i]:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for left, right in links:
        if not (0 <= left < n and 0 <= right < n) or left == right:
            raise ValueError("Malformed revision link")
        overridden.add(left)
        a, b = find(left), find(right)
        if a == b:
            continue
        if sizes[a] < sizes[b]:
            a, b = b, a
        parents[b] = a
        sizes[a] += sizes[b]
    return [find(i) for i in range(n)], overridden


def choose(versions: Sequence[Version], links: Iterable[tuple[int, int]], today: int,
           *, policy: str = "family", historical: bool = False) -> int | None:
    """Return a single offset or None. Never mix two histories or include unseen messages."""
    if policy not in {"family", "raw", "filter", "stop", "latest"}:
        raise ValueError("Unknown admission policy")
    if not versions:
        return None
    if any(not math.isfinite(v.score) or v.born > today for v in versions):
        raise ValueError("Nonfinite score or future source")
    groups, overridden = components(len(versions), links)
    leader = max(range(len(versions)), key=lambda i: versions[i].score)
    if policy == "raw":
        return leader
    # An explicit request for previous versions can release a superseded record for
    # historical evidence. It does not grant access to deleted records.
    allowed = {i for i, v in enumerate(versions)
               if i not in overridden and (v.last_day is None or v.last_day >= today)}
    if historical:
        old_groups = {groups[i] for i in overridden}
        allowed = set(overridden) | {i for i in allowed if groups[i] not in old_groups}
    if policy == "stop":
        return leader if leader in allowed else None
    if policy == "family":
        allowed = {i for i in allowed if groups[i] == groups[leader]}
    if not allowed:
        return None
    if policy == "latest":
        return max(allowed, key=lambda i: (versions[i].born, versions[i].score, -i))
    return max(allowed, key=lambda i: (versions[i].score, -i))
