"""Offline decisions over plain positions. No case labels or IDs enter this module."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Inputs:
    logits: tuple[float, ...]
    births: tuple[int, ...]
    lasts: tuple[int | None, ...]
    today: int
    edges: tuple[tuple[int, int], ...]
    historical: bool


def validate(ok, reason):
    if not ok:
        raise ValueError(reason)


def graph(n, edges):
    """Independent breadth-first components, including every isolated vertex."""
    incoming = [set() for _ in range(n)]
    outgoing = [set() for _ in range(n)]
    for a, b in edges:
        validate(a != b and 0 <= a < n and 0 <= b < n, "Invalid edge")
        incoming[b].add(a)
        outgoing[a].add(b)
    parts = []
    left = set(range(n))
    while left:
        start = left.pop()
        frontier = [start]
        component = {start}
        for i in frontier:
            extra = (incoming[i] | outgoing[i]) & left
            frontier.extend(extra)
            left.difference_update(extra)
            component.update(extra)
        parts.append(component)
    return incoming, outgoing, parts


def lengths(n, incoming, outgoing):
    """Longest directed paths via a topological traversal. Refuse cyclic histories."""
    pending = [len(parents) for parents in incoming]
    frontier = [i for i in range(n) if pending[i] == 0]
    depth = [0] * n
    for i in frontier:
        for j in outgoing[i]:
            pending[j] -= 1
            depth[j] = max(depth[j], depth[i] + 1)
            if not pending[j]:
                frontier.append(j)
    validate(len(frontier) == n, "Cycle in directed revision graph")
    return depth


def decide(x, setting="default"):
    validate(setting in ("default", "current_only", "no_links", "no_expiry"), "Unknown intervention")
    n = len(x.logits)
    validate(n > 0 and len(x.births) == len(x.lasts) == n, "Degenerate input")
    validate(all(day <= x.today for day in x.births), "Future item")
    validate(all(math.isfinite(v) for v in x.logits), "Non-finite score")
    incoming, outgoing, parts = graph(n, () if setting == "no_links" else x.edges)
    historical = x.historical and setting != "current_only"
    depth = lengths(n, incoming, outgoing)
    incident = set().union(*(s for s in parts if len(s) > 1))
    old = {i for i, s in enumerate(outgoing) if s}
    expired = {i for i, last in enumerate(x.lasts)
               if setting != "no_expiry" and last is not None and last < x.today}
    order = sorted(range(n), key=lambda i: -x.logits[i])
    if historical:
        # Every non-singleton component has at least one outgoing edge.
        eligible = old | (set(order) - incident - expired)
    else:
        eligible = set(order) - old - expired
    head = order[0]
    group = next(component for component in parts if head in component)
    adjacent = incoming[head] | outgoing[head] | {head}
    step = incoming[head] if historical else outgoing[head]
    linked = eligible & incident

    def first(options):
        return next((i for i in order if i in options), None)

    def fallback(value, other):
        return other if value is None else value

    keep = head if head in eligible else None
    filtered = first(eligible)
    link = first(linked)
    expiry_gate = None if head in expired else filtered
    expired_alone = head in expired - incident
    decisions = dict(
        raw=head, filter=filtered, stop=keep, family=first(eligible & group),
        expiry_gate=expiry_gate, expiry_only=head if head not in expired else None,
        expiry_or_revision=None if expired_alone else filtered,
        one_hop=first(eligible & adjacent), first_replacement=fallback(keep, first(eligible & step)),
        top_two=first(eligible & set(order[:2])),
        linked_bucket=link if head in incident else keep, linked_only=link,
        link_first=link if incident else keep, prefer_link=fallback(link, keep),
        prefer_link_if_live=None if expired_alone else fallback(link, keep),
        prefer_top2=fallback(link, keep) if incident.intersection(order[:2]) else keep,
        prefer_top3=fallback(link, keep) if incident.intersection(order[:3]) else keep,
        link_or_gate=fallback(link, expiry_gate),
        metadata_only=max(linked, key=lambda i: (x.births[i], -i), default=None),
        unsafe_link_or_raw=fallback(link, head),
        unsafe_link_or_incident=None if expired_alone else fallback(link, head),
    )
    gap = x.logits[head] - x.logits[filtered] if filtered is not None else None
    for bound in (1, 2, 4):
        decisions[f"gap{bound}"] = filtered if gap is not None and gap <= bound else None
    for name, pred in decisions.items():
        if name not in {"raw", "expiry_only"} and not name.startswith("unsafe_"):
            validate(pred is None or pred in eligible, "An eligibility-preserving policy returned an invalid item")
    return decisions, dict(
        eligible=eligible, gap=gap, linked=linked, incident=incident, expired=expired,
        old=old, n_components=sum(len(s) > 1 for s in parts),
        max_component=max(map(len, parts)), depth=max(depth), n_candidates=n,
        tie=x.logits.count(x.logits[head]) > 1, head_incident=head in incident,
        ties_at_filter=(filtered is not None and sum(x.logits[i] == x.logits[filtered]
                                                    for i in eligible) > 1),
    )


def controls():
    """Artificial cases, constructed separately from the benchmark."""
    # A second topic has a more relevant active replacement. Collapsing all topics fails.
    two = Inputs((9., 1., 6., 8.), (0, 1, 0, 1), (None,) * 4, 2, ((0, 1), (2, 3)), False)
    d, audit = decide(two)
    validate(d["family"] == 1 and d["linked_bucket"] == d["filter"] == d["prefer_top3"] == 3
             and audit["n_components"] == 2, "Topic-mixing negative control")
    chain = Inputs((9., 3., 1.), (0, 1, 2), (None, None, 3), 3, ((0, 1), (1, 2)), False)
    d, audit = decide(chain)
    validate(d["family"] == 2 and d["one_hop"] is None and d["first_replacement"] is None
             and audit["depth"] == 2, "Depth and expiry boundary")
    past = Inputs((5., 8.), (0, 1), (1, None), 3, ((0, 1),), True)
    validate(decide(past)[0]["family"] == 0 and decide(past, "current_only")[0]["family"] == 1,
             "Historical release")
    stale = Inputs((7., 2.), (0, 1), (1, None), 2, (), False)
    d = decide(stale)[0]
    validate(d["family"] is None and d["stop"] is None and d["filter"] == 1
             and d["unsafe_link_or_raw"] == 0, "Expired unlinked fallback")
    tied = Inputs((7., 7.), (0, 1), (None, None), 2, (), False)
    validate(decide(tied)[0]["family"] == 0, "Tie must follow hash pool position")
    bad = [
        Inputs((1.,), (3,), (None,), 2, (), False),
        Inputs((1., 2.), (0, 1), (None, None), 2, ((0, 1), (1, 0)), False),
        Inputs((1.,), (0,), (None,), 2, ((0, 1),), False),
        Inputs((float("nan"),), (0,), (None,), 2, (), False),
    ]
    for record in bad:
        try:
            decide(record)
        except ValueError:
            continue
        raise AssertionError("Broken negative control")
    return {"synthetic": True, "decisions": 5, "expected_rejections": 4}
