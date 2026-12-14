"""Enumerate physical assignments and reconstruct the common public distribution."""
from collections import Counter
from itertools import combinations, product
from math import comb, prod

from .algebra import check
from .prefix import GROUPS, BITS, TRIPLE, law, load, prefix, second

DATES = (7, 4, 2, 1, 0)


def selections(items):
    for size in range(len(items)+1):
        yield from combinations(items, size)


def last(due, helpers, stage):
    """Deliver the last two obligations, possibly promoting a real helper."""
    x, z = due
    extra = stage       # at H-(stage-1) the fresh source has age stage
    for j in (None, *helpers):
        first = (x,) if j is None else (x, j)
        left = (extra, *(t for t in helpers if t != j))
        for k in (None, *left):
            yield first, ((z,) if k is None else (z, k))
    for promoted in helpers:
        for k in (None, extra, *(t for t in helpers if t != promoted)):
            yield (x, z), ((promoted,) if k is None else (promoted, k))


def ending(due):
    if not due:
        yield (), (), ()
    elif len(due) == 1:
        for extra in ((), (3,), (4,)):
            yield due+extra, (), ()
    elif len(due) == 2:
        for a, b in last(due, (4, 3), 2):
            yield a, b, ()
    else:
        for extra in ((), (3,), (4,)):
            helpers = tuple(d for d in (4, 3, 2) if d not in extra)
            for a, b in last(due[1:], helpers, 1):
                yield (7,)+extra, a, b


def calendars():
    assignments = Counter()
    for early in selections((9, 8)):
        for sent in selections((7, 6, 5)):
            head = (12, 11, 10, *early)
            middle = tuple(d for d in (9, 8) if d not in early)+sent
            due = tuple(d for d in (7, 6, 5) if d not in sent)
            for tail in ending(due):
                batches = (head, middle, *tail)
                fired = [(d, c) for c, group in zip(DATES, batches, strict=True) for d in group]
                used = {d for d, _ in fired}
                check(set(range(5, 13)) <= used)
                fired.extend((d, d-5) for d in range(1, 5) if d not in used)
                check(sorted(d for d, _ in fired) == list(range(1, 13)))
                check(all(1 <= d-c <= 5 for d, c in fired))
                assignments[tuple(tuple(sorted(group)) for group in batches)] += 1
    check(sum(assignments.values()) == 476)
    check(Counter(assignments.values()) == {1: 412, 2: 32})
    print("labelled routes", sum(assignments.values()), "source assignments", len(assignments))
    return assignments


def letters(b):
    return (1, b) if b in BITS else (2, 1)


def support(assignments):
    # A signed realization exists for every independently chosen count within
    # a batch because the source sets are disjoint. Mixed pairs must be 01/10.
    available = set()
    for groups in assignments:
        ranges = [range(len(group)+1) if i < 2 or len(group) < 2 else (1,)
                  for i, group in enumerate(groups)]
        for positives in product(*ranges):
            available.add(tuple((len(group), t) for group, t in zip(groups, positives)))
    return available


def mirror(path):
    return tuple((length, length-j) for length, j in path)


def public(w, allowed):
    data = load(w)
    R, h, vertices, first = prefix(w, data["front"])
    q = h[4]*h[3]
    factor = 1+q
    law_by_class = {group: law(R, h, group, data[group], vertices[group]) for group in GROUPS}
    common = {}
    for (length, j), head in first.items():
        group = ("peak" if j in (0, 3) else "inner") if length == 3 else (
            "single" if length == 4 else "empty")
        targets, laws = law_by_class[group]
        for (e, t), total in targets.items():
            if e < 2:
                suffix = {word: mass*factor for word, mass in laws[e, t].items()}
            elif e == 2:
                suffix = {(0,): total*q, (1,): total*q, (2,): total*(1-q)}
            else:
                suffix = {(): total*factor}
            check(sum(suffix.values()) == total*factor)
            for word, mass in suffix.items():
                rest = ((5-length+e, t), *(letters(b) for b in word), *((0, 0),)*e)
                if group == "peak" and j == 3:
                    rest = mirror(rest)
                path = ((length, j), *rest)
                check(len(path) == 5 and path in allowed and path not in common)
                common[path] = head*mass
    check(sum(common.values()) == factor and min(common.values()) > 0)
    check(all(common[mirror(path)] == v for path, v in common.items()))
    # If every visible mandatory bit is zero, no optional bit can also appear.
    no_one = [(path, v) for path, v in common.items() if not any(j for _, j in path)]
    check(len(no_one) == 1 and sum(n for n, _ in no_one[0][0]) == 8)
    check(no_one[0][1] == factor*prod(h.values()))
    ordered = sum(prod(comb(n, j) for n, j in word) for word in common)
    check(len(common) == 792 and ordered == 8616)
    print(dict(wait=w, public_patterns=len(common), ordered_visible_sequences=ordered))
    if w == 4:
        targets, laws = law_by_class["peak"]
        available = second(R, h, vertices["peak"][0], TRIPLE[0], data["peak"]["f00"], targets)
        masses = available[1, 1]
        able = sum(v for (x, z), v in masses.items() if z)
        required = sum(v for (x, z), v in laws[1, 1].items() if z == 1)
        total = targets[1, 1]
        check(R(4497792289, 10**11) < able < R(4497792290, 10**11))
        check(required == R(7835555284, 10**11))
        check(required-able > total*R(1374, 10000))
        print(dict(available=able, needed=required, total=total, deficit=required-able))


if __name__ == "__main__":
    eligible = support(calendars())
    for follow_up in (2, 3, 4):
        public(follow_up, eligible)
