"""Direct primal transport, with exact conservation and a dual cut on failure."""
from collections import defaultdict, deque
from functools import lru_cache

from .algebra import check

BITS = (0, 1)
LETTERS = (0, 1, 2)


def strict_subsets(supply, residual):
    """A tight nonempty proper row cut exists iff some row cannot reach another."""
    start = next(iter(supply))
    for reverse in (False, True):
        adjacency = defaultdict(list)
        for (u, v), cap in residual.items():
            if cap:
                a, b = (v, u) if reverse else (u, v)
                adjacency[a].append(b)
        seen, queue = {start}, [start]
        while queue:
            for v in adjacency[queue.pop()]:
                if v not in seen:
                    seen.add(v)
                    queue.append(v)
        check(supply.keys() <= seen, "tight row cut", reverse, set(supply)-seen)


def primal(supply, demand, limits, *, strict=False):
    """Start from zero and repair imbalances via shortest residual paths."""
    total = sum(supply.values())
    check(0 < total <= 1 and total == sum(demand.values()))
    check(not (supply.keys() & demand.keys()) and min(supply.values()) >= 0 and min(demand.values()) >= 0)
    graph = defaultdict(list)
    residual = {}
    for (u, v), capacity in limits.items():
        check(u != v and (v, u) not in limits and capacity >= 0)
        graph[u].append(v)
        graph[v].append(u)
        residual[u, v], residual[v, u] = capacity, 0
    deficit = demand.copy()
    for source, volume in supply.items():
        while volume:
            seen = {source: None}
            queue = deque([source])
            target = None
            while queue and target is None:
                u = queue.popleft()
                for v in graph[u]:
                    if v not in seen and residual[u, v]:
                        seen[v] = u
                        if deficit.get(v):
                            target = v
                            break
                        queue.append(v)
            if target is None:
                left = sum(supply.get(u, 0)-demand.get(u, 0) for u in seen)
                cut = sum(c for (u, v), c in limits.items() if u in seen and v not in seen)
                check(left > cut, "invalid separating cut")
                return None, (tuple(seen), left-cut)
            path, v = [], target
            while v != source:
                u = seen[v]
                path.append((u, v))
                v = u
            amount = min(volume, deficit[target], *(residual[edge] for edge in path))
            check(amount > 0)
            for u, v in path:
                residual[u, v] -= amount
                residual[v, u] += amount
            deficit[target] -= amount
            volume -= amount
    check(not any(deficit.values()))
    out = {}
    balance = defaultdict(int)
    for (u, v), cap in limits.items():
        mass = residual[v, u]
        check(mass >= 0 and mass + residual[u, v] == cap and residual[u, v] >= 0)
        if mass:
            out[u, v] = mass
            balance[u] += mass
            balance[v] -= mass
    for u in set(graph) | set(supply) | set(demand):
        check(balance[u] == supply.get(u, 0)-demand.get(u, 0))
    if strict:
        strict_subsets(supply, residual)
    return out, None


@lru_cache(None)
def routes(n, x, z, i, promote):
    """Select labelled indices now. Keep an actual index for the next slot."""
    signs = (x, z) + (1,)*i + (0,)*(n-i)
    helper = tuple(range(2, 2+n))
    choices = [((0,), 1)]
    for j in helper:
        if signs[j] != x:
            choices.append(((0, j), 1))
        if promote and x != z:
            choices.append(((0, 1), j))
    result = {}
    for sent, next_index in choices:
        check(next_index not in sent and 0 in sent)
        b = x if len(sent) == 1 else 2
        check(b != 2 or sum(signs[j] for j in sent) == 1)
        waiting = tuple(k for k in range(len(signs)) if k not in sent and k != next_index)
        check(all(k >= 2 for k in waiting))
        future = signs[next_index]
        blocked = all(signs[k] == future for k in waiting)
        result.setdefault((b, future, blocked), (sent, next_index, waiting))
    return result


def retained(n, kind):
    for x in BITS:
        for z in BITS:
            for i in range(n+1):
                if x == z == 0 and (kind == "low" or (kind == "high" and i == 0)):
                    continue
                yield x, z, i


@lru_cache(None)
def counts(n, kind):
    """Count distinct closed nonempty proper sets by brute-force row subsets."""
    records = [set(routes(n, *cell, True)) for cell in retained(n, kind)]
    all_labels = set.union(*records)
    unions = set()
    for m in range(1, 2**len(records)-1):
        labels = frozenset().union(*(r for j, r in enumerate(records) if m >> j & 1))
        if labels != all_labels:
            unions.add(labels)
    return len(unions), 2**len(records)-2, len(records)


def last_two(rows, n, h, target, promote, *, strict=None):
    """Route without pre-eliminating either extreme. Multiply all masses by h."""
    check(set(rows) == {(x, z, i) for x in BITS for z in BITS for i in range(n+1)})
    check(set(target) == {(b, z) for b in LETTERS for z in LETTERS})
    supply = {cell: mass*h for cell, mass in rows.items()}
    demand = {("out", b, z): t*h for (b, z), t in target.items()}
    # An accessible outlet accepts up to its demand, excess goes to a mixed pair.
    # A blocked state must first traverse the appropriate capacity gate.
    arcs = {}
    for cell in supply:
        for b, z, blocked in routes(n, *cell, promote):
            arcs[cell, ("gate" if blocked else "out", b, z)] = 1
    for b in LETTERS:
        for z in BITS:
            arcs[("gate", b, z), ("out", b, z)] = target[b, z]
            arcs[("out", b, z), ("out", b, 2)] = 1
    flow, cut = primal(supply, demand, arcs, strict=(strict == "normal"))
    if flow is None:
        return cut
    masses, forced = defaultdict(int), defaultdict(int)
    for (cell, dest), amount in flow.items():
        if cell not in supply:
            continue
        category, b, z = dest
        blocked = category == "gate"
        check((b, z, blocked) in routes(n, *cell, promote))
        masses[b, z] += amount
        if blocked:
            forced[b, z] += amount
    # Both possible future corners use this identical first dispatch table.
    # Split only the mass that actually has a partner available.
    for favored in BITS:
        realized = defaultdict(int)
        for b in LETTERS:
            for z in BITS:
                unavailable = forced[b, z]*(h if z == favored else 1-h)
                available = masses[b, z]-unavailable
                alone = demand["out", b, z]-unavailable
                check(0 <= alone <= available)
                realized[b, z] += unavailable+alone
                realized[b, 2] += available-alone
        check(all(realized[key] == demand[("out", *key)] for key in target))
    if strict in ("low", "high"):
        # A separate network for the original reduction, after the full check.
        active = set(retained(n, strict))
        remain = {k: v for k, v in supply.items() if k in active}
        fixed = sum(supply[k] for k in set(supply)-active)
        reduced = demand.copy()
        needed = reduced["out", 0, 0]
        check(needed == (fixed if strict == "low" else fixed*h))
        reduced["out", 0, 0] = 0
        reduced["out", 0, 2] -= fixed-needed
        check(reduced["out", 0, 2] > 0)
        smaller = {(u, v): c for (u, v), c in arcs.items() if u not in supply or u in active}
        smaller[("gate", 0, 0), ("out", 0, 0)] = 0
        _, cut = primal(remain, reduced, smaller, strict=True)
        check(cut is None, "invalid reduced circulation", cut)
    return None
