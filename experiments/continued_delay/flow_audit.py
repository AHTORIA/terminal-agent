"""Cross-check the tail certificate with direct integer maximum flows.

This verifier shares the witness decoding, supply and demand construction
with check_all.py. It does not use the reachability masks or the projected
capacity formula in check_all.cuts.
"""
from collections import deque
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_all as certificate


def saturates(graph, edges, wanted):
    """Dinic algorithm. Reverse edges are consecutive to forward edges."""
    cap = edges.copy()
    sink = len(graph)-1
    while wanted:
        level = [-1]*len(graph)
        level[0] = 0
        todo = deque([0])
        while todo:
            u = todo.popleft()
            for v, arc in graph[u]:
                if level[v] < 0 and cap[arc]:
                    level[v] = level[u]+1
                    todo.append(v)
        if level[sink] == -1:
            return False
        pos = [0]*len(graph)

        def send(u, amount):
            if u == sink:
                return amount
            while pos[u] < len(graph[u]):
                v, arc = graph[u][pos[u]]
                if level[v] == level[u]+1 and cap[arc]:
                    pushed = send(v, min(amount, cap[arc]))
                    if pushed:
                        cap[arc] -= pushed
                        cap[arc ^ 1] += pushed
                        return pushed
                pos[u] += 1
            return 0

        while wanted:
            sent = send(0, wanted)
            if not sent:
                break
            wanted -= sent
    return True


def routes(x, z, i, n):
    """Enumerate actual old-helper identities before the last day."""
    helpers = [0]*(n-i)+[1]*i
    yield x, z, all(t == z for t in helpers)
    for j, helper in enumerate(helpers):
        remaining = helpers[:j]+helpers[j+1:]
        if helper != x:
            yield 2, z, all(t == z for t in remaining)
        if x != z:
            yield 2, helper, all(t == helper for t in remaining)


def direct(inp, n, hlast, target, kind):
    stats = certificate.STATS
    dest = dict(target)
    if kind == "low":
        for i in range(n+1):
            del inp[0, 0, i]
        dest[0, 0] = certificate.ZERO
    if kind == "high":
        removed = inp.pop((0, 0, 0))
        dest[0, 2] = certificate.positive(dest[0, 2]+dest[0, 0]-removed)
        dest[0, 0] = certificate.ZERO
    certificate.constructed_equal(sum(inp.values()), sum(dest.values()))
    # Number nodes as source, cells, 6 hot gates, 6 letters, 3 wildcards, sink.
    first = 1+len(inp)
    sink = first+15
    graph = [[] for _ in range(sink+1)]
    bounds = []

    def edge(u, v, bound=certificate.UNIT):
        assert bound >= 0
        graph[u].append((v, len(bounds)))
        graph[v].append((u, len(bounds)+1))
        bounds.extend((bound, 0))

    reachable = set()
    for j, (cell, supply) in enumerate(inp.items(), 1):
        edge(0, j, supply.hi+1)
        options = set(routes(*cell, n))
        reachable.update(options)
        for b, z, hot in sorted(options):
            edge(j, first+2*b+z+(0 if hot else 6))
    for b in range(3):
        wildcard = first+12+b
        edge(wildcard, sink, dest[b, 2].lo)
        # Enough for the full cell set. Any cold letter takes the wildcard,
        # and each dedicated slot has at least its own mass in gate capacity.
        assert any((b, z, False) in reachable for z in (0, 1))
        for z in (0, 1):
            gate = first+2*b+z
            letter = gate+6
            if dest[b, z].hi:
                assert any((b, z, hot) in reachable for hot in (False, True))
            edge(gate, letter, (dest[b, z]/hlast).lo)
            edge(letter, sink, dest[b, z].lo)
            edge(letter, wildcard)

    # Every proper subset of cells omits at least one source. Proving a
    # flow for each omission suffices, with no enumeration of closed cuts.
    total = sum(bounds[arc] for _, arc in graph[0])
    for _, arc in graph[0]:
        saved = bounds[arc]
        bounds[arc] = 0
        assert saturates(graph, bounds, total-saved)
        bounds[arc] = saved
        stats["direct flows"] += 1


if __name__ == "__main__":
    assert saturates([[(1, 0)], [(0, 1)]], [7, 0], 7)
    assert not saturates([[(1, 0)], [(0, 1)]], [7, 0], 8)
    for delay in (2, 3, 4):
        certificate.check(delay, direct)
