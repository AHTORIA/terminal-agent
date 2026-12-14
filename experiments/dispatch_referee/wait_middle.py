"""Independent constructive check of the one-day middle and late deliveries."""
from collections import defaultdict, deque
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from .wait_math import BITS, coins, environment, need, transport
from .wait_prefix import first, outcomes, vertices

SEED = Path(__file__).resolve().parents[1]/"delay_limits"/"one_day.json"
PIN = "a242f2f7b659fa8e732521daa4504211790b5bbac8bb281d9882d423fa15eff4"


def seeds(E):
    data = SEED.read_bytes().replace(b"\r\n", b"\n")
    need(sha256(data).hexdigest() == PIN)
    raw = json.loads(data)
    scale = raw.pop("scale")
    need(scale == 10**10 and len(raw) == 34)
    return {table: {tuple(map(int, k)): E(v, scale) for k, v in body.items()}
            for table, body in raw.items()}


def marginal(r, entries, exact):
    free = (3, 2, 0, 0)
    if r == 2:
        entries[0, 0, 2, 0] = exact
    def orbit(key):
        e, j, i, q = key
        return {key, (e, r+e-j, i, i-q)}
    cols = defaultdict(dict)
    for key, val in entries.items():
        if key == free:
            continue
        for e, j, i, q in orbit(key):
            need((i, q) not in cols[e, j] and val > 0)
            cols[e, j][i, q] = val
    slack = 1-sum(sum(part.values()) for part in cols.values())
    need(0 < slack < 1)
    for e, j, i, q in orbit(free):
        need((i, q) not in cols[e, j])
        cols[e, j][i, q] = slack/len(orbit(free))
    need(sum(sum(part.values()) for part in cols.values()) == 1)
    for (e, j), batch in cols.items():
        for (i, q), weight in batch.items():
            need(0 <= e <= 3 and 0 <= j <= r+e and 0 <= q <= i <= 5-e)
            need(cols[e, r+e-j][i, i-q] == weight)
    return cols


def complete(raw, rows, demand, alternative):
    """Use cut imbalances, not recursive leaf elimination.

    Start with the exact seed on every edge. Deleting a tree edge splits the
    spanning tree into two components. The signed imbalance on the component
    containing the row determines the additive correction to that edge.
    """
    row, col = {}, {}
    delta = {**rows, **{c: -x for c, x in demand.items()}}
    need(len(delta) == len(rows)+len(demand))
    neighbors = defaultdict(list)
    for edge in sorted(raw):
        s, t, u, c, j, b = edge
        need((c, j) in outcomes(0, 0, 2, t) and b in BITS)
        x, y = edge[:3], (c+b, s+j+b*u)
        need(x in rows and y in demand)
        row[edge], col[edge] = x, y
        neighbors[x].append((y, edge))
        neighbors[y].append((x, edge))
        delta[x] -= raw[edge]
        delta[y] += raw[edge]
    need(sum(delta.values()) == 0)
    root = max(demand) if alternative else min(rows)
    queue, seen = deque([root]), {root}
    tree = defaultdict(set)
    edges = []
    while queue:
        u = queue.popleft()
        for w, edge in neighbors[u][::-1] if alternative else neighbors[u]:
            if w not in seen:
                tree[u].add(w)
                tree[w].add(u)
                edges.append(edge)
                seen.add(w)
                queue.append(w)
    need(seen == set(delta) and len(edges) == len(delta)-1)
    result = raw.copy()
    for edge in edges:
        component, stack = set(), [row[edge]]
        while stack:
            u = stack.pop()
            if u not in component:
                component.add(u)
                stack.extend(tree[u]-{col[edge]})
        result[edge] += sum(delta[u] for u in component)
    need(min(result.values()) > 0)
    for u in rows:
        need(sum(result[edge] for v, edge in neighbors[u]) == rows[u])
    for u in demand:
        need(sum(result[edge] for v, edge in neighbors[u]) == demand[u])
    return result


def middle(r, vertex, known, raw, demand, alternative):
    """Use only the three already available preferences in this round."""
    a, b, c = known
    rows = defaultdict(int)
    for s, p in enumerate(vertex):
        for x, y, z in product(BITS, repeat=3):
            rows[s, x+y, z] += p*(a if x else 1-a)*(b if y else 1-b)*(c if z else 1-c)
    return complete(raw, rows, demand, alternative)


def remainder(r, plan, flipped):
    """Return actual residual counts after all delivered indices are removed."""
    result = defaultdict(lambda: defaultdict(int))
    for (s, t, u, c, j, b), mass in plan.items():
        if flipped:
            s, t, u, j = r-s, 2-t, 1-u, c-j
        need((c, j) in outcomes(0, 0, 2, t))
        e, q = c+b, s+j+b*u
        n, k = 2-c, 3-b
        need(n+k == 5-e and 0 <= t-j <= n)
        result[e, q][n, t-j, (1-b)*u] += mass
    return result


def finish(part, fresh, e, law):
    supply = defaultdict(int)
    for (n, s, t), mass in part.items():
        for z, prob in enumerate(fresh):
            supply[n, s, t+z] += mass*prob
    def allowed(key, out):
        n, s, t = key
        return out in outcomes(n, s, 5-e-n, t)
    transport(supply, law, allowed)


def test(alternative=False):
    E, h = environment(3)
    a, b = first(3, h, False)
    data = seeds(E)
    count = edges = batches = different = 0
    minimum = E(1)
    for r in (1, 2):
        joint = marginal(r, data.pop(f"{r}:public"), a*(1-h[5])*(1-h[4]))
        demand = {k: sum(part.values()) for k, part in joint.items()}
        for ix, v in enumerate(vertices(3, a, b, r)):
            for x, y in product(BITS, repeat=2):
                raw = data.pop(f"{r}:{ix}{x}{y}")
                known = 1-h[5], h[4] if x else 1-h[4], h[3] if y else 1-h[3]
                plan = middle(r, v, known, raw, demand, alternative)
                if alternative:
                    different += int(plan != middle(r, v, known, raw, demand, False))
                count += 1
                edges += len(plan)
                minimum = min(minimum, *plan.values())
                for flip in BITS:
                    residual = remainder(r, plan, flip)
                    need(set(residual) == set(joint))
                    for key, part in residual.items():
                        need(sum(part.values()) == demand[key] and min(part.values()) > 0)
                    # Only now have the final two preferences been specified.
                    for future in product(BITS, repeat=2):
                        fresh = coins(h, (2, 1), future)
                        for (e, j), part in residual.items():
                            finish(part, fresh, e, joint[e, j])
                            batches += 1
    need(not data and count == 32 and batches == 2816 and edges == 2740)
    need(minimum > E(499995, 10**10) and different == 32*int(alternative))
    print(dict(alternative=alternative, tables=count, edges=edges, smallest=minimum,
               different=different, last_rounds=batches))


if __name__ == "__main__":
    test()
    test(True)
