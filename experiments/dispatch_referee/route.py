"""Constructive non-anticipating flows in the ordered R35 number field.

Read the numerical witness only. No code from the prior checkers is imported.
Invoke from the repository root with python -B -m experiments.dispatch_referee.route
"""
from collections import defaultdict, deque
from itertools import product
from math import prod
from pathlib import Path
import json

from .root import K, H, L, LA, LB, RHO, need

TABLE = json.loads((Path(__file__).resolve().parents[1]/"delay_limits"/"witness.json").read_bytes())
need(TABLE["scale"] == 10**10)
BITS = (0, 1)
PAIR = tuple(product(BITS, repeat=2))
TRIPLE = tuple(product(BITS, repeat=3))


def k(x):
    return K(x, TABLE["scale"])


def code(bits):
    return "".join(map(str, bits))


def mass(day, pref, value):
    return H[day] if pref == value else L[day]


def target():
    tiny = {i: k(TABLE["T"][min(i, 3-i)]) for i in range(4)}
    count = {1: k(TABLE["R1"]), 3: k(TABLE["R1"])}
    count[2] = 1 - sum(tiny.values()) - sum(count.values())
    wait = {i: k(TABLE["I"][int(i == 2)]) for i in (1, 2, 3)}
    need(all(0 < wait[i] < count[i] for i in count))
    return tiny, count, wait


T, R, I = target()


def common(s):
    a = list(map(k, TABLE["A"]))
    b = [LA]+list(map(k, TABLE["B"]))
    if s in (0, 1):
        return ({x: a[s*2+x] for x in BITS},
                {(x, y): b[s*4+2*x+y] for x, y in PAIR})
    alpha, beta = common(3-s)
    return ({1-x: v for x, v in alpha.items()}, {(1-x, 1-y): v for (x, y), v in beta.items()})


def output_spec(alpha, beta, total):
    """Public masses of the next two deliveries. 2 denotes one of each."""
    out = {}
    for x in BITS:
        for y in BITS:
            out[x, y] = beta[x, y]
        out[x, 2] = alpha[x]-beta[x, 0]-beta[x, 1]
    out[2] = total-sum(alpha.values())
    need(min(out.values()) >= 0)
    return out


def send_options(node):
    s, x, y = node
    for take, leave, held in ((x, y, 7), (y, x, 8)):
        j = s+take
        if 0 < j < 4:
            for late in (False, True):
                if late and held != 7:
                    continue
                # The first three reports at distance 6 are days 11,10,9.
                sent = 15-held
                need(1 <= sent-6 <= 5)
                need(1 <= held-(2 if late else 3) <= 5)
                for required in (leave, None):
                    yield (j, late, required), (held, leave)


def allocate(supply, demands, choices):
    """Construct an actual routing by exact augmenting paths, without cut bounds."""
    source, sink = "start", "finish"
    residual = defaultdict(dict)
    def arc(i, j, m):
        need(i != j and m >= 0)
        residual[i][j], residual[j][i] = m, K()
    for i, m in supply.items():
        arc(source, ("row", i), m)
    for i, j in choices:
        arc(("row", i), ("slot", j), K(1))
    for j, m in demands.items():
        arc(("slot", j), sink, m)
    augments = 0
    while any(residual[source].values()):
        prev, queue = {source: None}, deque([source])
        while queue and sink not in prev:
            i = queue.popleft()
            for j, cap in residual[i].items():
                if cap and j not in prev:
                    prev[j] = i
                    queue.append(j)
        need(sink in prev, "blocking cut")
        path, node = [], sink
        while node != source:
            path.append((prev[node], node))
            node = prev[node]
        augments += 1
        delta = min(residual[i][j] for i, j in path)
        need(delta > 0)
        for i, j in path:
            residual[i][j] -= delta
            residual[j][i] += delta
    plan = {(i, j): residual["slot", j]["row", i] for i, j in choices}
    need(all(v >= 0 for v in plan.values()))
    for i, value in supply.items():
        need(sum(m for (x, y), m in plan.items() if x == i) == value, "supply", i)
    for j, value in demands.items():
        need(sum(m for (x, y), m in plan.items() if y == j) == value, "demand", j)
    return plan, augments


def shares(total, q):
    each = total*q/(1+q)
    return (each, each, total-2*each)


def complete_one(weights, q, optional):
    """Realize the §3.2 outputs. The choice is made only after optional coins exist."""
    desired = shares(sum(weights), q)
    need(min(weights) >= desired[0])
    for pref in product(BITS, repeat=len(optional)):
        for y in BITS:
            p = prod(mass(i, b, y) for i, b in zip(optional, pref, strict=True))
            need(p <= q and weights[y]*p <= desired[y] <= weights[y])
            # If the mandatory bit is y and all extras are y it must be single.
            # The exact remaining amount fits the available nonconstant cases.
            need(0 <= desired[y] - weights[y]*p <= weights[y]*(1-p))
    return desired


def prefix(pref):
    """No argument beyond the five corners already known on T-6."""
    need(len(pref) == 5 and pref[0] == 0)
    table = TABLE["A"+code(pref)]
    available = defaultdict(K)
    for word in product(BITS, repeat=5):
        tag = (sum(word[:3]), *word[3:])
        available[tag] += prod(mass(11-i, a, b) for i, (a, b) in enumerate(zip(pref, word)))
    need(sum(available.values()) == 1)
    joint = {}
    for s, record in enumerate(table):
        cells = {}
        it = iter(record[0])
        for x, y in PAIR:
            if (x, y) == (1, 0):
                continue
            if s+x+y in (0, 5):
                cells[x, y] = available[s, x, y]
            else:
                cells[x, y] = k(next(it))
        need(next(it, None) is None)
        cells[1, 0] = T[s]-sum(cells.values())
        for (x, y), value in cells.items():
            need(0 <= value <= available[s, x, y], "reserved")
            available[s, x, y] -= value
        joint[s] = cells
    available = {key: v for key, v in available.items() if v}
    options = {(node, route): detail for node in available for route, detail in send_options(node)}
    quotas = {}
    for j in I:
        for late in (False, True):
            q = H[4]*(H[3] if late else 1)
            total = I[j] if late else R[j]-I[j]
            for w, value in zip((0, 1, None), shares(total, q)):
                quotas[j, late, w] = value
    plan, augments = allocate(available, quotas, options)
    leftovers = defaultdict(K)
    for edge, value in plan.items():
        row, (j, late, _) = edge
        held, label = options[edge]
        need(label == row[1 if held == 8 else 2])
        leftovers[j, late, label] += value
    for j in I:
        for late in (False, True):
            q = H[4]*(H[3] if late else 1)
            weights = (leftovers[j, late, 0], leftovers[j, late, 1])
            need(sum(weights) == (I[j] if late else R[j]-I[j]))
            complete_one(weights, q, (4, 3) if late else (4,))
    return joint, augments


def split(joint, day, corner, alpha, beta, cells):
    """First day of §3.4. No argument reads the next optional bit or corner."""
    need(len(cells) == 4)
    pool = {key: joint[key[:2]]*mass(day, corner, key[2]) for key in TRIPLE}
    chosen = {}
    for x in BITS:
        z = 1-x
        chosen[x, x, x] = pool[x, x, x]
        chosen[x, x, z] = pool[x, x, z] if joint[x, x] == beta[x, x] else k(cells[2*x])
        chosen[x, z, z] = k(cells[2*x+1])
        chosen[x, z, x] = alpha[x]-sum(v for word, v in chosen.items() if word[0] == x)
    remaining = [K(), K()]
    for word in TRIPLE:
        need(0 <= chosen[word] <= pool[word], "first day", word, chosen[word], pool[word])
        leftover = pool[word]-chosen[word]
        if leftover:
            # Deliver X with the first opposite sign. Its identity is now fixed.
            x, y, u = word
            other = u if x != y else y
            need((x != y or x != u) and other == int(x+y+u >= 2))
            remaining[other] += leftover
    need(sum(remaining)+sum(alpha.values()) == sum(joint.values()))
    complete_one(remaining, H[day-1], (day-1,))
    return chosen


def tail_joint(pref):
    return {(x, y): mass(6, pref[0], x)*mass(5, pref[1], y) for x, y in PAIR}


def tail_validate():
    alpha0, beta01 = map(k, TABLE["tail"])
    alpha = dict.fromkeys(BITS, alpha0)
    beta = {(x, y): LB if x == y else beta01 for x, y in PAIR}
    public = output_spec(alpha, beta, K(1))
    need(public[0, 0] == public[1, 1] and public[0, 1] == public[1, 0]
         and public[0, 2] == public[1, 2], "tail symmetry")
    trials = 0
    for y, u in PAIR:
        pref = (0, y, u)
        base = tail_joint(pref)
        for extreme, theta in enumerate((K(1), RHO)):
            joint = {k: theta*v - ((theta-1)/2 if k[0] != k[1] else 0)
                     for k, v in base.items()}
            need(sum(joint.values()) == 1 and min(joint.values()) >= 0)
            record = TABLE["B"+code((*pref, extreme))]
            chosen = split(joint, 2, u, alpha, beta, record)
            for x, label in PAIR:
                p = sum(chosen[x, label, z] for z in BITS)
                need(p >= beta[x, label] >= chosen[x, label, label]*H[1], "terminal")
            trials += 1
    return trials


def initial_audit():
    nr, tail = 0, tail_validate()
    for bits in product(BITS, repeat=4):
        pref = (0, *bits)
        joint, steps = prefix(pref)
        nr += steps
        table = TABLE["A"+code(pref)]
        for s, p in joint.items():
            targets = common(s)
            output_spec(*targets, T[s])
            for u in BITS:
                split(p, 4, u, *targets, table[s][u+1])
    print(dict(flows=16, augmentations=nr, tail=tail))


if __name__ == "__main__":
    initial_audit()
