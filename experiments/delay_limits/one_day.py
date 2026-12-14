"""One extra day of follow-up. Exact checks of the three delivery rounds."""
from collections import defaultdict, Counter
from fractions import Fraction as F
from itertools import product
import json
from math import prod
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from waiting import Box, ONE, ZERO, D, count, cut, parameters, positive

DATA = json.loads(Path(__file__).with_name("one_day.json").read_text("ascii"))
C = Box.wrap(F(32, 100))
D_MAX = Box.wrap(F(45, 100))


def prefix(h, l):
    """T-5. All of 10,9,8 and at most one of 7,6."""
    a, b = 10*prod(l[6:11]), 10*prod(h[6:11])
    total = 1-2*a-C
    limits = (b-a, D_MAX-C, b-a)
    beta = [total-e for e in limits]
    base = {(0,): a, (2,): a, (1,): C, (0,1,2): total-sum(beta)}
    for j in range(3):
        base[tuple(i for i in range(3) if i != j)] = beta[j]
    for x in base.values():
        positive(x)
    slots = {}
    for j in range(4):
        mult = F(1,10) if j in (0,3) else F(28,100)
        for choices, value in base.items():
            slots[0,j,choices] = value*mult
    for j in range(1,4):
        mult = F(128 if j==2 else 56,1000)
        slots[1,j,(0,)] = slots[1,j,(1,)] = Box.wrap(mult*F(35,100))
        slots[1,j,D] = Box.wrap(mult*F(30,100))

    def options(row):
        s,t = row
        return {(e,j,z) for e,j,z in slots if 0 <= j-s <= e and t-(j-s) in z}

    checked = 0
    for p in product(D, repeat=4):
        m = count(h, (10,9,8), (0,)+p[:2])
        w = count(h, (7,6), p[2:])
        rows = {(s,t): x*y for s,x in enumerate(m) for t,y in enumerate(w)}
        dest = slots.copy()
        if not any(p):
            # T0*b goes to all the slots admitting 0 remaining positives.
            assert rows.pop((0,0)) == F(1,10)*b
            for k in list(dest):
                if k[0:2] == (0,0) and 0 in k[2]:
                    del dest[k]
        if sum(p[:2])==0 and p[2]==p[3]:
            t = 2*(1-p[2])
            assert rows.pop((3,t)) == dest.pop((0,3,(t,)))
        checked += cut(rows, dest, options)
    return checked, a, b


def vertices(a,b,r):
    if r == 1:
        t = Box.wrap(F(35,100))
        return [(t,1-t),(1-t,t)]
    # Intersect [a,b]^2 with 1-D_MAX <= p0+p2 <= 1-C.
    positive(1-D_MAX-2*a)
    positive(2*b+C-1)
    positive(1-a-b-C)
    positive(a+b+D_MAX-1)
    return [(b,C,1-b-C), (a,D_MAX,1-a-D_MAX),
            (1-b-C,C,b), (1-a-D_MAX,D_MAX,a),
            (a,1-a-b,b), (b,1-a-b,a)]


def units(raw):
    assert type(raw) is int and 0 < raw < DATA["scale"]
    return Box.wrap(F(raw,DATA["scale"]))


def transpose(key,r):
    e,j,n,q = key
    return e,r+e-j,n,n-q


def public(r,edge):
    """Common joint law of the T-2 and T batches, given the T-5 output."""
    raw = DATA[f"{r}:public"]
    symmetric = {tuple(map(int,k)): units(value) for k,value in raw.items()}
    exceptional = (0,0,2,0)
    if r == 2:
        symmetric[exceptional] = edge
    free = (3,2,0,0)
    assert free in symmetric
    multiplicity = {k: 1 if transpose(k,r)==k else 2 for k in symmetric}
    # Set one entry by normalization. Both copies always use the same value.
    symmetric[free] = (1-sum(multiplicity[k]*v for k,v in symmetric.items()
                             if k!=free))*F(1,multiplicity[free])
    result = defaultdict(dict)
    for k,value in symmetric.items():
        positive(value)
        assert k <= transpose(k,r)
        for e,j,n,q in {k,transpose(k,r)}:
            assert 0 <= e <= 3 and 0 <= j <= r+e
            assert 0 <= q <= n <= 5-e
            result[e,j][n,q] = value
    return result


def endpoints(key,r):
    s,t,u,c,k,take = key
    assert 0<=s<=r and 0<=t<=2 and u in D
    assert 0<=c<=2 and 0<=k<=c and 0<=t-k<=2-c and take in D
    return (s,t,u), (c+take,s+k+take*u)


def balance(weights,rows,totals,r):
    """Recompute a spanning tree of masses by exact leaf elimination."""
    labels = {**rows, **totals}
    # Row nodes are triples, output nodes are pairs, hence disjoint.
    assert len(labels)==len(rows)+len(totals)
    unused = set(labels)
    seed = min(rows)
    unused.remove(seed)
    tree, adjacency = set(), defaultdict(list)
    for key in sorted(weights):
        u,v = endpoints(key,r)
        assert u in rows and v in totals
        adjacency[u].append((v,key))
        adjacency[v].append((u,key))
    order = [seed]
    incoming = {}
    for u in order:
        for v,key in adjacency[u]:
            if v in unused:
                unused.remove(v)
                tree.add(key)
                incoming[v] = (u,key)
                order.append(v)
    assert not unused
    for key,value in weights.items():
        if key not in tree:
            u,v = endpoints(key,r)
            labels[u] -= value
            labels[v] -= value
    for v in reversed(order[1:]):
        u,key = incoming[v]
        weights[key] = labels[v]
        labels[u] -= labels[v]
    # The root also balances algebraically: rows come from probabilities
    # summing to one and one public coordinate was fixed by normalization.
    assert labels[seed].lo <= 0 <= labels[seed].hi
    for x in weights.values():
        positive(x)


def hall_final(e,rows,totals):
    """Check the strongest cut for each union of visible neighborhoods."""
    # For source (n,s,t), n mandatory with s positive and 5-e-n optional
    # with t positive. Every attainable visible count is a truthful choice.
    unit = 10**13
    keys = sorted(totals)
    cap = [int(totals[k].lo*unit) for k in keys]
    assert min(cap) > 0
    merged = Counter()
    for (n,s,t),mass in rows.items():
        assert 0 <= s <= n <= 2 and 0 <= t <= 5-e-n
        positive(mass)
        mask = sum(1<<i for i,(length,q) in enumerate(keys)
                   if 0<=q-s<=t and 0<=length-q-n+s<=5-e-n-t)
        assert mask
        merged[mask] += int(mass.hi*unit)+1
    masks = {0}
    for m in merged:
        masks.update([b|m for b in masks])
    masks.remove(0)
    masks.remove((1<<len(keys))-1)
    for m in masks:
        supply = sum(v for b,v in merged.items() if not (b & ~m))
        capacity = sum(c for i,c in enumerate(cap) if (m>>i)&1)
        assert supply < capacity, (m,supply,capacity)
    return len(masks)


def suffix(r,a,b,h,l):
    edge = a*l[5]*l[4]
    joint = public(r,edge)
    totals = {k:sum(part.values()) for k,part in joint.items()}
    checked = branches = 0
    for ix,p in enumerate(vertices(a,b,r)):
        for corners in product(D,repeat=2):
            # The first of 5,4,3 favors zero. Flip the entire subproblem
            # when it favors one. The omitted distributions are complements.
            p54 = count(h,(5,4),(0,corners[0]))
            p3 = count(h,(3,),corners[1:])
            rows = {(s,t,u): x*y*z for s,x in enumerate(p)
                    for t,y in enumerate(p54) for u,z in enumerate(p3)}
            raw = DATA[f"{r}:{ix}{corners[0]}{corners[1]}"]
            weights = {tuple(map(int,k)): units(v) for k,v in raw.items()}
            low = r==2 and p[-1]==a and corners[0]==0
            high = r==2 and p[0]==b and sum(corners)==0
            if low:
                # All four mandatory positives must contribute to the
                # same middle batch irrespective of the third helper.
                for u in D:
                    assert [key[3:] for key in weights if key[:3]==(2,2,u)] == [(0,0,0)]
            balance(weights,rows,totals,r)
            residual = defaultdict(lambda: defaultdict(lambda: ZERO))
            for key,w in weights.items():
                s,t,u,c,k,take = key
                o = endpoints(key,r)[1]
                residual[o][2-c,t-k,u*(1-take)] += w
            for bits in product(D,repeat=2):
                q = count(h,(2,1),bits)
                for (e,j),part in residual.items():
                    mass = defaultdict(lambda: ZERO)
                    for (n,s,t),w in part.items():
                        for z,prob in enumerate(q):
                            mass[n,s,t+z] += w*prob
                    targets = joint[e,j].copy()
                    if low and (e,j)==(0,2):
                        # P(remaining mandatory all ones) = a*l5*l4.
                        assert targets.pop((2,2)) == edge
                        for t in range(4):
                            del mass[2,2,t]
                    if high and (e,j)==(0,0) and sum(bits)==0:
                        # All zero is the only way to reach this source
                        # cell. No hidden extra delivery is possible.
                        assert [k[3:] for k in weights if k[:3]==(0,0,0)] == [(0,0,0)]
                        assert targets.pop((2,0)) == edge
                        # b*h5*h4*h3*h2*h1 = edge by the defining root.
                        del mass[2,0,0]
                    checked += hall_final(e,mass,targets)
                    branches += 1
    return checked,branches


if __name__ == "__main__":
    h,l = parameters(3,10)
    checks,a,b = prefix(h,l)
    print("first round strict cuts:",checks)
    for r in (1,2):
        checks,branches = suffix(r,a,b,h,l)
        print(f"r={r}, {checks} further strict cuts on {branches} branches")
