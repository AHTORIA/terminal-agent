"""Audit plus waiting. The only new couplings use four initial sources."""
from fractions import Fraction as F
from itertools import product
from math import prod
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from designs import relay
from waiting import Box, V, D, count, cut, parameters, positive


def early_slots(g, h, l):
    a, b = 10*prod(l[g-4:g+1]), 10*prod(h[g-4:g+1])
    fixed = {(0,):a, (2,):a}
    if g == 8:
        fixed.update({(0,1): b-a, (2,1): b-a, (1,): 1-2*b})
    else:
        assert g == 10
        c = Box.wrap(F(32,100))
        total = 1-2*a-c
        beta = [total-e for e in (b-a, F(13,100), b-a)]
        fixed.update({(1,):c, (0,1,2):total-sum(beta)})
        for i in range(3):
            fixed[tuple(j for j in range(3) if j != i)] = beta[i]
    slots = {}
    for s in (0,1,2):
        m = F(400 if s==1 else 199,1000)
        for choices,value in fixed.items():
            slots[0,s,choices] = m*value
    for s in (1,2):
        m = F(101,1000)
        slots[1,s,(0,)] = slots[1,s,(1,)] = Box.wrap(m*F(35,100))
        slots[1,s,D] = Box.wrap(m*F(30,100))
    for x in slots.values():
        positive(x)
    return slots


def early(k,g):
    h,l = parameters(k,g)
    slots = early_slots(g,h,l)
    hp = [Box.wrap(F(1,2)+(g-d)*V) for d in range(g)]
    assert all(hp[d].hi < h[d].lo for d in range(1,g))

    def reachable(source):
        s,t = source
        return {(e,j,z) for e,j,z in slots if 0 <= j-s <= e and t-(j-s) in z}

    checks = 0
    for bits in product(D,repeat=3):
        u = count(hp,(g-1,g-2),(0,bits[0]))
        w = count(hp,(g-3,g-4),bits[1:])
        rows = {(s,t):x*y for s,x in enumerate(u) for t,y in enumerate(w)}
        checks += cut(rows,slots,reachable)
    print("shorter initial round, strict cuts:", checks)


def chains():
    groups = {
        1: ((4,3,2,1),),
        2: ((5,3,1),(6,4,2)),
        3: ((8,4,1),(7,5,2),(6,3)),
        4: ((10,7,3),(9,8,4),(6,2),(5,1)),
    }
    tests = 0
    for k, paths in groups.items():
        for g in range(1,max(max(path) for path in paths)+2):
            used = []
            for path in paths:
                chain = tuple(d for d in path if d < g)
                if not chain:
                    continue
                assert chain[-1] <= k and all(d>k for d in chain[:-1])
                tests += relay(chain,V*g)
                used.extend(chain)
            assert sorted(used)==list(range(1,g))
    print("joint relay corner checks:", tests)


if __name__=="__main__":
    chains()
    early(2,8)
    early(3,10)
