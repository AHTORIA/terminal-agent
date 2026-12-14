"""Exact, offline R33 identifiability checks. No challenge data or model imports."""
from collections import Counter
from fractions import Fraction as Q
from itertools import product, permutations
import json
from math import factorial

HALF = Q(1, 2)
ONE = Q(1)
ZERO = Q(0)


def check(test):
    if not test:
        raise AssertionError("Rational witness failed")


def constants(low, high):
    # h=0 and l=0 both allow the always-silent law.
    r = low/high if high else ZERO
    b = (1-r)/2
    return r, b, b/(1+r)


def envelope(actions, verified, pairs, v, low, high, delay=5):
    """Greatest feasible amplitudes via repeated chain sweeps, not shortest-path code."""
    T = len(actions)
    r, b, s = constants(low, high)
    paired = set()
    for i,j in pairs:
        check(0<=i<j<T and j-i<delay and actions[i]!=actions[j])
        check(not {i,j}.intersection(paired|set(verified)))
        paired.update((i,j))
    z = [[HALF]*(T+1) for _ in range(2)]
    for t,a in enumerate(actions):
        if t in verified:
            z[a][t] = ZERO
        elif t<=T-delay and t not in paired:
            z[a][t] = s

    for _ in range(2*T+5):
        start = [p[:] for p in z]
        for p in z:
            for i in range(1,T+1):
                p[i] = min(p[i],p[i-1]+v)
            for i in range(T-1,-1,-1):
                p[i] = min(p[i],p[i+1]+v)
        for i,j in pairs:
            left, right = z[actions[i]], z[actions[j]]
            left[i] = min(left[i], b+r*right[j])
            right[j] = min(right[j], b+r*left[i])
        if z==start:
            return z
    raise AssertionError("No convergence")


def gap_floor(actions, verified, pairs, upper, v, low, high, signed=False, delay=5):
    """The least compatible band for a chosen observable law."""
    T = len(actions)
    r, b, s = constants(low,high)
    bottom = [[-HALF if signed else ZERO]*(T+1) for _ in range(2)]
    for t,a in enumerate(actions):
        if t in verified:
            bottom[a][t] = ZERO
        elif t<=T-delay and signed:
            bottom[a][t] = -s
    for i,j in pairs:
        p,q = actions[i],actions[j]
        m = max(s,upper[p][i],upper[q][j])
        d = (m-b)/r if r else -HALF
        bottom[p][i] = bottom[q][j] = (d if signed else max(ZERO,d))
    for arm in range(2):
        h = bottom[arm]
        for i in range(1,T+1):
            h[i] = max(h[i],h[i-1]-v)
        for i in range(T-1,-1,-1):
            h[i] = max(h[i],h[i+1]-v)
        check(all(x<=y for x,y in zip(h,upper[arm])))
    return bottom


def effect(z):
    return z[0][-1]+z[1][-1]


def source_law(u, success, failure, low, high):
    """Check both latent report probabilities, including probability-zero outcomes."""
    for p,x in ((u,success),(1-u,failure)):
        check(low*p<=x<=high*p)
        rate = x/p if p else low
        check(low<=rate<=high)
    return {0:failure,1:success,None:1-success-failure}


def small_law(actions, pairs, peak, path, orientation, low, high, delay=5):
    """Enumerate *ordered* visible tapes for a zero-audit design.

    Metadata per report is (arrival day, candidate tuple, sign). All hints are
    constant None. Different blocks arriving at the same time interleave uniformly.
    """
    T = len(actions)
    paired = {i for group in pairs for i in group}
    _,_,s = constants(low,high)
    blocks = list(pairs) + [(i,) for i in range(T-delay+1) if i not in paired]
    entries = []
    for group in blocks:
        day = 1+max(group)
        check(day<=T and all(1<=day-i<=delay for i in group))
        m = max([s]+[peak[actions[i]][i] for i in group])
        big, small = low*(HALF+m), high*(HALF-m)
        for i in group:
            arm = actions[i]
            sign = (2*arm-1)*orientation
            u = HALF+sign*path[arm][i]
            p,f = (big,small) if sign==1 else (small,big)
            row = source_law(u,p,f,low,high)
            entries.append([((day,group,y),prob) for y,prob in row.items() if prob])
    # Every non-participating open day is delayed by D and cannot affect this law.
    law = Counter()
    for realization in product(*entries):
        mass, buckets = ONE, {}
        for (day,candidates,y),p in realization:
            mass *= p
            if y is not None:
                buckets.setdefault(day,[]).append((day,candidates,y))
        order = []
        for d in sorted(buckets):
            block = buckets[d]
            mass /= factorial(len(block))
            order.append(permutations(block))
        for perm in product(*order):
            tape = tuple(r for block in perm for r in block)
            law[tape] += mass
    check(sum(law.values())==1)
    return law


def matchings(actions, delay=5, closed_only=False):
    T = len(actions)
    right = T-delay if closed_only else T-1
    edges = [(i,j) for i in range(T-delay+1)
             for j in range(i+1,min(right+1,i+delay)) if actions[i]!=actions[j]]
    def visit(index, taken, pairs):
        yield tuple(pairs)
        for m in range(index,len(edges)):
            i,j = edges[m]
            if i not in taken and j not in taken:
                yield from visit(m+1,taken|{i,j},pairs+[(i,j)])
    yield from visit(0,set(),[])


def aperture():
    """An actual 256-day design where allowing early arrivals strictly helps."""
    actions = [0]*249+[1,0,0,1,1,1,1]
    v = Q(1,32)
    def bound(p):
        return effect(envelope(actions,(),p,v,ONE,ONE))
    closed = [(bound(p),p) for p in matchings(actions,closed_only=True)]
    current = [(bound(p),p) for p in matchings(actions)]
    witness = ((249,250),(251,252))
    check(bound(())==12*v and max(closed)[0]==14*v and bound(witness)==15*v)
    check(max(current)[0]>=16*v)
    tail = actions[248:]
    pairs = ((1,2),(3,4))
    peak = envelope(tail,(),pairs,v,ONE,ONE)
    check(effect(peak)==bound(witness))
    laws = [small_law(tail,pairs,peak,peak,s,ONE,ONE) for s in (-1,1)]
    check(laws[0]==laws[1] and len(laws[0])==32)
    return dict(singletons=str(bound(())),closed=str(max(closed)[0]),
                extended=str(max(current)[0]),best=max(current)[1],
                matchings=[len(closed),len(current)],witness=str(bound(witness)),
                ordered_tapes=len(laws[0]))


def separated():
    """The endpoints coincide in law but the midpoint cannot join their law."""
    actions = [0,1,0,1,0,1]
    pairs = ((0,1),)
    maxpath = envelope(actions,(),pairs,ZERO,ONE,ONE)
    null = [[ZERO]*7 for _ in range(2)]
    mirrors = [small_law(actions,pairs,maxpath,maxpath,k,ONE,ONE) for k in (-1,1)]
    centre = small_law(actions,pairs,null,null,1,ONE,ONE)
    check(effect(maxpath)==1 and mirrors[0]==mirrors[1] and centre!=mirrors[0])
    check(sorted(mirrors[0].values())==[HALF,HALF] and len(centre)==4)
    return dict(endpoint_tapes=len(mirrors[0]),middle_tapes=len(centre))


def product_checks():
    """Two categorical sources recovered up to exchange, including constant factors."""
    laws = [(Q(a,4),Q(b,4)) for a in range(5) for b in range(5-a)]
    seen = {}
    for x,y in product(laws,repeat=2):
        def poly(a):
            return (1-sum(a),*a)
        table = Counter()
        for (i,p),(j,q) in product(enumerate(poly(x)),enumerate(poly(y))):
            table[tuple(sorted((i,j)))] += p*q
        signature = tuple(sorted(table.items()))
        pair = tuple(sorted((x,y)))
        check(seen.setdefault(signature,pair)==pair)
    check(len(seen)==len(laws)*(len(laws)+1)//2)
    return len(seen)


def exchange_checks():
    values = [Q(i,8) for i in range(9)]
    bounds = [(ZERO,ZERO),(ZERO,ONE),(Q(1,4),Q(3,4)),(Q(1,2),Q(7,8)),(ONE,ONE)]
    count = 0
    for l,h in bounds:
        r,b,s = constants(l,h)
        def overlap(x,y):
            return (l*max(x,y)<=h*min(x,y) and l*max(1-x,1-y)<=h*min(1-x,1-y))
        for x,y in product(values[:5],repeat=2):
            check(overlap(HALF+x,HALF+y)==(x<=b+r*y and y<=b+r*x))
            check(overlap(HALF+x,HALF-x)==(x<=s))
        coupled = [(x,y) for x,y in product(values,repeat=2) if overlap(x,y)]
        for (ip,jm),(im,jp) in product(coupled,repeat=2):
            di,dj = abs(ip-im)/2,abs(jp-jm)/2
            check(di<=b+r*dj and dj<=b+r*di)
            count += 1
    return count


def feasible_segments(actions,pairs,peak,v,low,high,delay=5):
    """Exact endpoint image under the canonical law, by orientation enumeration on tiny blocks."""
    r,b,s = constants(low,high)
    T = len(actions)
    parts = []
    for orient in product((-1,1),repeat=len(pairs)):
        restrict = {a:[(T,-HALF,HALF)] for a in (0,1)}
        assigned = set()
        for (i,j),sign in zip(pairs,orient):
            m = max(s,peak[actions[i]][i],peak[actions[j]][j])
            d = (m-b)/r if r else -HALF
            for k in (i,j):
                restrict[actions[k]].append((k,d,m) if sign==1 else (k,-m,-d))
                assigned.add(k)
        for i in range(T-delay+1):
            if i not in assigned:
                restrict[actions[i]].append((i,-s,s))
        lo = hi = ZERO
        for arm in (0,1):
            bounds = restrict[arm]
            if any(x>y+abs(i-j)*v for i,x,_ in bounds for j,_,y in bounds):
                break
            lo += max(x-(T-i)*v for i,x,_ in bounds)
            hi += min(y+(T-i)*v for i,_,y in bounds)
        else:
            check(lo<=hi)
            parts.append((lo,hi))
    merged = []
    for lo,hi in sorted(parts):
        if merged and lo<=merged[-1][1]:
            merged[-1][1] = max(merged[-1][1],hi)
        else:
            merged.append([lo,hi])
    return merged


def continuous():
    v = Q(1,32)
    a = [0,0,1,0,0,1,1,1,1]
    pairs = ((1,2),(3,5),(4,6))
    found = []
    for low,high in ((ONE,ONE),(Q(1,2),Q(7,8)),(Q(3,4),Q(7,8)),(ZERO,ONE),(ZERO,ZERO)):
        z = envelope(a,(),pairs,v,low,high)
        bottom = gap_floor(a,(),pairs,z,v,low,high,True)
        laws = []
        for k in range(5):
            path = [[((4-k)*x+k*y)/4 for x,y in zip(f,g)] for f,g in zip(bottom,z)]
            check(all(abs(h[i+1]-h[i])<=v for h in path for i in range(len(a))))
            for orient in (-1,1):
                law = small_law(a,pairs,z,path,orient,low,high)
                if laws:
                    check(laws[0]==law)
                else:
                    laws.append(law)
        union = feasible_segments(a,pairs,z,v,low,high)
        check(union[0][0]==-effect(z) and union[-1][1]==effect(z))
        check(union[-1][0]<=max(effect(bottom),ZERO))
        if low==high==1:
            check(effect(z)==HALF and effect(bottom)==0 and len(laws[0])==128)
            check(union==[[-HALF,HALF]])
        found.append(dict(rates=[str(low),str(high)],segments=[[str(t) for t in g] for g in union],
                          tapes=len(laws[0]),checks=10))
    return found


def width_check():
    """Exhaust a finite family of randomized intervals on four separated points."""
    from itertools import combinations_with_replacement
    pts = (-10,-8,2,10)
    actions = [(a,b) for a in pts for b in pts if a<=b]
    checked = 0
    minimum = 10000
    for rand in combinations_with_replacement(actions,10):
        if all(sum(a<=p<=b for a,b in rand)>=9 for p in pts):
            checked += 1
            cost = sum(b-a for a,b in rand)
            minimum = min(minimum,cost)
    distance = pts[-1]-pts[0]
    gap = max(b-a for a,b in zip(pts,pts[1:]))
    check(minimum==9*distance-gap)
    # Values in tenths, mixture in tenths.
    return dict(feasible=checked,minimum=str(Q(minimum,100)))


def main():
    print(json.dumps(dict(extended=aperture(),nonconvex=separated(),pair_products=product_checks(),
                          asymmetric=exchange_checks(),paths=continuous(),width=width_check()),
                     indent=2,sort_keys=True))


if __name__=="__main__":
    main()
