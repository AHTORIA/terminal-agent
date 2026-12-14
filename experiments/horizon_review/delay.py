"""Exact unconditional witness using outcome-dependent reporting delays. No data imports."""
from collections import Counter
from fractions import Fraction as Q
from itertools import product
import json

HALF, ONE, ZERO = Q(1,2), Q(1), Q(0)


def check(statement):
    if not statement:
        raise AssertionError("Joint-law certificate failed")


def mark(offset, low, high):
    """Law of a virtual label and an independent retention flag.

    Enumerate the true independent Bernoulli outcome first. Retained labels are
    the true outcomes. A missing day gets an auxiliary draw solely for timing.
    """
    u = HALF+offset
    kappa = 2*low/(low+high)
    s, c = (1-kappa)/2, high*kappa
    p = HALF + (1 if offset>0 else -1)*max(ZERO,abs(offset)-s)/kappa
    table = Counter()
    for y,prob,target in ((1,u,p),(0,1-u,1-p)):
        r = c*target/prob if prob else low
        check(low<=r<=high)
        table[y,True] += prob*r
        table[1,False] += prob*(1-r)*p
        table[0,False] += prob*(1-r)*(1-p)
    for label,target in ((1,p),(0,1-p)):
        check(table[label,True]==c*target and table[label,False]==(1-c)*target)
    return p,table


def block(a,b,x,y,coefficient,low,high):
    """All orders within a fixed arrival bucket, including no visible report."""
    kappa = 2*low/(low+high)
    d = (x-(1-kappa)/2)/kappa
    p,left = mark((2*a-1)*coefficient*x,low,high)
    q,right = mark((2*b-1)*coefficient*y,low,high)
    check(0<d<HALF and 0<p<1 and 0<q<1)
    rates = {(1,0):(d+p-HALF)/(p*(1-q)),(0,1):(d-p+HALF)/((1-p)*q)}
    check(all(0<=z<=1 for z in rates.values()))
    out = Counter()
    for ((i,retained),pi),((j,retained_j),pj) in product(left.items(),right.items()):
        chance = rates.get((i,j),ZERO)
        for early,w in ((True,chance),(False,1-chance)):
            obs = ((i,) if retained else ()) + ((j,) if early and retained_j else ())
            mass = pi*pj*w/2
            out[obs] += mass
            out[obs[::-1]] += mass
    check(sum(out.values())==1)
    return {key:val for key,val in out.items() if val}


def witness(low,high,v):
    """D=5. Closed days 248..251 pair with open days 252..255."""
    s = (high-low)/(2*(high+low))
    terminal = s+9*v
    check(terminal<=HALF)
    common = []
    count = 0
    for k in range(1,5):
        x,y = s+k*v,s+(k+4)*v
        baseline = None
        for a,b,j in product((0,1),(0,1),range(-4,5)):
            current = block(a,b,x,y,Q(j,4),low,high)
            if baseline is None:
                baseline = current
            check(current==baseline)
            count += 1
        common.append(baseline)
    full = {():ONE}
    for law in common:
        full = {tape+(obs,):p*q for tape,p in full.items() for obs,q in law.items()}
    check(sum(full.values())==1)
    # All earlier days use a common signal: no audits on the moving part,
    # conditional reported sign balanced, retention c. At most one report.
    for t,j in product(range(248),range(-4,5)):
        x = Q(j,4)*max(ZERO,terminal-v*(256-t))
        check(mark(x,low,high)[0]==HALF)
    return dict(low=str(low),high=str(high),v=str(v),source_radius=str(2*(s+5*v)),
                delayed_radius=str(2*terminal),ordered_tapes=len(full),blocks=count,
                suffix_actions=2**8,coefficients=9)


def main():
    reports = [witness(ONE,ONE,Q(1,64)),witness(Q(3,8),Q(5,8),Q(1,128))]
    check(reports[0]["ordered_tapes"]==256 and reports[1]["ordered_tapes"]==625)
    print(json.dumps(reports,sort_keys=True,indent=2))


if __name__=="__main__":
    main()
