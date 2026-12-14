"""Construct indistinguishable effects for the conditional R33 design.

The graph solution for a fixed pairing is exact in rational arithmetic.
MILP is an optional search aid: the certified claim uses a feasible pairing,
never a solver tolerance or an unverified claim of global optimality.
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction as F
import heapq
from math import isfinite

HALF=F(1,2)


def inputs(obs):
    T,D=obs["query"],obs["max_delay"]
    l,h,v=(F(obs[k]) for k in ("r_min","r_max","drift"))
    ratio=l/h if h else F(0)
    if not (0<=l<=h<=1 and v>=0 and T==len(obs["days"]) and D>=1):
        raise ValueError("design")
    group=tuple(row["action"] for row in obs["days"])+(0,1)
    known=tuple(row["verified"] is not None for row in obs["days"])
    return T,D,v,ratio,group,known


def permitted(obs,open_partners=True):
    """Two days can share one arrival iff their separation is strictly below D."""
    T,D,v,r,group,known=inputs(obs)
    for i in range(T-D+1):
        if known[i]:
            continue
        for j in range(i+1,min(i+D,T if open_partners else T-D+1)):
            if not known[j] and group[i]!=group[j]:
                yield i,j


def chain(times,groups):
    previous=[None,None]
    for i,(t,a) in enumerate(zip(times,groups,strict=True)):
        if (p:=previous[a]) is not None:
            yield p,i,t-times[p]
        previous[a]=i


@dataclass(frozen=True)
class Witness:
    plus: tuple[F,...]  # realized action-day displacements followed by both endpoints
    matching: tuple[tuple[int,int],...]
    conditional: F
    random_design: F

    def summary(self):
        return dict(B=float(self.conditional),fraction=str(self.conditional),
                    random_design=float(self.random_design),pairs=len(self.matching))


def certify(o,matching=()):
    T,D,v,r,group,known=inputs(o)
    times=(*range(T),T,T)
    b=(1-r)/2
    s=b/(1+r)
    pairs=tuple(sorted(tuple(sorted(e)) for e in matching))
    used={i for e in pairs for i in e}
    if len(used)!=2*len(pairs) or not set(pairs)<=set(permitted(o)):
        raise ValueError("incompatible source pairing")
    edges=[[] for _ in range(T+2)]
    values=[HALF]*(T+2)
    for i in range(T):
        if known[i]:
            values[i]=F(0)
        elif i<=T-D and i not in used:
            values[i]=s
    for i,j,age in chain(times,group):
        edges[i].append((j,F(1),v*age))
        edges[j].append((i,F(1),v*age))
    for i,j in pairs:
        edges[i].append((j,r,b))
        edges[j].append((i,r,b))
    pending=list((d,i) for i,d in enumerate(values))
    heapq.heapify(pending)
    while pending:
        d,i=heapq.heappop(pending)
        if d!=values[i]:
            continue
        for j,ratio,cost in edges[i]:
            val=ratio*d+cost
            if val<values[j]:
                values[j]=val
                heapq.heappush(pending,(val,j))
    # Verify every packet, anchor and Lipschitz inequality explicitly.
    if not all(0<=x<=HALF for x in values):
        raise ArithmeticError("invalid endpoint")
    for i,row in enumerate(edges):
        if any(values[j]>q*values[i]+c for j,q,c in row):
            raise ArithmeticError("infeasible graph")
        if i<T and ((known[i] and values[i]) or (not known[i] and i<=T-D
                                                   and i not in used and values[i]>s)):
            raise ArithmeticError("anchor violated")
    # One common law for every possible mask and action assignment.
    budget=HALF
    for i,day in enumerate(o["days"]):
        if day["q"]>0:
            budget=min(budget,v*(T-i))
        if i<=T-D:
            budget=min(budget,s+v*(T-i))
    return Witness(tuple(values),pairs,sum(values[T:]),2*budget)


def recent(o,*,open_partners=True):
    """A deterministic, inexpensive packing for lower bounds. Never claimed optimal."""
    options=list(permitted(o,open_partners=open_partners))
    chosen=[]
    used=set()
    for i,j in sorted(options,key=lambda ij:(-ij[0],ij[1])):
        if i in used or j in used:
            continue
        chosen.append((i,j))
        used.update((i,j))
    return certify(o,chosen)


def improve(o,*,open_partners=True,seconds=5.,node_limit=5000):
    """Optimize over pairings, then forget the relaxation's displacement vector."""
    import warnings
    import numpy as np
    from scipy.optimize import milp,LinearConstraint,Bounds
    from scipy.sparse import coo_matrix
    T,D,v,r,group,known=inputs(o)
    pairs=list(permitted(o,open_partners))
    if not pairs or r==0:
        return certify(o),dict(solver="trivial")
    size=T+2+len(pairs)
    b=(1-r)/2
    s=b/(1+r)
    nodes=[[] for _ in range(T)]
    c=np.zeros(size)
    c[T:T+2]=-1.
    upper=np.ones(size)
    upper[:T+2]=.5
    integer=np.zeros(size,dtype=int)
    integer[T+2:]=1
    rows,cols,values,high=[],[],[],[]
    def leq(terms,cap):
        for i,val in terms:
            rows.append(len(high))
            cols.append(i)
            values.append(float(val))
        high.append(float(cap))
    for k,(i,j) in enumerate(pairs,T+2):
        nodes[i].append(k)
        nodes[j].append(k)
        # z_i <= b+r z_j if k is used, relaxed to 1/2 otherwise.
        leq([(i,1),(j,-r),(k,r/2)],HALF)
        leq([(j,1),(i,-r),(k,r/2)],HALF)
    for i,links in enumerate(nodes):
        if known[i]:
            upper[i]=0.
        elif i<=T-D:
            leq([(i,1)]+[(k,s-HALF) for k in links],s)
        if links:
            leq([(k,1) for k in links],1)
    for i,j,age in chain((*range(T),T,T),group):
        leq([(i,1),(j,-1)],v*age)
        leq([(j,1),(i,-1)],v*age)
    A=coo_matrix((values,(rows,cols)),shape=(len(high),size)).tocsc()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",message="Unrecognized options detected.*threads.*",category=RuntimeWarning)
        res=milp(c,integrality=integer,bounds=Bounds(0.,upper),
                 constraints=LinearConstraint(A,-np.inf,high),
                 options={"threads":1,"mip_rel_gap":0.,"time_limit":seconds,"node_limit":node_limit})
    wins=[certify(o),recent(o,open_partners=open_partners)]
    if res.x is not None:
        wins.append(certify(o,[p for flag,p in zip(res.x[T+2:],pairs,strict=True) if flag>.5]))
    bound=getattr(res,"mip_dual_bound",None)
    return max(wins,key=lambda w:w.conditional), dict(
        solver="HiGHS",status=int(res.status),
        floating_upper=None if bound is None or not isfinite(bound) else -float(bound),
        branch_nodes=int(getattr(res,"mip_node_count",0) or 0))
