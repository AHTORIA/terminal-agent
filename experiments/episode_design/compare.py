"""Frozen falsification rules. No pooling across people and story templates."""
from math import fsum
from itertools import product

import numpy as np

CONTRASTS = {
    "A": ("scope_forest","scope_unary",.03),
    "B": ("scope_forest","scope_dense",.03),
    "C": ("scope_forest","scope_cross",.03),
    "D": ("scope_forest","scope_nominal",.015),
    "E": ("robust","single",.05),
    "F": ("robust","direct",.03),
    "G": ("robust","restricted_majority",.03),
    "H": ("robust","union",.03),
    "I": ("robust","average",.015),
    "J": ("robust","cross4",.05),
    "K": ("robust","challenge",.03),
    "L": ("robust","temporal",.03),
    "M": ("robust","no_damage",.015),
    "N": ("robust","rival",.03),
    "O": ("scope_forest","rival",.03),
}
CLAIMS = {"forest":"ABCDO","consensus":"EFGHJKLN","risk":"IM"}
TRACKS = ("native","constructed")
REPS = 20000
SEED = 36021


def holm(items):
    order = sorted(items,key=lambda k:(items[k]["p"],k))
    adj = 0.
    for j,k in enumerate(order):
        adj = min(1.,max(adj,(len(order)-j)*items[k]["p"]))
        items[k]["holm"] = adj


def bound(x):
    return [float(a) for a in np.quantile(x,[.025,.975],method="linear")]


def analyze(grades):
    tables = grades["methods"]
    observations = {}
    comparisons = {}
    for t,track in enumerate(TRACKS):
        units = sorted(tables["forest"][track]["units"])
        n = len(units)
        if not 1<=n<=16:
            raise ValueError("Wrong number of paired units")
        signs = np.array(list(product((-1.,1.),repeat=n)),dtype=np.float64)
        idx = np.random.default_rng(SEED+t).integers(0,n,size=(REPS,n))
        arrays = {}
        samples = {}
        for name,table in tables.items():
            rows = table[track]["units"]
            if sorted(rows)!=units:
                raise ValueError("Unequal units")
            vals = np.array([rows[u]["average"]["strict"] for u in units])
            arrays[name] = vals
            samples[name] = bound(vals[idx].mean(axis=1))
        observations[track] = samples
        for key,(name,alt,threshold) in CONTRASTS.items():
            x,y = tables[name][track], tables[alt][track]
            d = arrays[name]-arrays[alt]
            value = fsum(d)/n
            if abs(value-(x["average"]["strict"]-y["average"]["strict"]))>1e-12:
                raise ValueError("Unpaired estimator")
            p = float(np.mean(np.abs(signs@d)>=abs(fsum(d))-1e-12))
            interval = bound(d[idx].mean(axis=1))
            flags = dict(gain=bool(value>=threshold-1e-12),positive_interval=bool(interval[0]>0),
                         joint=x["joint"]["joint_strict"]>=y["joint"]["joint_strict"]-1e-12,
                         forbidden=x["average"]["forbidden"]<=y["average"]["forbidden"]+1e-12,
                         boundary_equal_units=x["average"]["boundary"]<=y["average"]["boundary"]+1e-12,
                         boundary=x["sums"]["boundary"]<=y["sums"]["boundary"],
                         valid=not x["sums"]["failed"] and not y["sums"]["failed"])
            comparisons[key+"_"+track] = dict(method=name,comparator=alt,track=track,
                gain=value,minimum=threshold,
                sign_floor=2.**(1-int(np.sum(np.abs(d)>1e-12))) if np.any(np.abs(d)>1e-12) else 1.,interval=interval,n=n,p=p,guards=flags,
                wins_ties_losses=[int(np.sum(d>1e-12)),int(np.sum(np.abs(d)<=1e-12)),int(np.sum(d< -1e-12))])
    holm(comparisons)
    for row in comparisons.values():
        row["passed"] = all(row["guards"].values()) and row["holm"]<=.05
    claims = {key: all(comparisons[i+"_"+t]["passed"] for i in indices for t in TRACKS)
              for key,indices in CLAIMS.items()}
    return dict(strict_intervals=observations,contrasts=comparisons,claims=claims)
