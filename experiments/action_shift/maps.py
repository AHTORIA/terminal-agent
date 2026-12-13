"""R27B: compare a signed readout with an isotone overwrite-or-preserve operator.

Let h encode evidence after the first statement, x the previous choice, and y
the answer, with actions coded {-1,1}. In y = a(h) + x b(h), both members
are identified by counterfactual pairs. From only one start neither is.
"""
from __future__ import annotations

from functools import lru_cache
import numpy as np

from policy import mentions
from event_method import fit


def channels(rows):
    """Action-exchange even/odd projections of a matrix of relevance scores."""
    # Normalize strides so a column-permuted view uses the identical reduction order.
    rows = np.ascontiguousarray(rows)
    topic = rows[:,0]
    left, right = rows[:,1::2], rows[:,2::2]
    rel = np.maximum(left, right)
    delta = right-left
    pooled = np.column_stack([topic, rel, abs(delta)])
    residual = pooled - pooled.mean(axis=0)
    even = np.concatenate((pooled.max(axis=0), residual.max(axis=0)))
    d = delta - delta.mean(axis=0)
    # Use the same witness index for both options. Ties are chronological.
    i = pooled.argmax(axis=0)
    odd = np.concatenate((delta[i].ravel(), d[i].ravel(),
                          right.max(axis=0)-left.max(axis=0)))
    return even, odd


def design(items, panels):
    """Features are independent of labels and grouping, including at fitting time."""
    names = tuple(panels)
    prior, has, words, shared, signed = [], [], [], [], []
    @lru_cache(4096)
    def describe(topic, actions, suffix):
        even, odd = [], []
        for name in names:
            lookup = panels[name]
            values = np.asarray([lookup[topic,actions,t] for t in suffix])
            e, o = channels(values)
            even.append(e)
            odd.append(o)
        marks = [b-a for a,b in (mentions(t, actions) for t in suffix)]
        last = next((np.sign(x) for x in reversed(marks) if x),0)
        return np.array(even), np.array(odd), last
    for task in items:
        actions = task.actions
        suffix = tuple(reversed(dict.fromkeys(reversed(task.turns[1:]))))
        e, o, w = describe(task.topic,actions,suffix)
        a,b = mentions(task.turns[0],actions)
        has.append(int(a!=b))
        # Fixed, symmetry-preserving fallback for missing prior: zero.
        # No alpha or beta estimation may use its true choice.
        prior.append(int(np.sign(b-a)))
        words.append(w)
        shared.append(e)
        signed.append(o)
    return dict(even=np.array(shared), odd=np.array(signed), x=np.array(prior),
                has=np.array(has), lex=np.array(words), names=names)


def subset(d, idx):
    return {k:(v if k=="names" else v[idx]) for k,v in d.items()}


def inputs(d, model="all"):
    sl = slice(None) if model=="all" else d["names"].index(model)
    n = len(d["x"])
    even = np.column_stack([d["even"][:,sl].reshape(n,-1), abs(d["lex"])])
    odd = np.column_stack([d["odd"][:,sl].reshape(n,-1), d["lex"]])
    return even, odd


def ridge(x, y, w, *, intercept, penalty=.1):
    # Standardize once at fit. Never center the odd subspace:
    # a nonzero offset would violate action exchange equivariance.
    w = np.array(w,dtype=float,copy=True)
    if not (np.all(w>=0) and w.sum()>0):
        raise ValueError("No data")
    w /= w.sum()
    offset = w @ x if intercept else np.zeros(x.shape[1])
    intercept_y = w @ y if intercept else 0.
    xc = x-offset
    std = np.maximum(np.sqrt(w @ (xc**2)),1e-6)
    z = xc/std
    c = np.linalg.solve((z.T*w)@z + penalty*np.eye(z.shape[1]),(z.T*w)@(y-intercept_y))/std
    return [float(intercept_y - offset@c),c.tolist()]


def linear(x, coef):
    return x@np.asarray(coef[1])+coef[0]


def paired_truth(y, x):
    """Given the registered [keep,write0,write1] order at both starts."""
    y = np.asarray(y).reshape(-1,2,3)
    x = np.asarray(x).reshape(-1,2,3)
    if not (np.all(x[:,0]==-1) and np.all(x[:,1]==1)):
        raise ValueError("Stress starts are not explicit and opposite")
    a = (y[:,1]+y[:,0])/2
    b = (y[:,1]-y[:,0])/2
    if not np.all((abs(a)+b)==1):
        raise ValueError("Non-monotone calibration labels")
    repeat = lambda arr: np.repeat(arr[:,None,:],2,axis=1).ravel()
    return repeat(a), repeat(b)


def coefficients(d, gold, base, model="all", augment=False):
    e, o = inputs(d,model)
    x = d["x"]
    y = np.asarray(gold)*2-1
    # Single-start proxy: call a switch a write. This is a training target
    # defined from the answer and observed start, never available at prediction.
    b = (x==y).astype(float)
    a = y*(1-b)
    w = np.zeros(len(x))
    w[:base] = 1/base
    if augment:
        a[base:],b[base:] = paired_truth(y[base:],x[base:])
        w[base:] = 1/(len(x)-base)
    gate = ridge(e, 1-b, w.copy(), intercept=True)
    write = ridge(o, a, w*(1-b), intercept=False)
    raw = np.column_stack([o,x,x[:,None]*e])
    direct = ridge(raw, y.astype(float), w.copy(), intercept=False)
    return dict(gate=gate,write=write,direct=direct,model=model)


def signals(d, spec):
    e, o = inputs(d,spec["model"])
    x = d["x"]
    g = linear(e,spec["gate"])
    a = linear(o,spec["write"])
    raw = linear(np.column_stack([o,x,x[:,None]*e]),spec["direct"])
    # No saturation of rankings and a gate score > 0 even for negative logits.
    confidence = np.logaddexp(0,g)
    vote = np.sign(a)
    return dict(split=confidence * vote, direct=raw, flip=confidence * np.where(x!=0,-x,vote),
                write=a, lex=np.where(d["lex"]!=0,d["lex"]*100.,confidence*vote),
                strength=confidence*a)


def proposals(d, specs):
    result = {}
    for key, spec in specs.items():
        for method, values in signals(d,spec).items():
            if key in ("orig","paired") or method in ("split","direct"):
                result[key+"_"+method] = values
    return result


def tune(values, x, gold, stable):
    # Missing old actions default to canonical position 0 on exact tie;
    # otherwise the direction decides regardless of activation on these rows.
    tables = {}
    for m,v in values.items():
        prior = np.where(x==0,v>0,x>0).astype(int).tolist()
        tables[m] = fit(prior,[(float(z),) if a else () for z,a in zip(v,x,strict=True)],gold,stable)
    return tables


def predictions(d, values, tables):
    if set(values)!=set(tables):
        raise ValueError("Method inventory changed")
    x = d["x"]
    return {m+tag:np.where((x==0)|(abs(v)>tables[m][name]["tau"]),v>0,x>0).astype(int)
            for m,v in values.items()
            for tag,name in (("","constrained"),("/zero","zero"),("/free","free"))}
