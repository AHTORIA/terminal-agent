"""R33 post-batch checks. No method is imported or retried."""
from __future__ import annotations

from collections import defaultdict
from hashlib import sha256

from .api import BUDGETS, QUERY, MAX_DELAY, SIZES, encode, normalize
from .world import N, _make, _metadata, _tickets, _tape


def _require(ok,msg):
    if not ok:
        raise ValueError("R33 audit: "+msg)


def _sha(obj):
    return sha256(encode(obj)).hexdigest()


def _check_result(output):
    _require(type(output) is dict and type(output.get("failed")) is bool,"result format")
    if output["failed"]:
        _require(set(output)=={"lo","hi","estimate","failed","reason"} and
                 type(output["reason"]) is str and (output["lo"],output["hi"],output["estimate"])==(-1.,1.,0.),
                 "failure not retained")
    else:
        _require(encode(output)==encode(normalize(output)),"non-normalized prediction")


def _closed_form(job):
    # Independent endpoint check on every split. In the pulse design the
    # latest possible hinge is day 167, leaving enough days to saturate.
    b=_tape(job.key,257)
    spec=job.spec
    center=2016+(b[0]>>6)
    base=spec.size-64+(b[2]>>5)
    if spec.mode=="null":
        center+=spec.drift*64
        base=0
    elif spec.mode=="shock":
        base=-base
    elif spec.mode=="static_fan":
        base=(b[2]>>6)-32+job.level*spec.size//max(spec.levels)
    elif spec.mode in ("offset","tail"):
        length=128-(b[6]>>8)
        base=(base if spec.mode=="offset" else 0)+job.level*spec.drift*length//max(spec.levels)
    sign=1 if b[1]<2048 else -1
    return (center-sign*base,center+sign*base)


def _check_physical(job,obs,private):
    """Exact integer inequalities on all potential outcomes, not just chosen arms."""
    schedule=private["schedule"]
    spec=job.spec
    _require(len(schedule)==QUERY+1 and len(obs["days"])==len(private["events"])==QUERY,"history length")
    _require(all(0<=u<=N for arms in schedule for u in arms),"utility bounds")
    _require(schedule[-1]==_closed_form(job),"query truth")
    drift_break=any(abs(x-y)>spec.drift for cur,nxt in zip(schedule,schedule[1:])
                    for x,y in zip(cur,nxt,strict=True))
    rate_break=False
    origins=private["origins"]
    _require(len(origins)==len(set(origins))==len(obs["reports"]),"report capacity")
    reported=set(origins)
    for t,(day,(outcomes,message)) in enumerate(zip(obs["days"],private["events"],strict=True)):
        _require(day["day"]==t and day["authorized"] is True and .25<=day["p"]<=.75 and
                 day["action"] in (0,1) and type(day["can_verify"]) is bool and
                 day["q"]==(job.budget if day["can_verify"] else 0.),"assignment")
        for y,retained,rates in outcomes:
            _require(y in (0,1) and type(retained) is bool,"potential")
            for mass,total in rates:
                _require(0<=mass<=total and total>0,"probability")
                if not spec.lower*total<=N*mass<=spec.upper*total:
                    rate_break=True
        truth,retained,_=outcomes[day["action"]]
        _require(day["verified"] is None or (day["q"]>0 and day["verified"]==truth),"verification")
        _require((message is not None)==retained,"retention")
        if message is not None:
            s=message["day"]
            src=message["sources"]
            _require(1<=len(src)<=MAX_DELAY and src==sorted(set(src)) and
                     max(0,s-MAX_DELAY)<=src[0]<=src[-1]<s and t in src and
                     (message["hint"] is None or message["hint"] in src) and message["y"]==truth,
                     "source, delay or sign")
        _require((t in reported)==(retained and message["day"]<=QUERY),"right censoring")
    _require((drift_break,rate_break)==(spec.mode=="shock",spec.mode=="bad_rate")
             and spec.valid==(not (drift_break or rate_break)),"stress classification")
    last=-1
    for t,report in zip(origins,obs["reports"],strict=True):
        _require(report==private["events"][t][1] and report["day"]>=last,"arrival sequence")
        last=report["day"]


def verify_records(split,rows,preregistered=False):
    jobs=_tickets(split,preregistered)
    _require(len(rows)==len(jobs),"row count")
    names=set(rows[0]["predictions"])
    _require(names and all(type(k) is str and k for k in names),"method names")
    signatures={}
    designs={}
    budgets=defaultdict(dict)
    required=defaultdict(set)
    labels=defaultdict(set)
    levels=defaultdict(set)
    design_size={}
    groups=defaultdict(list)
    failures={name:0 for name in sorted(names)}
    for row,job in zip(rows,jobs,strict=True):
        obs,hidden=_make(job)
        _check_physical(job,obs,hidden)
        digest=_sha(obs)
        expected=dict(**_metadata(job,obs,hidden),obs_sha256=digest)
        _require(encode(expected)==encode({k:v for k,v in row.items() if k!="predictions"}),
                 "ordered metadata or observation digest")
        _require(row["delta"]==row["u1"]-row["u0"],"truth difference")
        preds=row["predictions"]
        _require(type(preds) is dict and set(preds)==names,"method panel")
        for name,answer in preds.items():
            _check_result(answer)
            failures[name]+=int(answer["failed"])
        groups[digest].append(preds)
        c,u,q=job.cluster,job.person,job.budget
        design_size[c]=len(job.spec.levels)
        levels[c,q].add(job.level)
        design=_sha([obs["drift"],obs["r_min"],obs["r_max"],
                     [(d["p"],d["action"],d["can_verify"]) for d in obs["days"]]])
        _require(designs.setdefault(c,design)==design,"matched randomized design")
        signature=_sha([c,design,hidden["schedule"],obs["reports"],hidden["origins"],
                        [[(p[0],p[1]) for p in potentials] for potentials,_ in hidden["events"]]])
        _require(signatures.setdefault(u,signature)==signature,"same world changed between budgets")
        _require(q not in budgets[u],"duplicate world budget")
        budgets[u][q]={(d["day"],d["verified"]) for d in obs["days"] if d["verified"] is not None}
        if job.spec.channel=="balanced" and (q==0 or job.spec.permit=="shut"):
            required[c,q].add(digest)
            labels[c,q].add(row["delta"])
    _require(len(designs)==SIZES[split],"cluster count")
    for panel in budgets.values():
        _require(set(panel)==set(BUDGETS),"incomplete nested panel")
        a,b,c=(panel[q] for q in BUDGETS)
        _require(not a and a<=b<=c,"nested result mismatch")
    _require(all(len(v)==design_size[c] for (c,_),v in levels.items()),"incomplete world set")
    _require(all(len(v)==1 and len(labels[k])==design_size[k[0]]>=3
                 for k,v in required.items()),"coupled truth set")
    shared=[v for v in groups.values() if len(v)>=2]
    disagreement={m:sum(len({_sha(p[m]) for p in members})!=1 for members in shared)
                  for m in sorted(names)}
    return dict(clusters=len(designs),worlds=len(budgets),rows=len(rows),
                distinct_observations=len(groups),shared_groups=len(shared),
                failures=failures,disagreement=disagreement,records_sha256=_sha(rows))
