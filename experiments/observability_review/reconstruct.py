"""Independent reconstruction of released R31 test observables, never calls predictors."""
from collections import Counter, defaultdict
from hashlib import sha256, shake_256
import json

DOMAIN = b"d5be64092a14f16ca12c3441fbd3fd1e/"
Q = (0., .125, .375)
# Rows b0..b11. Units are 1/1024.
AMP = [240,64,176,0,112,178,160,208,0,0,200,128]
V = [0,0,0,0,1,2,2,0,2,0,0,0]
LO = [1024,768,640,128,768,128,640,128,128,640,640,768]
HI = [1024,768,928,896,768,896,928,896,896,928,928,768]
MIRROR = {7,8}
POOR = {2,5,8,9,10}


def must(condition,context):
    if not condition:
        raise ValueError(context)


def encode(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode("ascii")


def key4(day):
    return day.to_bytes(4,"big")


def draw(k,t):
    # Decode big-endian ten-bit words without the simulator's struct or API.
    b=shake_256(b"r31/draw/"+k+key4(t)).digest(40)
    return [4*a+c//64 for a,c in zip(b[::2],b[1::2])]


def rates(scene,theta,t,branch):
    center=480+theta[1]//16
    mag=AMP[scene]-16+theta[2]//32
    if scene in (3,9):
        mag=0
    if scene in (4,5):
        trend=(96+theta[3]//16-t)*V[scene]
        mag=sorted((-mag,mag,trend))[1]
    if scene==6:
        center+=2*abs(t-128)-128
    if scene==8:
        mag=max(0,2*t-320)
    if scene==10 and t>=216+theta[3]//32:
        mag=-mag
    sign=branch*(1-2*(theta[0]//512))
    return (center-sign*mag,center+sign*mag)


def report(s,r,d,y):
    arrival=d+1+(0 if s==0 else r[7]*5//1024)
    decoys=[i for i in range(max(0,arrival-5),arrival) if i!=d]
    decoys.sort(key=lambda i:r[arrival+11-i])
    n=0 if s==0 else 2+3*r[8]//1024 if s in POOR else 5*r[8]//1024
    decoys=decoys[:n]
    cue=d
    if s!=0:
        if r[9]<192:
            cue=None
        elif decoys and r[10]>=(160 if s in POOR else 768):
            cue=decoys[r[11]*len(decoys)//1024]
    return dict(day=arrival,sources=sorted(decoys+[d]),hint=cue,y=y)


def schedule(s,k,branch):
    theta=draw(k,257)
    trajectory=[rates(s,theta,t,branch) for t in range(257)]
    max_drift=max(abs(a-b) for x,z in zip(trajectory,trajectory[1:]) for a,b in zip(x,z))
    must((max_drift<=V[s])==(s!=10),(s,"drift"))
    audits=[[],[],[]]
    reports=[]
    for d,(p0,p1) in enumerate(trajectory[:-1]):
        r=draw(k,d)
        threshold=256+128*((d//17+theta[4]+r[1]%3)%5)
        a=int(r[2]<threshold)
        u=(p0,p1)[a]
        sample=r[4+a]
        if s in MIRROR:
            must(all(128*w<=160*1024<=896*w for w in (p0,p1,1024-p0,1024-p1)),(s,"selection"))
            present=sample<320
            y=int((sample<160) if present else (sample-320<u-160))
        else:
            y=int(sample<u)
            preferred=int(theta[5]<512) ^ int(s==5 and (d//48)%2==1)
            bounds=(96,960) if s==11 else (LO[s],HI[s])
            present=r[6]<bounds[int(a==preferred)==y]
        eligible=(True if s in (0,3,6,7) else d<160 if s==8 else
                  r[0]<(384 if 80<=d<=143 else 832))
        for q,days in zip(Q,audits):
            chance=q*eligible
            days.append(dict(day=d,p=threshold/1024,action=a,authorized=True,can_verify=eligible,q=chance,
                             verified=y if r[3]<1024*chance else None))
        if present:
            entry=report(s,r,d,y)
            if entry["day"]<=256:
                sort_key=sha256(b"r31/arrival/"+k+key4(d)).digest()
                reports.append((entry["day"],sort_key,entry))
    messages=[m for _,_,m in sorted(reports)]
    endpoint=tuple(x/1024 for x in trajectory[-1])
    for q,days in zip(Q,audits):
        x=dict(query=256,max_delay=5,drift=V[s]/1024,r_min=LO[s]/1024,r_max=HI[s]/1024,
               reports=messages,days=days)
        yield dict(budget=q,obs_sha256=sha256(encode(x)).hexdigest(),u0=endpoint[0],u1=endpoint[1],
                   delta=endpoint[1]-endpoint[0],n_reports=len(messages),
                   n_verified=sum(i["verified"] is not None for i in days),
                   n_eligible=sum(i["can_verify"] for i in days))


def verify(rows):
    by_hash=defaultdict(list)
    index={}
    for row in rows:
        key=(row["uid"],row["budget"])
        must(key not in index,("duplicate",key))
        index[key]=row
        by_hash[row["obs_sha256"]].append(row)
    total=0
    ordered=[]
    for s in range(12):
        code=f"b{s}"
        for i in range(20):
            k=sha256(DOMAIN+code.encode()+key4(i)).digest()
            cluster=sha256(b"r31/cluster/"+k).hexdigest()[:24]
            for side in ([1,-1] if s in MIRROR else [1]):
                uid=sha256(b"r31/person/"+k+bytes([side+1])).hexdigest()[:24]
                for j,meta in enumerate(schedule(s,k,side)):
                    key=(uid,Q[j])
                    row=index.pop(key)
                    truth=dict(**meta,cluster=cluster,uid=uid,valid=s<10,scene=code)
                    must(encode({f:v for f,v in row.items() if f!="predictions"})==encode(truth),
                         (code,i,side,j,"row identity, truth, observations or report count"))
                    ordered.append((sha256(b"r31/order/"+uid.encode()+bytes([j])).digest(),key))
                    total+=1
    must(not index and total==840,"extra rows")
    must([k for _,k in sorted(ordered)]==[(r["uid"],r["budget"]) for r in rows],"row order")
    pairs=Counter()
    for same in by_hash.values():
        a=same[0]
        paired=a["scene"]=="b8" or (a["scene"]=="b7" and a["budget"]==0)
        must(len(same)==1+paired,"unexpected observation multiplicity")
        if paired:
            b=same[1]
            must(a["cluster"]==b["cluster"] and a["delta"]==-b["delta"]!=0,"mirror identity")
            must(encode(a["predictions"])==encode(b["predictions"]),"same input produced distinct output")
            pairs[f'{a["scene"]}/{a["budget"]}']+=1
    return dict(checked_rows=total,distinct_observations=len(by_hash),mirror_pairs=dict(pairs))
