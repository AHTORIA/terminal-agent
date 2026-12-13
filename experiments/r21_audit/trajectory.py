"""Independent replay from logged trajectories. Do not import the R21 prediction stack."""
from collections import Counter, defaultdict
from hashlib import sha256
from math import fsum, log
import json
import runpy

import numpy as np


def verify(ok,*context):
    if not ok:
        raise ValueError(context)


def hash_obj(x):
    return sha256(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def encoded(history):
    """Read only prior actions/replies for centering and merge by ordered signature."""
    x_history=defaultdict(list)
    y_history=defaultdict(list)
    for moves,react in history:
        x=[2*a-1 for c,a in moves]
        buckets={}
        for sign,options,hint in react:
            if options:
                buckets.setdefault((options,hint),[]).append(1 if sign else -1)
        avg=[sum(v)/len(v) for v in buckets.values()]
        def mean(v):
            return fsum(v)/(len(v)+4)
        mx=[mean(x_history[c,i]) for i,(c,a) in enumerate(moves)]
        my=[mean(y_history[j]) for j in range(len(avg))]
        signals={}
        for centered in (True,False):
            for c in range(2):
                measurements=[]
                for j,(options,hint) in enumerate(buckets):
                    eligible=[k for k in options if moves[k][0]==c]
                    if not eligible:
                        continue
                    u=my[j] if centered else 0.
                    v=lambda k:mx[k] if centered else 0.
                    effects={k:(x[k]-v(k))*(avg[j]-u) for k in eligible}
                    mass=len(options)+2*int(hint is not None)
                    r=(fsum(effects.values())+2*effects.get(hint,0.))/mass
                    q=(1+abs(u))*(1+max(abs(v(k)) for k in eligible))
                    measurements.append((r,min(0.,*effects.values()),max(0.,*effects.values()),q))
                if measurements:
                    *s,norm=map(fsum,zip(*measurements))
                    signals[centered,c]=(*[v/norm for v in s],.04*len(measurements)/norm)
        for i,(c,a) in enumerate(moves):
            x_history[c,i].append(x[i])
        for j,value in enumerate(avg):
            y_history[j].append(value)
        yield signals


def update(old,u,retire):
    # Work entirely on the signed score scale. tanh(a+b)=(x+y)/(1+xy).
    x,y=(11/12)*old,.8*u
    if retire and x*y<0:
        if abs(x)<=abs(y):
            return y
        y=2*y/(1+y*y)
    return (x+y)/(1+x*y)


class Paths:
    """Direct enumeration of 1+2t histories. No interval-DP or log-odds recursion."""
    def __init__(self,retire=False,withdraw=False):
        self.score=[0.]
        self.wealth0=[1.]
        self.wealth1=[1.]
        self.retire=retire
        self.withdraw=withdraw

    def run(self,record):
        if record:
            u,low,high,bias=record
            if self.withdraw:
                low=high=0.
            s=self.score[0]
            self.score=[update(x,u,self.retire) for x in self.score]+[
                update(s,low,self.retire),update(s,high,self.retire)]
            if not self.retire and not self.withdraw:
                for d,funds in ((-1,self.wealth0),(1,self.wealth1)):
                    v0=funds[0]
                    factor=lambda y:(1+.8*d*y)/(1+.8*bias)
                    step=factor(u)
                    funds[:]=[f*step for f in funds]+[v0*factor(low),v0*factor(high)]

    def margin(self):
        a,b=min(self.score),max(self.score)
        return a if a>0 else b if b<0 else 0.

    def advise(self):
        a,b=min(self.score),max(self.score)
        return max(0.,b)-max(0.,-a)


def fit_day(moves,cues):
    """Build grouped reference controls, with inverse load correction per action."""
    group={}
    for positive,src,hint in cues:
        if src:
            group.setdefault((src,hint),[]).append(int(positive))
    if not group:
        return
    load=np.zeros((len(group),len(moves)))
    y=np.zeros(len(group))
    context=np.zeros((len(moves),2))
    for k,(c,a) in enumerate(moves):
        context[k,c]=2*a-1
    for j,((src,hint),flags) in enumerate(group.items()):
        for k in src:
            load[j,k]=.78**(max(src)-k)*(6 if k==hint else 1)
        load[j]/=load[j].sum()
        y[j]=2*sum(flags)/len(flags)-1
    load/=np.maximum(1.,load.sum(axis=0))
    weights=load.sum(axis=1)
    design=np.c_[load@context/weights[:,None],np.eye(len(group),8)]
    return weights,design,y


def ridge(history):
    """Independent batched solve of centered, penalized normal equations."""
    penalty=2.*np.eye(10)
    penalty[0,1]=penalty[1,0]=-1.
    factors=2.**(-1./np.array([2.,8.,32.]))
    forget=2.**(-1/16)
    cov=np.zeros((3,10,10))
    cov_y=np.zeros((3,10))
    beta=np.zeros((3,10))
    score=np.zeros(2)
    logits=np.zeros(3)
    for m,cues in history:
        yield score
        obs=fit_day(m,cues)
        cov*=factors[:,None,None]
        cov_y*=factors[:,None]
        if obs is not None:
            weight,z,y=obs
            norm=weight.sum()
            pred=np.clip(beta@z.T,-1.,1.)
            logits-=((pred-y)**2@weight)/norm
            # Schur complement eliminating the per-day random intercept.
            precision=np.diag(weight)-np.outer(weight,weight)/(1+norm)
            cov+=z.T@precision@z
            cov_y+=z.T@precision@y
        logits=forget*(logits-logits.max())
        beta=np.linalg.solve(cov+penalty,cov_y[...,None])[...,0]
        mix=np.exp(logits)
        score=(mix/mix.sum())@np.clip(beta[:,:2],-1,1) if obs else score*forget
        score[abs(score)<1e-11]=0.


def check_paths(obs,details,scale):
    base=details["strength"]
    acts=details["choices"]
    reference=details["actions"]
    old=defaultdict(int)
    def same(x,y,label):
        scale[label]=max(scale[label],float(abs(x-y)))
        verify(abs(x-y)<2e-10,label,x,y)
    for c in (0,1):
        normal,raw,withdraw,retire=Paths(),Paths(),Paths(withdraw=True),Paths(retire=True)
        for t,signals in enumerate(obs):
            scores={"k0":normal.score[0],"k1":normal.margin(),"k_raw0":raw.score[0],"k_raw1":raw.margin(),
                    "k_withdraw1":withdraw.margin(),"adv_paired":normal.advise(),"adv_retire":retire.advise()}
            for label,value in scores.items():
                durable={"adv_paired":normal.margin(),"adv_retire":retire.margin()}.get(label,value)
                same(durable,base[label][t][c],"K_margins")
                same(value,reference[label][t][c],"K_control")
                if abs(value)>1e-12:
                    old[label,c]=int(value>0)
                verify(old[label,c]==acts[label][t][c],"action",label,t,c)
            for obj in (normal,withdraw,retire):
                obj.run(signals.get((True,c)))
            raw.run(signals.get((False,c)))
            for model,prefix in ((normal,"k"),(raw,"k_raw")):
                for sign,series in enumerate((model.wealth0,model.wealth1)):
                    for suffix,value in (("0",series[0]),("1",min(series))):
                        same(log(value),details["wealth"][t][prefix+suffix][c][sign],"K_wealth")


def check_compare(history,details,scale):
    old=[0,0]
    for t,score in enumerate(ridge(history)):
        for c,v in enumerate(score):
            gap=abs(v-details["strength"]["r21x_ridge"][t][c])
            verify(gap<2e-10,"ridge",t,c,v,gap)
            scale["ridge"]=max(scale["ridge"],float(gap))
            if v:
                old[c]=int(v>0)
        verify(old==details["choices"]["r21x_ridge"][t],"ridge decision",t)


def threshold(stream,level):
    signs=np.array(stream)>0
    active=abs(np.array(stream))>=level
    t=np.broadcast_to(np.arange(1,len(stream)+1)[:,None],active.shape)
    last=np.maximum.accumulate(t*active,axis=0)
    return np.vstack([[False,False],signs])[last,[0,1]].astype(int)


def calibration(details,settings,truth,diagnosis):
    for control,pair in settings["methods"].items():
        series=np.array(details["strength"][control])
        level=pair["edit"]["level"]
        action=threshold(series,level)
        declared=np.sign(series)*(abs(series)>=pair["claim"]["level"])
        voice="matched_"+control
        verify(action.tolist()==details["choices"][voice],voice,"edit")
        verify(declared.tolist()==details["strength"][voice],voice,"claim")
        if truth is None or control not in ("k0","k_withdraw1"):
            continue
        close=abs(abs(series)-level)<1e-12
        lower,upper=[threshold(series,level+d) for d in (-1e-12,1e-12)]
        diagnosis[control].update(dict(close=int(close.sum()),affected=int((lower!=upper).sum()),
              low_hits=int((lower==truth).sum()),high_hits=int((upper==truth).sum())))


def counts(details,truth,record):
    """Vectorize all 77 methods. Recover fixed-window endpoints from run lengths."""
    keys=sorted(details["choices"])
    decisions=np.array([details["choices"][k] for k in keys])
    verify(decisions.shape==(77,80,2) and np.isin(decisions,[0,1]).all())
    nrows=len(keys)
    changed=np.diff(decisions,axis=1,prepend=0)!=0
    count=lambda m:m.sum(axis=(1,2))
    totals={"n":np.full(nrows,160),"edits":count(changed)}
    if truth is not None:
        right=decisions==truth
        transition=np.diff(truth,axis=0,prepend=truth[:1])!=0
        steady=~transition
        steady[0]=False
        source=np.arange(80)[:,None]
        last=np.maximum.accumulate(np.where(transition,source,-100),axis=0)
        recover=source-last<7
        keep=(source-last>=14)&(source>=14)
        totals.update(hits=count(right),harm=count(changed&~right),benefit=count(changed&right),
                      steady=np.full(nrows,steady.sum()),steady_edits=count(changed&steady),
                      d7=np.full(nrows,recover.sum()),d7_hits=count(right&recover),
                      retain=np.full(nrows,keep.sum()),retain_hits=count(right&np.roll(right,14,axis=1)&keep))
    nonempty=np.array([k in details["strength"] for k in keys])
    signed=np.array([details["strength"].get(k,[[0,0]]*80) for k in keys])
    verify(np.isfinite(signed).all() and abs(signed).max()<=1.000000001)
    claimed=abs(signed)>=.5
    support=abs(signed)>1e-12
    run=np.lib.stride_tricks.sliding_window_view(np.sign(signed)*claimed,7,axis=1).sum(axis=-1)
    totals.update(scored=nonempty,claims=count(claimed),ever=count(claimed)>0,
                  persist=count(abs(run)==7)>0,resolved=count(support))
    if truth is not None:
        wrong=(signed>0)!=truth
        totals.update(wrong=count(wrong&claimed),resolved_wrong=count(wrong&support))
    for i,k in enumerate(keys):
        values=Counter(record["methods"][k])
        for index,arr in totals.items():
            verify(values[index]==int(arr[i]),k,index,values[index],int(arr[i]))
        if k in details["wealth"][0]:
            seq=np.array([state[k] for state in details["wealth"]])
            peak=float(seq.max())
            verify(abs(peak-values["test_peak"])<5.1e-10 and
                   values["test_ever"]==int(peak>=log(80)),k,"cross")
        if k in ("H","J"):
            verify(values["old_peak"]==details["prior"][k.lower()+"_peak"],k)
        verify(not (set(values)-set(totals)-{"test_peak","test_ever","old_peak"}),k)


def counterexample_gaps(scene,truth,choices,wealth,report):
    base=np.array(choices["k1"])
    instant=np.array(choices["adv_paired"])
    point=np.array(choices["k0"])
    prev=lambda x:np.vstack(([[0,0]],x[:-1]))
    switch=truth!=np.vstack((truth[:1],truth[:-1]))
    same=~switch
    same[0]=False
    for label,compared in (("k0",point),("k1",base)):
        different=instant!=compared
        report["comparison"][label].update(dict(
            disagreements=int(different.sum()),instant_wins=int((different&(instant==truth)).sum()),
            other_wins=int((different&(compared==truth)).sum())))
    for label,g in (("k0",point),("k1",base),("adv_paired",instant)):
        old=prev(g)
        error=g!=truth
        changed=g!=old
        stats=report["actions"][label]
        stats.update(dict(wrong=int(error.sum()),new_wrong=int((error&changed).sum()),
                    wrong_held=int((error&~changed).sum()),fixed=int((~error&changed).sum()),
                    stable_wrong=int((error&same).sum()),stable_wrong_held=int((same&error&~changed).sum()),
                    stable_changed_wrong=int((same&error&changed).sum()),
                    wrong_after_truth_switch=int((switch&error).sum())))
    for m in ("k1","k_raw1"):
        arr=np.array([day[m] for day in wealth])>=log(80.)
        context=arr.any(axis=2)
        touched=context.any(axis=0)
        first=context.argmax(axis=0)
        report["cross"][m].update(dict(people=int(touched.any()),contexts=int(touched.sum()),
            wrong_at_first_cross=sum(int(arr[first[c],c,1-truth[first[c],c]]) for c in np.where(touched)[0])))
    for c in range(2):
        events=np.where(switch[:,c])[0]
        for t,end in zip(events,[*events[1:],80]):
            horizon=min(7,int(end-t))
            before=(instant[t-1,c]==truth[t-1,c],base[t-1,c]==truth[t-1,c])
            group={(True,True):"both",(True,False):"instant_only",
                   (False,True):"k1_only",(False,False):"neither"}[before]
            tags=[group,"all",scene]
            if group=="both" and horizon==7:
                tags.append("both_full")
            for tag in tags:
                r=report["after"][tag]
                r.update(dict(changes=1,exposures=horizon))
                for label,predict in (("k1",base),("instant",instant)):
                    correct=predict[t:t+horizon,c]==truth[t:t+horizon,c]
                    r[label+"_hits"]+=int(correct.sum())
                    r[label+"_day0"]+=int(correct[0])
                    r[label+"_any"]+=int(correct.any())
                    r[label+"_last"]+=int(correct[-1])


def inspect_all(archive,folder,root):
    generator=root/"experiments/stability_world/stream.py"
    verify(sha256(generator.read_bytes().replace(b"\r\n",b"\n")).hexdigest()==
           "4c1290e4e2f4ff57333f43283ef246a43810a019d0794acc8e6f2666d56984ad")
    users=runpy.run_path(str(generator))["users"]
    settings=json.loads((root/"experiments/stability/thresholds.json").read_bytes())
    scale=Counter()
    probes={k:defaultdict(Counter) for k in ("actions","cross","after","thresholds","comparison")}
    observations,truths=set(),set()
    n=0
    for name in ("test","null"):
        ref=archive["target" if name=="test" else "null"]
        verify(json.loads((folder/name/"counts.json").read_bytes())==ref)
        for i,(record,source) in enumerate(zip(ref,users(name),strict=True)):
            uid,scene,days=source
            payload=json.loads((folder/name/f"{i:03}.json").read_bytes())
            verify(payload["summary"]==record and record["actor"]==uid and record["scene"]==scene)
            details=payload["details"]
            observed=[(m,q) for m,q,t in days]
            labels=[t for m,q,t in days]
            verify(hash_obj(details)==record["history"] and hash_obj(observed)==record["visible"]
                   and hash_obj(labels)==record["truth"])
            observations.add(record["visible"])
            truths.add(record["truth"])
            if name=="null":
                verify(all(y==(None,None) for y in labels))
                truth=None
            else:
                truth=np.array(labels)
                verify(np.isin(truth,[0,1]).all())
                counterexample_gaps(scene,truth,details["choices"],details["wealth"],probes)
            counts(details,truth,record)
            check_paths(list(encoded(observed)),details,scale)
            check_compare(observed,details,scale)
            calibration(details,settings,truth,probes["thresholds"])
            n+=1
    return dict(**probes,subjects=n,distinct_observed=len(observations),distinct_truth=len(truths),
                subject_method_records=n*77,opportunities=n*160,
                policy_forecasts=n*160*8,calibration_decisions=n*160*12,max_abs_error={k:float(f"{v:.3g}") for k,v in scale.items()})
