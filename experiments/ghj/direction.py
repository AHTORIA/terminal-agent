"""Check decision changes, evidence and data coverage without inventing a null label."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from math import log
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from recount import ROOT, population, read, require, save, sources
from methods import measure
from feedback_order.comparator import measure as other
from feedback_order.comparator import KEYS

TRACK = ("G","H","mix","J","pair","pair_H","pair_G",*KEYS)
GROUPS = ("test","ood","bias-ood","order-ood","null")


def direction(values,days,cut,null):
    out=Counter(cases=2*len(days),above=0,entered=0,exited=0,direct=0,reversed=0,
                repeated_reversal=0,people=1,ever=0)
    if not null:
        out["right"]=0
    for c in range(2):
        old=last=flips=0
        for t,signal in enumerate(values):
            new=1 if signal[c]>=cut else -1 if signal[c]<=-cut else 0
            if new:
                out["ever"]=1
                out["above"]+=1
                if not null:
                    out["right"]+=int((new>0)==days[t][2][c])
                if last and new!=last:
                    flips+=1
                last=new
            if new and not old:
                out["entered"]+=1
            if old and not new:
                out["exited"]+=1
            if old*new<0:
                out["direct"]+=1
            old=new
        out["reversed"]+=flips
        out["repeated_reversal"]+=int(flips>=2)
    return out


def recovery(values,days):
    out=Counter()
    for c in range(2):
        latest=None
        for t,(_,_,target) in enumerate(days):
            ok=int(target[c]==values[t][c])
            if t and target[c]!=days[t-1][2][c]:
                latest=t
            elif t:
                out["stable"]+=1
                out["stable_edits"]+=int(values[t-1][c]!=values[t][c])
            if latest is not None and t-latest<=7:
                # Censor the old transition if another one intervenes.
                key="d"+str(t-latest)
                out[key+"_n"]+=1
                out[key+"_ok"]+=ok
            if t>=len(days)-7:
                out["last7_n"]+=1
                out["last7_ok"]+=ok
    return out


def coverage(observed):
    out=Counter(people=1,sessions=len(observed),moves=0,silent=0,absent=0,two=0,linked_both=0,
                no_link=0,ambiguous=0,cues=0)
    for moves,cues in observed:
        out["moves"]+=len(moves)
        out["cues"]+=len(cues)
        out["no_link"]+=sum(not s for _,s,_ in cues)
        out["ambiguous"]+=sum(len(s)>1 for _,s,_ in cues)
        out["silent"]+=int(not cues)
        for c in (0,1):
            acts={a for k,a in moves if k==c}
            linked={moves[src[0]][1] for _,src,_ in cues if len(src)==1 and moves[src[0]][0]==c}
            out["absent"]+=int(not acts)
            out["two"]+=int(len(acts)==2)
            out["linked_both"]+=int(len(linked)==2)
    return out


def panel(where,name):
    null=name=="null"
    data=read(where/(name+"-choices.json"))
    pos=data["rounds"].index("19")
    start=sum(len(data["panels"][r]["methods"]) for r in data["rounds"][:pos])
    keys=data["panels"]["19"]["methods"]
    summaries=defaultdict(Counter)
    reports=defaultdict(lambda:defaultdict(Counter))
    for (actor,group,days),(pool,codes) in zip(population(name),data["records"],strict=True):
        obs=tuple((a,c) for a,c,_ in days)
        actions,confidence,metadata=measure(obs)
        external,signals,information=other(obs)
        actions.update(external)
        confidence.update(signals)
        visible=coverage(obs)
        visible.update({k:metadata[k] for k in ("pairs","variable","informative")})
        visible.update(j_crossed=int(metadata["j_peak"]>=log(20)),
                       h_crossed=int(metadata["h_peak"]>=log(20)))
        for g in ("all",group):
            summaries[g].update(visible)
        for k in TRACK:
            require(pool[codes[start+keys.index(k)]]=="".join(str(2*a+b) for a,b in actions[k]),"Action drift")
            slot=Counter(changes=sum(x!=y for p,q in zip(actions[k],actions[k][1:])
                                     for x,y in zip(p,q)),days_with_next=2*(len(obs)-1))
            if k in information:
                slot["zero_information"]=sum(v<=1.e-12 for p in information[k] for v in p)
            if not null:
                slot.update(recovery(actions[k],days))
            cuts=(2.,3.) if k in signals else (.8,.9)
            for i,cut in enumerate(cuts):
                values=direction(confidence[k],days,cut,null)
                slot.update({("primary_" if not i else "second_")+key:v for key,v in values.items()})
            for g in ("all",group):
                reports[g][k].update(slot)
    return dict(split=name,kind="synthetic",null=null,coverage=summaries,methods=reports)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--release",action="store_true",required=True)
    parser.add_argument("--results",type=Path,default=ROOT/"results/ghj")
    args=parser.parse_args()
    require(read(ROOT/"results/r19/freeze.json")["sources"]==sources(),"Changed inference")
    for name in GROUPS:
        report=panel(args.results,name)
        save(args.results/(name+"-direction.json"),report)
        print(name,report["coverage"]["all"],flush=True)
