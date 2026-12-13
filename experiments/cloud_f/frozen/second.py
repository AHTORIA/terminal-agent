from score import Ledger, Event, interval
from world import actor
from collections import Counter
import json


def examples(seed,shift):
    db=Ledger()
    for r in actor(seed,shift):
        if r['delete'] is not None:
            db.erase(r['delete'])
        if r['event']:
            db.add(Event(*r['event']))
        q=r['query']
        day,c,menu,veto,temp,use=q
        f,exact,near=[db.decide(*q,method=m).action for m in ['F1','exact','near']]
        options=set(menu)-{veto}
        margin=2
        if near in ('L','R','A') and temp not in options and len(options)>1:
            scores=dict.fromkeys(options,0.)
            mass=0
            for e in db._rows.values():
                if e.win in options and e.lose in options:
                    w=2**((e.day-day)/24)*(4 if e.cell==c else 1)
                    scores[e.win]+=w
                    scores[e.lose]-=w
                    mass+=w
            top=sorted(scores.values(),reverse=True)
            margin=(top[0]-top[1])/mass
        yield f,exact,near,margin,r['label'] if use else '-'


def calibrate():
    rows=[(f,n,m) for i in range(731,795) for f,_,n,m,_ in examples(i,False)]
    target=sum(f=='?' for f,n,m in rows)
    return min((i/100 for i in range(101)),
               key=lambda t:abs(sum(n=='?' or m<t for f,n,m in rows)-target))


def evaluate(start,shift,t):
    counts=Counter()
    delta=[]
    for seed in range(start,start+200):
        before=counts['F_wrong']-counts['select_wrong']
        for f,x,n,m,y in examples(seed,shift):
            s='?' if m<t else n
            for k,a in [('F',f),('select',s),('near',n),('exact',x)]:
                counts[k+'_ask']+=a=='?'
                counts[k+'_wrong']+=a!=y and a!='?'
                counts[k+'_correct']+=a==y
                counts[k+'_cost']+=(a!=y)*(.25 if a=='?' else 1)
            counts['repair']+=f==y and x!=y
            counts['harm']+=f!=y and x==y
        delta.append((counts['F_wrong']-counts['select_wrong']-before)/60)
    return dict(counts,wrong_delta=interval(delta))


if __name__=='__main__':
    t=calibrate()
    print(json.dumps(dict(threshold=t,stable=evaluate(550000,False,t),
                          shift=evaluate(650000,True,t)),indent=2))
