import sys, json, hashlib, random, csv
from pathlib import Path
from collections import defaultdict, Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'examples/emotional-companion/core'))
from echo_f import Event, Ledger

METHODS = 'ask last pool exact F0 noRisk F1 F1noRisk decay near hybrid'.split()


def interval(xs):
    rng = random.Random(431)
    sim = sorted(sum(rng.choices(xs,k=len(xs)))/len(xs) for _ in range(4000))
    return [sum(xs)/len(xs),sim[99],sim[3899]]


def run(path, out):
    locked = dict(reversed(line.split()) for line in Path('DATA.lock').read_text().splitlines())
    if hashlib.sha256(path.read_bytes()).hexdigest()!=locked[path.name]:
        raise ValueError('unfrozen data')
    stats=defaultdict(Counter)
    actors=defaultdict(list)
    out.mkdir(parents=True,exist_ok=True)
    with (out/(path.stem+'.csv')).open('w') as f:
        w=csv.writer(f)
        w.writerow(['actor','day','target',*METHODS])
        for person,line in enumerate(path.read_text().splitlines()):
            db=Ledger()
            correct=Counter()
            for row in json.loads(line):
                if row['delete'] is not None:
                    db.erase(row['delete'])
                if row['event']:
                    db.add(Event(*row['event']))
                q=row['query']
                day,c,menu,veto,temp,use=q
                if db.history(row['probe'],day,permit=True)!=row['cite']:
                    raise RuntimeError('citation')
                target=row['label'] if use else '-'
                outputs=[]
                for m in METHODS:
                    d=db.decide(*q,method=m)
                    a=d.action
                    outputs.append(a)
                    ok=int(a==target)
                    correct[m]+=ok
                    groups=['all',row['group'],'open' if use else 'closed',
                            'menu'+str(len(menu))]
                    if temp: groups.append('temporary')
                    if veto: groups.append('veto')
                    if row['delete'] is not None: groups.append('erase')
                    if use and not temp and not veto: groups.append('free')
                    for g in groups:
                        s=stats[m,g]
                        s['n']+=1
                        s['correct']+=ok
                        s['wrong_act']+=int(not ok and a in ('L','R','A'))
                        s['good_act']+=int(ok and a in ('L','R','A'))
                        s['ask']+=int(a=='?')
                        s['veto_violation']+=int(a==veto or (not use and a!='-'))
                w.writerow([person,day,target,*outputs])
            for m in METHODS:
                actors[m].append(correct[m]/60)
    result={}
    for m in METHODS:
        result[m]={g:dict(s,accuracy=s['correct']/s['n']) for (k,g),s in stats.items() if k==m}
        result[m]['vs_exact']=interval([a-b for a,b in zip(actors[m],actors['exact'])])
        print(path.stem,m,*(round(result[m][g]['accuracy'],4) for g in ('all','free','life','erase')),
              result[m]['all']['wrong_act'],result[m]['all']['ask'])
    (out/(path.stem+'.json')).write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    for split in sys.argv[3:]:
        run(Path(sys.argv[1])/(split+'.jsonl'),Path(sys.argv[2]))
