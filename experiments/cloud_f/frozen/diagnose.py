"""Post-freeze descriptive analysis. No tuning."""
import sys, csv, json
from pathlib import Path
from collections import Counter
from score import Ledger, Event


def failures(data,out,split):
    lines=(data/(split+'.jsonl')).read_text().splitlines()
    counts=Counter()
    examples={}
    with (out/(split+'.csv')).open() as f:
        for line in csv.DictReader(f):
            who=int(line['actor'])
            t=int(line['day'])//4
            if not t:
                events=json.loads(lines[who])
                db=Ledger()
            r=events[t]
            if r['delete'] is not None:
                db.erase(r['delete'])
            if r['event']:
                db.add(Event(*r['event']))
            q=r['query']
            d=db.decide(*q)
            if d.action!=line['F1']:
                raise AssertionError('mismatch')
            for tag,other in [('scope','exact'),('window','F0'),('risk','F1noRisk'),('vs_pool','pool'),('vs_near','near')]:
                if d.action==line[other]:
                    continue
                outcome='fix' if d.action==line['target'] else 'harm' if line[other]==line['target'] else 'both_wrong'
                name=tag+'_'+outcome
                counts[name]+=1
                if name not in examples:
                    examples[name]=dict(actor=who,query=q,expected=line['target'],F1=d.action,
                                        alternative=line[other],edges=d.edges,
                                        evidence=[vars(db._rows[i]) for i in d.read])
    return dict(counts=counts,examples=examples)


if __name__=='__main__':
    print(json.dumps({s:failures(Path(sys.argv[1]),Path(sys.argv[2]),s)
                      for s in ['seal','ood']},indent=2))
