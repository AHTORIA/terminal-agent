"""Factorial adversarial probes. Independent interval oracle, same user, one pair."""
from test_policy import E, Session
from itertools import product
from collections import Counter
import json


def audit():
    count=Counter()
    for day,cell,removed,ban,deny,ask,permit,past,key in product(
            range(0,13),range(2),range(8),[0,1],[0,1],[False,True],[False,True],[False,True],range(5)):
        s=Session()
        rows=[E(0,1,0,'L','A'),E(1,3,0,'A','L'),E(2,5,0,'L','A',8),
              E(3,6,0,'A','L',private=True),E(4,9,0,'A','',11)]
        for e in rows:
            s.ingest(e)
            if removed>>e.id&1:
                s.erase(e.id)
                s.ingest(e)
        if ban: s.ban('A')
        if deny: s.deny()
        event=rows[key]
        known=key<3 and not (removed>>key&1) and day>=event.day
        active=2 if 5<=day<8 and not removed&4 else (
            1 if day>=3 and not removed&2 else 0 if day>=1 and not removed&1 else -1)
        current=known and key==active and not cell and not ban and not (key==1 and 9<=day<11)
        expected=not deny and ask and permit and (known if past else current)
        value=s.mention(key,day,cell,requested=ask,consent=permit,past=past)
        if bool(value)!=expected or value and value!=(
                'past' if past else 'current',key,event.day,0,event.win+event.lose):
            raise AssertionError((event,day,removed,value,expected))
        count['cases']+=1
        count['allowed']+=expected
        count['retained_but_no_current_claim']+=known and not current
    print(json.dumps(count,indent=2))


if __name__=='__main__':
    audit()
