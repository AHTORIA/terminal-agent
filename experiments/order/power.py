"""Artificial diagnostic: null crossing is useful only with positive power.

A position-only response process is a negative control. An entirely
exogenous alternating layout is mixed with fixed position and daily effects.
Strong preference changes response odds by exp(+-1.25), weak by exp(+-0.3).
No live observation or intervention is involved.
"""
from argparse import ArgumentParser
from functools import cache
from math import exp, log
from pathlib import Path
from random import Random

from methods import Model, PairFilter, RelativeFilter, Row, evidence, ROOT
from core.relative import condition
from evaluate import save, digest

LAYOUT = ((0,0),(0,1),(1,0),(1,1))
REVERSE = ((0,1),(0,0),(1,1),(1,0))
M = Model()
SCENARIOS = {"position_fixed":None, "position_balanced":0.,
             "weak":.30, "strong":1.25, "concealed":1.25}


@cache
def observe(layout,signs):
    cues = tuple((y,(i,),i) for i,y in enumerate(signs))
    row=Row(evidence(layout,cues),signs)
    return row,condition(M,row.block,row.signs)


def trace(group, rng, horizon):
    beta=SCENARIOS[group]
    h,j=RelativeFilter(M),PairFilter(M)
    high=rng.random()<.5
    times=[None,None]
    for day in range(horizon):
        high ^= rng.random()<.12
        layout = LAYOUT if day%2==0 or group in ("position_fixed","concealed") else REVERSE
        if beta is None:
            # Same loop and random variates as R17's position_effect.
            signs=tuple(rng.random()<p for p in (.75,.25,.75,.25))
        else:
            def agree(pos,c,a):
                offset = (.7 if high else -.7) + (1.1 if pos%2==0 else -1.1)
                return 1./(1.+exp(-offset-(beta if c==a else -beta)))
            signs=tuple(rng.random()<agree(pos,c,a) for pos,(c,a) in enumerate(layout))
        row,x=observe(layout,signs)
        h.update(x)
        j.add(row)
        for k,v in enumerate((h.log_e,j.log_e)):
            if v>=log(20) and times[k] is None:
                times[k]=day+1
    return [*times,j.informative_pairs,round(h.maximum_log_e,8),round(j.peak_log_e,8)]


def trial(out, people=1000, seed=1729, horizon=60):
    summaries={}
    for name in SCENARIOS:
        rng=Random(seed)
        rows=[trace(name,rng,horizon) for _ in range(people)]
        info=dict(h=sum(t[0] is not None for t in rows),
                  j=sum(t[1] is not None for t in rows),
                  h_only=sum(t[0] is not None and t[1] is None for t in rows),
                  j_only=sum(t[1] is not None and t[0] is None for t in rows),
                  information=round(sum(t[2] for t in rows)/people,4),sha=digest(rows))
        summaries[name]=info
        save(out/(name+".json"),rows)
        print(name,info,flush=True)
    save(out/"summary.json",dict(seed=seed,horizon=horizon,people=people,threshold=20,
                                 scenarios=summaries,kind="artificial diagnostic"))


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--out",required=True,type=Path)
    args=cli.parse_args()
    if args.out.resolve().is_relative_to(ROOT):
        cli.error("Keep raw simulations outside the source tree")
    trial(args.out)
