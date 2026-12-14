"""Finite one-logit perturbations on public development rows only.

For each observation take the worst result across all individual up/down
perturbations. No probability model or extra unit is implied.
"""
from collections import defaultdict
from pathlib import Path
import statistics
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from diagnose import pinned, public
from rival import select


def sensitivity(api,obs,cross,gold,delta):
    n=len(cross)
    tested=set()
    for i in range(n):
        for sign in (-1,1):
            adjusted=cross.copy()
            adjusted[i]+=delta*sign
            tested.add(tuple(select(obs,None,adjusted,None)))
    scores=[api.score(api.normalize(list(s),n),gold) for s in tested]
    return dict(robust_strict=min(v["strict"] for v in scores),
                robust_exact=min(v["exact"] for v in scores),
                any_forbidden=max(v["forbidden"] for v in scores),
                any_boundary=max(v["boundary"] for v in scores))


def main():
    pinned()
    api,samples=public()
    for d in (1.,3.):
        units=defaultdict(lambda:defaultdict(list))
        for (obs,cross),item in zip(samples,api.dev(),strict=True):
            g=item["gold"]
            v=sensitivity(api,obs,cross,g,d)
            units[g["track"]][g["unit"]].append(v)
        for track,groups in units.items():
            result={k:statistics.mean(statistics.mean(x[k] for x in rows) for rows in groups.values())
                    for k in v}
            print(track,d,result)


if __name__=="__main__":
    main()
