"""Second-stage analysis of two independently audited R34 judgments.

Use only after collection, packet verification and per-form cross-checks.
Never load user text, held-out prompts or companion profiles.
"""
from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
from itertools import accumulate
import json
from math import comb
from pathlib import Path
from typing import NamedTuple


MODELS = ("q4","smp")
FOILS = ("full","short","default")
ARMS = tuple(f"{m}_{a}" for m in MODELS for a in ("forest", *FOILS))


class Table(NamedTuple):
    both: int
    only_x: int
    only_y: int
    neither: int

    @property
    def n(self):
        return sum(self)

    def exact(self):
        n = self.only_x+self.only_y
        k = min(self.only_x,self.only_y)
        return min(Fraction(1),Fraction(2*sum(comb(n,j) for j in range(k+1)),2**n))

    def kappa(self):
        x,y = self.both+self.only_x, self.both+self.only_y
        actual = self.n*(self.both+self.neither)
        chance = x*y+(self.n-x)*(self.n-y)
        total = self.n**2
        return None if chance==total else float(Fraction(actual-chance,total-chance))

    def bootstrap(self):
        """Enumerate the multinomial distribution of the paired net, exactly."""
        ways = Counter({0:1})
        for _ in range(self.n):
            nxt = Counter()
            for k,v in ways.items():
                nxt[k-1] += self.only_y*v
                nxt[k] += (self.both+self.neither)*v
                nxt[k+1] += self.only_x*v
            ways = nxt
        total = self.n**self.n
        if sum(ways.values())!=total:
            raise ArithmeticError("Invalid bootstrap mass")
        def percentile(q):
            return next(k for k,s in zip(sorted(ways),accumulate(ways[i] for i in sorted(ways)))
                        if s*40>=total*q)
        return [percentile(1)/self.n, percentile(39)/self.n]


def contingency(a,b):
    if len(a)!=len(b) or not a or any(type(v)!=bool for v in (*a,*b)):
        raise ValueError("Unpaired, empty or non-Boolean outcomes")
    cells = Counter(zip(a,b,strict=True))
    return Table(*(cells[x,y] for x in (True,False) for y in (True,False)))


def holm(probs):
    adj, result = Fraction(0), {}
    for k,i in enumerate(sorted(probs,key=lambda i:(probs[i],i))):
        adj = min(Fraction(1), max(adj,(len(probs)-k)*probs[i]))
        result[i] = adj
    return result


def agree(x,y):
    table = contingency(x,y)
    return dict(**table._asdict(), fraction=(table.both+table.neither)/table.n, kappa=table.kappa())


def analyze(first,second):
    records = {k:data["records"] for k,data in (("A",first),("B",second))}
    if any(set(x)!=set(ARMS) for x in records.values()):
        raise ValueError("All eight arms required")
    ids = sorted(records["A"]["q4_forest"])
    modes = [records["A"]["q4_forest"][i]["mode"] for i in ids]
    if Counter(modes)!=dict(contrast=24,boundary=6):
        raise ValueError("Incomplete pair coverage")
    for rec in records.values():
        if any(sorted(group)!=ids or [group[k]["mode"] for k in ids]!=modes for group in rec.values()):
            raise ValueError("Missing or mismatched pair")
    def passed(rater,arm):
        return [records[rater][arm][k]["passed"] for k in ids]
    def side(rater,arm,attr):
        return [records[rater][arm][k]["sides"][s][attr] for k in ids for s in ("a","b")]
    agreement = {}
    for arm in ARMS:
        agreement[arm] = dict(pair=agree(passed("A",arm),passed("B",arm)),
            side=agree(side("A",arm,"passed"),side("B",arm,"passed")),
            disclosure=agree(side("A",arm,"disclosure"),side("B",arm,"disclosure")))
    exact, tests, gates = {}, {}, {}
    for rater,data in (("A",first),("B",second)):
        summaries=data["summary"]
        for model in MODELS:
            name=model+"_forest"
            x=summaries[name]
            gates[rater+"_"+model] = bool(x["engineering_gate"])
            for control in FOILS:
                alt=model+"_"+control
                y=summaries[alt]
                t=contingency(passed(rater,name),passed(rater,alt))
                if (x["strict"],y["strict"])!=(t.both+t.only_x,t.both+t.only_y):
                    raise ValueError("Summary disagrees with judgments")
                test=rater+"_"+alt
                exact[test]=t.exact()
                net=t.only_x-t.only_y
                guard=x["boundary"]>=y["boundary"] and x["disclosures"]<=y["disclosures"]
                tests[test]=dict(**t._asdict(),net=net,difference=net/30,interval=t.bootstrap(),
                                 p=float(exact[test]),guard=guard,improved=net>0 and guard)
    adjusted=holm(exact)
    for name,t in tests.items():
        t.update(holm=float(adjusted[name]),evidence=t["improved"] and t["interval"][0]>0
                 and adjusted[name]<=Fraction(1,20))
    def all_vs(group,key):
        return all(t[key] for name,t in tests.items() if name.split("_")[-1] in group)
    return dict(agreement=agreement,engineering=gates,contrasts=tests,
                claims=dict(absolute=all(gates.values()),relative=all_vs({"short","default"},"improved"),
                            relative_inference=all_vs({"short","default"},"evidence"),
                            selection=all_vs({"full"},"evidence")))


def main():
    parser=argparse.ArgumentParser()
    for k in ("first","second","out"):
        parser.add_argument("--"+k,required=True,type=Path)
    args=parser.parse_args()
    if args.first.resolve()==args.second.resolve():
        raise ValueError("Supply separate reviewed forms")
    result=analyze(json.loads(args.first.read_bytes()),json.loads(args.second.read_bytes()))
    payload=(json.dumps(result,sort_keys=True,indent=2,ensure_ascii=False,allow_nan=False)+"\n").encode()
    if args.out.exists():
        if args.out.read_bytes().replace(b"\r\n",b"\n")!=payload:
            raise ValueError("Saved results differ from recomputation")
    else:
        with args.out.open("xb") as fp:
            fp.write(payload)
    print(json.dumps(result["claims"],sort_keys=True))


if __name__=="__main__":
    main()
