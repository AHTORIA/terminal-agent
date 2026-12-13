"""Explicit null and negative-control stress test for the within-day e-process."""
from __future__ import annotations

from argparse import ArgumentParser
from functools import cache
from itertools import product
from math import comb, log
from pathlib import Path
from random import Random
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from predict import Model, RelativeFilter, evidence
from core.relative import condition
from evaluate import save

LAYOUT = ((0,0),(0,1),(1,0),(1,1))
M = Model()


@cache
def compile_e(signs):
    rows = tuple((y,(i,),i) for i,y in enumerate(signs))
    return condition(M,evidence(LAYOUT,rows),signs)


def exact():
    # With prior and a nonuniform predictor, enumerate every allocation
    # of a fixed number of positive reactions and check conditional mean 1.
    f = RelativeFilter(M)
    means = []
    for sign in (None,(True,False,False,False),(True,False,True,False)):
        if sign:
            f.update(compile_e(sign))
        for n in range(5):
            values = [sum(p*q for p,q in zip(f.mixture(),compile_e(s).given_count))*comb(4,n)
                      for s in product([False,True],repeat=4) if sum(s)==n]
            means.append(sum(values)/len(values))
    error = max(abs(v-1) for v in means)
    if error > 1e-12:
        raise ArithmeticError(error)
    return error


def trial(seed=1729, people=1000, horizon=60):
    """No true action preference. Identical action ordering can reveal position."""
    counts, traces = {}, []
    for group in ("common_mood","position_effect","random_signs","constant_sign"):
        crossing, mean, last = 0, 0., 0.
        rng = Random(seed)
        for i in range(people):
            t = RelativeFilter(M)
            high = rng.random() < .5
            first = None
            for day in range(1,horizon+1):
                high ^= rng.random() < .12
                if group == "position_effect":
                    # A recurring order effect creates a spurious preference.
                    # This explicitly violates conditional exchangeability.
                    signs = tuple(rng.random() < p for p in (.75,.25,.75,.25))
                elif group == "constant_sign":
                    signs = (high,)*4
                else:
                    p = (.9 if high else .1) if group=="common_mood" else .5
                    signs = tuple(rng.random()<p for _ in range(4))
                t.update(compile_e(signs))
                if first is None and t.log_e >= log(20):
                    first = day
            crossing += first is not None
            mean += t.maximum_log_e
            last += t.log_e
            traces.append([group,i,first,round(t.maximum_log_e,8),round(t.log_e,8)])
        counts[group] = dict(crossing=crossing,n=people,mean_log_peak=round(mean/people,8),
                             mean_log_final=round(last/people,8))
    return dict(synthetic=True,seed=seed,people=people,horizon=horizon,threshold=20,
                max_exact_error=exact(),results=counts), traces


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    summary,traces=trial()
    print(summary)
    save(args.out/"summary.json",summary)
    save(args.out/"traces.json",traces)
