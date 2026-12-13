"""Finite enumeration and synthetic randomized checks for anonymous overlap.

No benchmark data, labels, model dependencies or other project imports.
"""
from __future__ import annotations

from collections import defaultdict
from itertools import product
from pathlib import Path
from random import Random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from joint import context, transition
from measures import paired, rate


def table(x, changed):
    scores = x if changed else [min(q, 1) + (q==3) for q in x]
    return tuple(scores.count(k) for k in range(4 if changed else 3))


def fixture(rng):
    """A binary or ternary 14-axis matrix fabricated for this check."""
    arities = [2]*10 + [3]*4
    rng.shuffle(arities)
    kinds = [n for n in arities for _ in range(2)]
    domains = [i for i in range(0,28,2) if rng.randrange(2)]
    final = []
    for i,n in enumerate(arities):
        v = rng.randrange(n)
        final.extend((v,(v+1)%n if 2*i in domains else v))
    changed = rng.sample(range(28), 5)
    original = [(final[i]+1)%kinds[i] for i in changed]
    sizes = [kinds[i] for i in changed]+kinds
    labels = original + final
    predictions, order_hits, trials = {}, {}, {}

    def counts(bits):
        return dict(psa=[sum(bits[5:]),28], pre=[sum(bits[:5]),5],
                    cs=[sum(bits[i+5]*bits[i+6] for i in domains), len(domains)],
                    pet=[sum(bits[k]*bits[i+5] for k,i in enumerate(changed)), 5])

    for order in ("forward","reverse"):
        pred = [rng.choice((v,v,rng.randrange(-1,n),rng.randrange(n))) for n,v in zip(sizes,labels)]
        hits = [int(x==y) for x,y in zip(pred,labels)]
        all_counts = counts(hits)
        metrics = dict(counts=all_counts, invalid=pred.count(-1),
            auxiliary=dict(e3_cellwise=rate(sum(hits[i+5]+hits[i+6] for i in domains),2*len(domains)),
                           e4_cellwise=(sum(hits[:5])+sum(hits[i+5] for i in changed))/10))
        for name in ("psa","cs","pet"):
            metrics[name] = rate(*all_counts[name])
        trials[order] = dict(choices=pred, metrics=metrics)
        predictions[order], order_hits[order] = pred, hits
    common = [a*b for a,b in zip(*order_hits.values())]
    expected = {k:pair[0] for k,pair in counts(common).items()}
    expected["changed_post"] = sum(common[i+5] for i in changed)
    expected["other_final"] = sum(common[5:])-expected["changed_post"]
    row = dict(outcomes=trials, order_sensitive=sum(a!=b for a,b in zip(*predictions.values())))
    return row, counts(common), expected


class AnonymousCoupling(unittest.TestCase):
    def test_every_three_pair_response_matrix(self):
        for changed in (False, True):
            oracle = defaultdict(set)
            for n in range(4):
                for x in product(range(4), repeat=2*n):
                    f, r = x[:n], x[n:]
                    shared = [a & b for a,b in zip(f,r)]
                    both = shared.count(3)
                    pre = sum(q>=2 for q in shared)
                    post = sum(q%2 for q in shared)
                    margin = table(f,changed), table(r,changed)
                    oracle[margin].add((both,pre,post) if changed else (both,pre+post))
            for key, outcomes in oracle.items():
                self.assertEqual((transition if changed else context)(*key), outcomes, key)

    def test_valid_reports_contained_even_when_pair_families_overlap(self):
        rng = Random(20261214)
        for _ in range(1000):
            row, joint, expected = fixture(rng)
            plain = paired(row)
            exact = paired(dict(row, both_orders=joint))
            self.assertEqual(plain["aggregate_only"], exact["aggregate_only"])
            for k,truth in expected.items():
                for result in (plain, exact):
                    lo, hi = result["robust"][k]
                    self.assertLessEqual(lo,truth)
                    self.assertGreaterEqual(hi,truth)
                    if k in joint:
                        self.assertEqual(exact["robust"][k], [truth,truth])
                        low, high = result["unlinked"][k]
                        self.assertLessEqual(low,lo)
                        self.assertGreaterEqual(high,hi)

    def test_impossible_joint_even_with_plausible_margins(self):
        # There are two changed canonical predictions, and each order scored
        # 15. A different E3 count implies a different set of correct cells.
        # Even though one-order counts alone allow 15, both cannot share 15.
        def trial(alt):
            choices = [0]*33
            if alt:
                choices[-2:] = [1,1]
            return dict(choices=choices,metrics=dict(invalid=0, psa=15/28, pet=0., cs=0.,
                counts=dict(psa=[15,28],pre=[3,5],cs=[0,3],pet=[0,5]),
                auxiliary=dict(e3_cellwise=(2+alt)/6,e4_cellwise=.4)))
        row = dict(order_sensitive=2,outcomes=dict(forward=trial(0),reverse=trial(1)))
        measured = paired(row)
        self.assertEqual(measured["unlinked"]["psa"],[14,15])
        self.assertEqual(measured["robust"]["psa"],[14,14])
        expected = dict(psa=[15,28],pre=[3,5],cs=[0,3],pet=[0,5])
        with self.assertRaisesRegex(ValueError, "No aggregate coupling"):
            paired(dict(row,both_orders=expected))


if __name__ == "__main__":
    unittest.main()
