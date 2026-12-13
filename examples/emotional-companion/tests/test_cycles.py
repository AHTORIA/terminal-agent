"""Finite two-way conditioning, marginal recovery and independent enumeration."""
from itertools import product
from math import exp, fsum, prod
import unittest

from core.credit import Block, Cue, Link, Model
from core.cycles import EMPTY, PairFilter, RATES, Row, channels, rearrangements


def construct(signs, side=0, fixed=False):
    links = ((0,1,0),(1,1,0))[side]
    cues = []
    for j,yes in enumerate(signs):
        edges=[]
        for i, a in enumerate(links):
            if fixed and i!=j:
                continue
            w = .8 if fixed else .6 if i==j else .1
            val = tuple(1.5 if (a==action)==yes else .5 for action in (0,1))
            edges.append(Link(i,w,val,val[::-1]))
        cues.append(Cue(.2,tuple(edges)))
    return Row(Block((0,1,0),tuple(cues)),signs)


def all_signs(n):
    return product([False,True],repeat=n)


class TwoWays(unittest.TestCase):
    def test_every_configuration_and_null_odds(self):
        m=Model()
        for n1,n2 in ((3,3),(3,2),(2,0)):
            rows,reference={},{}
            for a,b in product(all_signs(n1),all_signs(n2)):
                left,right=construct(a),construct(b,1)
                ch=channels(m,left,right,(1.7,.4,2.))
                rows[a,b]=ch
                reference[a,b]=tuple(x*y for x,y in zip(
                    m.compile(left.block).value,m.compile(right.block).value))
            for rate in RATES:
                for j in range(len(m.profiles)):
                    self.assertAlmostEqual(sum(c.emission(*rate)[j] for c in rows.values()),1.,places=11)
            for j in range(len(m.profiles)):
                z=fsum(v[j] for v in reference.values())
                for key,value in reference.items():
                    self.assertAlmostEqual(rows[key].emission(0,0)[j],value[j]/z,places=12)

    def test_joint_nuisance_cancels_and_bets_average_one(self):
        m=Model()
        # Deliberately independent enumeration of the fiber by equal margins.
        group = {}
        for a,b in product(all_signs(3),repeat=2):
            left,right=construct(a),construct(b,1)
            ch=channels(m,left,right)
            columns=tuple(x+y for x,y in zip(a,b))
            bias=exp(2.3*sum(a)-3.2*sum(b)-.5*columns[0]+1.1*columns[1]-1.9*columns[2])
            raw=tuple(x*y*bias for x,y in zip(m.compile(left.block).value,m.compile(right.block).value))
            group.setdefault((sum(a),sum(b),columns),[]).append((ch,raw))
        for g, entries in group.items():
            for j in range(len(m.profiles)):
                z=sum(row[j] for _,row in entries)
                for ch,row in entries:
                    self.assertEqual(ch.support,len(entries))
                    self.assertAlmostEqual(ch.within[j],row[j]/z,places=11)
                self.assertAlmostEqual(sum(ch.within[j]*ch.support for ch,_ in entries)/len(entries),1.)

    def test_singletons_and_preview_do_not_change_the_bet(self):
        m=Model()
        first,second=PairFilter(m),PairFilter(m)
        for i,(x,y) in enumerate(product(all_signs(2),repeat=2)):
            a,b=construct(x),construct(y,1)
            peak=first.peak_log_e
            first.add(a)
            preview=first.forecast(0)
            self.assertEqual(first.forecast(0),preview)
            self.assertAlmostEqual(first.forecast(0,(1.,1.))[0],second.forecast(0,(1.,1.))[0])
            self.assertEqual(first.peak_log_e,peak)
            first.add(b)
            second.add(a)
            second.add(b)
            self.assertEqual(first.forecast(1),second.forecast(1))
            self.assertEqual(first.log_e,second.log_e)
            self.assertEqual(first.pairs,i+1)
            self.assertAlmostEqual(sum(first.mixture_weights()),1.)
        first.add(EMPTY)
        first.add(EMPTY)
        self.assertEqual(first.log_e,second.log_e)

    def test_fixed_order_is_uninformative_even_when_swaps_exist(self):
        m=Model()
        f=PairFilter(m)
        for _ in range(16):
            f.add(construct((True,False,True),fixed=True))
            f.add(construct((False,True,False),fixed=True))
        self.assertEqual(f.variable_pairs,16)
        self.assertEqual(f.informative_pairs,0)
        self.assertAlmostEqual(f.log_e,0.,places=11)
        for c in (0,1):
            self.assertAlmostEqual(f.forecast(c,(1.,1.))[0],.5,places=12)

    def test_unsupported_shape(self):
        with self.assertRaises(ValueError):
            Row(Block((0,)*6),())
        with self.assertRaises(ValueError):
            Row(Block(()),(True,))
        with self.assertRaises(ValueError):
            PairFilter(Model()).add(Row(Block((0,),(Cue(.5,(Link(0,.5,(1.,1.)),)),)),(True,)))


if __name__ == "__main__":
    unittest.main()
