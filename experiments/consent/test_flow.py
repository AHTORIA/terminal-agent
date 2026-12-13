"""Independent enumeration on short hand-made histories, no world or policy imports."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"examples/emotional-companion/core"))
from source_flow import Flow, Reaction, Exposure


def exact(history,observations,lag,gamma,hint,bet):
    """Enumerate paths (including illegal ones) before conditioning on capacity."""
    t=len(history)
    sums=[F(0)]*8
    low=[F(10**10)]*4
    total=F(0)
    for owners in product(*(r.sources for r in observations)):
        days=[[] for _ in range(t)]
        prob=F(1)
        for owner,r in zip(owners,observations):
            days[owner].append(1 if r.positive else -1)
            n=len(r.sources)
            if n==1 or r.hint is None:
                prob/=n
            else:
                prob*=hint if owner==r.hint else (1-hint)/(n-1)
        if any(len(s)>3 for s in days):
            continue
        total+=prob
        z=[F(1)]*4
        for m,signs in zip(history,days):
            k=4*m.context+2*m.action
            if signs:
                w=prob*gamma**(t-1-m.day)
                sums[k]+=w
                sums[k+1]+=w*F(sum(signs),len(signs))
            if m.probability in (0,1):
                continue
            p=F(m.probability)
            possible={F(sum(signs),len(signs)) if signs else F(0)}
            if m.day+lag>t:
                for size in range(1,4-len(signs)):
                    possible.update(F(sum(signs)+sum(extra),len(signs)+size)
                                    for extra in product((-1,1),repeat=size))
            for a in (0,1):
                z[2*m.context+a]*=min(1+(2*a-1)*bet*(m.action-p)*y/max(p,1-p) for y in possible)
        low=list(map(min,low,z))
    if not total:
        raise ValueError("No path")
    return total,[float(q/total) for q in sums],list(map(float,low))


class Attribution(unittest.TestCase):
    def test_every_prefix_against_independent_fraction_enumeration(self):
        for seed in range(32):
            rng=random.Random(seed)
            lag=rng.choice([1,2,3,4])
            f=Flow(delay=lag,hint=.75,decay=.875,stake=.625)
            all_obs=[]
            moves=[]
            prob=1.
            for i in range(6):
                p=rng.choice([0,.25,.5,.75,1])
                moves.append(Exposure(i,i%2,int(rng.random()<p),p,0<p<1))
                obs=[]
                for _ in range(rng.choice([0,1,1,1,2])):
                    slots=range(max(0,i-lag+1),i+1)
                    refs=tuple(sorted(rng.sample(slots,min(len(slots),rng.choice([1,2])))))
                    obs.append(Reaction(rng.choice([True,False]),refs,rng.choice([*refs,None])))
                all_obs+=obs
                try:
                    total,stats,bounds=exact(moves,all_obs,lag,F(7,8),F(3,4),F(5,8))
                except ValueError:
                    with self.assertRaises(ValueError):
                        f.advance(moves[-1],obs)
                    break
                r=f.advance(moves[-1],obs)
                prob*=r.feasible_prior
                self.assertAlmostEqual(prob,float(total),places=12)
                for a,b in zip(r.moments+r.lower,stats+bounds,strict=True):
                    self.assertAlmostEqual(a,b,places=12)

    def test_repeat_never_adds_a_second_source(self):
        s=Exposure(0,0,1,.5,True)
        a=Reaction(True,(0,))
        left=Flow(delay=1).advance(s,[a])
        right=Flow(delay=1).advance(s,[a,a,a])
        self.assertEqual(left,right)
        v=Flow(delay=1).advance(s,[a,Reaction(False,(0,)),a])
        self.assertAlmostEqual(v.moments[3],1/3)
        self.assertEqual(v.moments[2],1.)

    def test_silence_pending_and_expiry(self):
        f=Flow(delay=2)
        first=f.advance(Exposure(0,1,1,.5,True))
        self.assertAlmostEqual(first.lower[3],.40)
        self.assertEqual(sum(first.moments),0)
        later=f.advance(Exposure(1,1,0,0.))
        self.assertEqual(later.lower,(1.,)*4)
        self.assertEqual(later.moments,(0.,)*8)

    def test_capacity_can_force_an_ambiguous_item(self):
        f=Flow(delay=2,decay=1.)
        f.advance(Exposure(0,0,1,.5,True),[Reaction(True,(0,))]*3)
        r=f.advance(Exposure(1,0,0,.5,True),[Reaction(False,(0,1),0)])
        self.assertAlmostEqual(r.feasible_prior,.3)
        self.assertEqual(r.moments[:4],(1.,-1.,1.,1.))

    def test_hint_changes_the_average_never_the_certificate(self):
        values=[]
        for h in (.01,.75,.99):
            f=Flow(delay=3,hint=h)
            f.advance(Exposure(0,0,1,.25,True))
            r=f.advance(Exposure(1,1,0,.25,True),[Reaction(False,(0,1),0)])
            values.append(r)
        self.assertEqual(len({r.lower for r in values}),1)
        self.assertEqual(len({r.moments for r in values}),3)

    def test_no_exploration_no_claim_and_no_illegal_step(self):
        f=Flow(delay=1)
        for s in [Exposure(0,0,0,1.),Exposure(0,1,0,.7,False),Exposure(1,1,0,.7,True)]:
            with self.assertRaises(ValueError):
                f.advance(s)
        for i in range(50):
            r=f.advance(Exposure(i,0,1,1.),[Reaction(True,(i,))])
        self.assertEqual(r.lower,(1.,)*4)
        self.assertIsNone(r.radius(0,1))

    def test_errors_are_atomic(self):
        f=Flow(delay=2,limit=1)
        f.advance(Exposure(0,0,0,0.))
        saved=f.snapshot
        for batch,error in [([Reaction(True,(0,1))],OverflowError),([Reaction(False,(1,))]*4,ValueError),
                            ([Reaction(False,(1,1))],ValueError),([Reaction(False,(2,))],ValueError),
                            ([Reaction(True,(1,),0)],ValueError)]:
            with self.assertRaises(error):
                f.advance(Exposure(1,0,1,1.),batch)
            self.assertIs(f.snapshot,saved)
        r=f.advance(Exposure(1,0,1,1.),[Reaction(True,(0,))])
        self.assertEqual(r.day,2)
        with self.assertRaises(ValueError):
            f.advance(Exposure(2,0,1,1.),[Reaction(True,(0,))])

    def test_sharp_null_and_adaptive_assignment(self):
        # Conditional assignments vary with the preceding observation.
        for direction in [0,1]:
            expected=0.
            for path in product((0,1),repeat=6):
                prob=1.
                f=Flow(delay=1)
                for i,a in enumerate(path):
                    p=.25 if i and path[i-1] else .75
                    prob*=p if a else 1-p
                    # The two potential outcomes are exactly equal.
                    r=f.advance(Exposure(i,0,a,p,True),[Reaction(i%3==0,(i,))])
                expected+=prob*r.evidence(0,direction)
            self.assertAlmostEqual(expected,1.)

    def test_sensitivity_and_drift(self):
        f=Flow(delay=1)
        for i in range(12):
            r=f.advance(Exposure(i,0,i%2,.5,True),[Reaction(bool(i%2),(i,))])
        self.assertAlmostEqual(r.lower[1],1.6**12)
        radius=r.radius(0,1)
        self.assertTrue(0<radius<2)
        self.assertAlmostEqual(r.evidence(0,1,radius),80.,places=10)
        self.assertIsNone(r.radius(0,0))
        # A preference may reverse even after a valid historical alarm.
        z=f.advance(Exposure(12,0,1,.5,True),[Reaction(False,(12,))])
        self.assertGreater(z.evidence(0,1),80.)


if __name__=="__main__":
    unittest.main()
