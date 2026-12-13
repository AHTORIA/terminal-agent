"""Independent finite paths, algebra, and prequential invariance checks."""
from itertools import product
from math import log, prod
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from policy import CreditBounds, Observation, Encoder, measure, grouped


class Exact(unittest.TestCase):
    def test_enumeration(self):
        # No logit/HMM routine from the candidate. Ordinary Bayes odds in
        # probability space for every permitted sequence and every budget.
        history=(Observation(.4,-.75,.8,.1),Observation(-.5,-.5,.3,.04),
                 Observation(1,0,1),Observation(0,-1,1),Observation(-.2,-.9,.8,.2))
        for hazard in (0,.02,.19,.5):
            for gain in (.001,.6,.99):
                m=CreditBounds(5,hazard=hazard,gain=gain)
                for x in history:
                    m.update(x)
                checks=[]
                for edits in product((0,1,2),repeat=len(history)):
                    p=.5
                    wealth=[1.,1.]
                    for j,x in zip(edits,history):
                        score=(x.value,x.low,x.high)[j]
                        p=p*(1-hazard)+(1-p)*hazard
                        a=p*(1+gain*score)
                        b=(1-p)*(1-gain*score)
                        p=a/(a+b)
                        for k in (0,1):
                            wealth[k]*=(1+(2*k-1)*gain*score)/(1+gain*x.bias)
                    checks.append((sum(i!=0 for i in edits),2*p-1,wealth))
                for k in range(6):
                    ok=[(s,w) for n,s,w in checks if n<=k]
                    lo,hi=m.bounds(k)
                    self.assertAlmostEqual(lo,min(s for s,_ in ok),places=11)
                    self.assertAlmostEqual(hi,max(s for s,_ in ok),places=11)
                    for i,z in enumerate(m.log_evidence(k)):
                        self.assertAlmostEqual(z,log(min(w[i] for _,w in ok)),places=11)

    def test_worst_days_need_not_coincide(self):
        # An old larger response has less effect on the forecast after a
        # transition. Without forgetting, it has more effect on the product.
        m=CreditBounds(1,hazard=.25)
        a,b=Observation(1.,0.,1.),Observation(.75,0.,.75)
        m.update(a)
        self.assertIsNone(m.direction())
        m.update(b)
        self.assertAlmostEqual(m.bounds()[0],.4)
        self.assertAlmostEqual(m.log_evidence()[1],log(1.6))
        self.assertEqual(m.direction(),1)

    def test_no_future_and_empty(self):
        a=(((0,1),),((True,(0,),0),))
        b=(((1,1),),((False,(0,),None),))
        days=(a,a,b,((),()),((),()),b,a)
        all_dec,scores,ledger=measure(days)
        for n in range(len(days)+1):
            dec,val,rec=measure(iter(days[:n]))
            self.assertEqual(rec,ledger[:n])
            for key in dec:
                self.assertEqual(dec[key],all_dec[key][:n])
                self.assertEqual(val[key],scores[key][:n])
        for k,v in scores.items():
            self.assertEqual(v[3],v[5],k)
        self.assertEqual(all_dec["k1"][:3],[(0,0),(0,0),(1,0)])
        self.assertEqual(all_dec["k0"][1],(1,0))

    def test_clock_and_long_sequence(self):
        m=CreditBounds(2,hazard=0.)
        for _ in range(1000):
            m.update(Observation(1.,0.,1.))
        self.assertEqual(m.direction(),1)
        self.assertIsNone(m.first_unresolved())
        for _ in range(1000):
            m.update(Observation(-1.,-1.,0.))
        self.assertAlmostEqual(m.margin(0),0.,places=10)
        self.assertIsNone(m.direction())
        old=m.bounds()
        for _ in range(50):
            m.update(None)
        self.assertEqual((m.steps,m.bounds()),(2000,old))

    def test_near_static_transition(self):
        m=CreditBounds(hazard=1e-17)
        for _ in range(150):
            m.update(Observation(1.,1.,1.))
        self.assertEqual(m.direction(),1)
        for direction in (-1,1):
            m=CreditBounds(0,hazard=1e-12)
            for value in [1.]*15+[-1.]*12+[-.5958239985964462]:
                x=value*direction
                m.update(Observation(x,x,x))
            self.assertAlmostEqual(m.margin(),direction*(-1.0352020306179377e-8),places=13)
        m=CreditBounds(1)
        m.update(Observation(1e-14,1e-14,1e-14))
        self.assertIsNone(m.direction())
        self.assertEqual(m.direction(tolerance=0.),1)

    def test_compensated_branches(self):
        m=CreditBounds(2,hazard=0)
        for v in (1.,.5,-1.,-.5):
            for _ in range(150):
                m.update(Observation(v,min(0.,v),max(0.,v)))
        self.assertIsNone(m.direction(0))
        self.assertEqual(m.bounds(0),(0.,0.))
        self.assertAlmostEqual(m.bounds(1)[0],-.8)
        self.assertAlmostEqual(m.bounds(2)[1],1.6/1.64)

    def test_subnormal_probability(self):
        m=CreditBounds(0,hazard=5e-324,gain=.9999999999999999)
        for x in [1.]*20+[-1.]*20+[.9694638694638672]:
            m.update(Observation(x,x,x))
        self.assertAlmostEqual(m.margin(),-.003890591841585737,places=11)

    def test_near_extreme_gain(self):
        for direction in (-1,1):
            m=CreditBounds(0,hazard=0.,gain=.999999995)
            for z in (.999999995,-.99999999,-.20000000555271374):
                v=z*direction
                m.update(Observation(v,v,v))
            self.assertAlmostEqual(m.margin(),-2.0833335786811154e-10*direction,places=13)
            a,b=m.log_evidence()
            self.assertAlmostEqual(m.margin(),(b-a)*.5,places=13)
            self.assertEqual(m.direction(),int(direction<0))

    def test_counterexamples(self):
        # A counting error: four identical remarks may be one utterance.
        s=(((0,0),(0,1)),((True,(0,),0),)*4+((True,(1,),1),))
        a,_=Encoder().observe(*s)
        b,_=Encoder("unpooled").observe(*s)
        self.assertEqual(a.day.value,0.)
        self.assertAlmostEqual(b.day.value,-.6)
        self.assertAlmostEqual(a.day.low,-.5)
        self.assertAlmostEqual(a.day.high,.5)
        # Normalising the two worst-case strengths spuriously picks a side.
        m=CreditBounds(1)
        m.update(Observation(.4,-.2,.8))
        self.assertGreater(m.log_evidence()[1],m.log_evidence()[0])
        self.assertIsNone(m.direction())
        self.assertEqual(m.first_unresolved(),1)

    def test_reflection_and_repetition(self):
        x=((0,1),(0,0),(1,1))
        z=((True,(0,2),0),(False,(0,2),0),(True,(0,2),0),(False,(1,),None))
        e,f,g=Encoder(),Encoder(),Encoder()
        for _ in range(4):
            a=e.observe(x,z)
            b=f.observe(tuple((i,1-j) for i,j in x),z)
            c=g.observe(x,z+z)
            self.assertEqual(a,c)
            for u,v in zip(a,b):
                self.assertAlmostEqual(u.day.value,-v.day.value)
                self.assertAlmostEqual(u.day.low,-v.day.high)
                self.assertAlmostEqual(u.day.high,-v.day.low)
                self.assertAlmostEqual(u.day.bias,v.day.bias)

    def test_assignment_ends(self):
        x=((0,1),(0,0),(1,1))
        z=((True,(0,1,2),0),(False,(0,),None))
        a,b=Encoder().observe(x,z)
        self.assertAlmostEqual(a.day.value,(2/5-1)/2)
        self.assertAlmostEqual(a.day.low,-1.)
        self.assertAlmostEqual(a.day.high,.5)
        self.assertAlmostEqual(b.day.value,1/5)
        self.assertAlmostEqual(b.day.low,0.)
        self.assertAlmostEqual(b.day.high,1.)

    def test_validate(self):
        for t in ((.1,.2,.4),(.4,0,.3),(-.2,-1.1,0),(float("nan"),0,1)):
            with self.assertRaises(ValueError):
                Observation(*t)
        for x in (True,-1,1.2):
            with self.assertRaises(ValueError):
                CreditBounds(x)
        for h in (-.1,.51):
            with self.assertRaises(ValueError):
                CreditBounds(1,hazard=h)
        for cue in ((True,(0,0),None),(True,(1,),0),(False,(0,),1),(1,(0,),0)):
            with self.assertRaises(ValueError):
                grouped(((0,0),),(cue,),True)


if __name__=="__main__":
    unittest.main()
