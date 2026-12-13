"""Hand examples, corrupted archive probes and exact arithmetic checks for R21."""
from fractions import Fraction
from itertools import product
from math import atanh,tanh
from pathlib import Path
from random import Random
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import review as a
import trajectory as b


class Evidence(unittest.TestCase):
    def test_sparse_convolution(self):
        rng=Random(7991)
        for n in range(1,11):
            q=[Fraction(rng.randint(-4,4),rng.choice([7,9,11,14,33])) for j in range(n)]
            brute=sum(abs(sum(x*y for x,y in zip(signs,q)))>=abs(sum(q))
                      for signs in product((-1,1),repeat=n))
            self.assertEqual(a.exact_swap(q,14),brute/(1<<n))
        self.assertEqual(a.exact_swap([Fraction(0)]*4),1.)
        self.assertEqual(a.exact_swap([Fraction(1)]*66),2.**-65)

    def test_common_cause(self):
        # Different implementation. No disputed budget state and no early stopping.
        # Enumerate every omitted date for each prefix of a nine-day sequence.
        total=0
        for seq in product((-1,1),repeat=9):
            factors=[]
            wealth=1.
            crossed=False
            for j,x in enumerate(seq):
                m=sum(seq[:j])/(4+j)
                cap=(1+abs(m))**2
                u=(x-m)**2/cap
                wealth*=(1+.8*u)/(1+.032/cap)
                factors.append(1+.8*u)
                crossed|=min(wealth/f for f in factors)>=80
            total+=crossed
        self.assertEqual(total,a.confounding(9)["ever"])
        self.assertEqual(total,32)
        case=a.confounding(12)
        self.assertEqual(case["ever"],3010)
        self.assertAlmostEqual(case["noisy_lower_bound"],.9**12*3010/4096)

    def test_bounds_without_dynamic_programming(self):
        history=[(.8,-.8,1,.01),(-.2,-.3,.1,.04),(-1.,-1.,0.,.02),(.3,0.,.8,.03)]
        for retire in (False,True):
            paths=b.Paths(retire=retire)
            for r in history:
                paths.run(r)
            self.assertEqual(len(paths.score),1+2*len(history))
            other=[]
            for k in range(len(history)):
                for choice in range(3):
                    state=0.
                    for t,row in enumerate(history):
                        x=atanh(11/12*tanh(state))
                        y=atanh(.8*row[choice if k==t else 0])
                        if retire and x*y<0:
                            x-=min(abs(x),abs(y))*(1 if x>0 else -1)
                        state=x+y
                    other.append(tanh(state))
            self.assertAlmostEqual(min(paths.score),min(other))
            self.assertAlmostEqual(max(paths.score),max(other))

    def test_grouping_and_prior_only_centering(self):
        h=[(((0,1),(1,0)),((True,(0,1),0),(False,(0,1),0))),
           (((0,1),),((True,(0,),None),)),((),())]
        d=list(b.encoded(h))
        self.assertEqual(d[0][True,0][0],0.)
        self.assertAlmostEqual(d[1][True,0][0],2/3)
        self.assertEqual(d[1][False,0][0],1.)
        self.assertEqual(d[-1],{})
        self.assertEqual(list(b.encoded(h[:1]))[0],d[0])
        s1=list(b.ridge(h))
        s2=list(b.ridge(h[:-1]+[h[0]]))
        self.assertTrue(a.np.allclose(s1,s2))

    def test_corrupt_identity(self):
        src=a.ROOT/"results/stability"
        test=a.counters(src,"test")
        z=a.counters(src,"null")
        self.assertEqual(a.calibration({"target":test,"null":z})["anchor"],[82,1264])
        z[0]["actor"]=test[-1]["actor"]
        with self.assertRaises(ValueError):
            a.calibration({"target":test,"null":z})

    def test_no_candidate_code_loaded(self):
        self.assertNotIn("stability.policy",sys.modules)
        self.assertNotIn("core.credit_bounds",sys.modules)
        self.assertNotIn("stability.analysis",sys.modules)


if __name__=="__main__":
    unittest.main()
