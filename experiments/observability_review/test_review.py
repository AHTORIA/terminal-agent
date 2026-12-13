"""Small independent audit checks using only arithmetic and artificial records."""
from fractions import Fraction as F
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from review import KEYS, single, describe
from diagnostics import edge_support
from reconstruct import verify


def record(delta,lo=-1.,hi=1.,point=0.,bad=False):
    p=dict(lo=lo,hi=hi,estimate=point,failed=bad)
    return dict(uid='dummy',delta=delta,n_verified=0,predictions={"m":p})


def z(*args):
    return dict(zip(KEYS,single(record(*args),"m")))


class Identities(unittest.TestCase):
    def test_endpoint_coverage_zero_and_failure(self):
        self.assertEqual(z(.125,.125,.5)["interval_score"],.375)
        self.assertFalse(z(-.25,-.25,0.)["declared"])
        self.assertEqual(z(0,.125,.5)["signed_utility"],-9)
        self.assertEqual(z(0,.125,.5)["interval_score"],2.875)
        self.assertFalse(z(.25,-1.,1.,0.,True)["usable_coverage"])
        self.assertTrue(z(.25,-1.,1.,0.,True)["covered"])

    def test_unobservable_mirror(self):
        # Integer grid over four endpoint distances, all closed legal intervals.
        for d in (.125,.375,.625,.875):
            for l in np.linspace(-1,1,17):
                for h in np.linspace(l,1,17):
                    a,b=z(-d,l,h,l),z(d,l,h,l)
                    self.assertGreaterEqual(a["interval_score"]+b["interval_score"],4*d)
                    self.assertGreaterEqual(a["absolute_error"]+b["absolute_error"],2*d)
                    self.assertEqual(a["wrong"]+b["wrong"],int(l>0 or h<0))

    def test_exact_law_for_entire_mirror_family(self):
        c=F(5,32)
        fake={m:dict(lo=-1.,hi=1.) for m in ("capacity","linkbayes","vexact")}
        info=edge_support([dict(scene=s,budget=0.,cluster="dummy",predictions=fake) for s in ("b7","b8")])
        low,high=F(info["mean_low"]),F(info["mean_high"])
        self.assertEqual((low,high),(F(5,28),F(23,28)))
        self.assertEqual(info["lower_bound_expected_length"],"81/70")
        for j in range(101):
            delta=(high-low)*F(2*j-100,100)
            for mu in ((1-delta)/2,(1+delta)/2):
                r0,r1=c/(1-mu),c/mu
                self.assertLessEqual(max(r0,r1),F(7,8))
                self.assertGreaterEqual(min(r0,r1),F(1,8))
                self.assertEqual(((1-mu)*r0,mu*r1),(c,c))

    def test_cluster_before_person_weight(self):
        a=single(record(.5,.375,.625),"m")
        b=single(record(-.5,.375,.625),"m")
        # One singleton and one identical-observation pair with opposite truths.
        summary=describe(np.array([[[a]],[[np.mean([a,b],axis=0)]]]),["m"])
        self.assertEqual(summary["m"]["wrong"],.25)
        self.assertEqual(summary["m"]["wrong_given_declaration"],.25)

    def test_duplicate_identity_fails(self):
        duplicate=dict(uid="synthetic",budget=.125,obs_sha256="a")
        with self.assertRaisesRegex(ValueError,"duplicate"):
            verify([duplicate,duplicate])


if __name__=="__main__":
    unittest.main()
