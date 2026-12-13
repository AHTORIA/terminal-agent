"""Small manufactured panels. No generator or reference answers required."""
from pathlib import Path
import copy
import sys
import unittest
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.partial_feedback import study as s
import numpy as np


def fixture():
    rows=[]
    for i in range(32):
        for j in range(1+int(i==1)):
            for q in s.Q:
                p = s.api.normalize(dict(lo=-1.,hi=1.,estimate=0.))
                rows.append(dict(uid=f"{i}-{j}",cluster=i,scene=str(i//4),
                                 budget=q,delta=.5-j,u1=1-j,u0=.5,
                                 valid=i<28,n_eligible=128,n_verified=int(q*128),
                                 n_reports=42,obs_sha256=str((i,q)),
                                 predictions={m:dict(p) for m in s.METHODS}))
    return rows


class Tests(unittest.TestCase):
    def test_indistinguishable_and_mutation(self):
        f=fixture()
        z=s.verify(f,"dev")
        self.assertEqual(z["opposite_groups"],3)
        f[3]["predictions"]["capacity"]["estimate"]=.5
        self.assertEqual(s.verify(f,"dev")["disagreement"]["capacity"],1)
        self.assertEqual(z["clusters"],32)
        self.assertEqual(z["people"],33)

    def test_broken_panel(self):
        f=fixture()
        for bad in (f[:10]+f[11:],f+[f[0]],f[:-3]):
            with self.assertRaises(ValueError):
                s.verify(bad,"dev")
        for key,invalid in (("n_verified",99),("delta",-.5),("cluster",50),("predictions",{})):
            bad=copy.deepcopy(f)
            bad[0][key]=invalid
            with self.assertRaises(ValueError):
                s.verify(bad,"dev")

    def test_stratum_and_weighting(self):
        g=s.draws(["b","c","b","c","c"],500)
        np.testing.assert_allclose(g[:,[0,2]].sum(axis=1),.4)
        np.testing.assert_allclose(g.sum(axis=1),1.)
        f=fixture()[:9]
        for r in f:
            if r["cluster"]==1:
                r["predictions"]["capacity"]=s.api.normalize(dict(lo=.5,hi=.5,estimate=.5))
        z=s.summary(f,s.Q,bootstrap=False)["methods"]["capacity"]
        self.assertEqual(z["cluster_mean"]["width"],1.)
        self.assertEqual(z["cluster_mean"]["covered"],.75)
        self.assertEqual(z["cluster_mean"]["wrong_given_assertion"],.5)
        self.assertEqual(z["raw"]["wrong"],3)
        self.assertEqual(z["raw"]["declared"],6)

    def test_failure_not_success(self):
        r=fixture()[0]
        r["predictions"]["capacity"]=s.api.normalize(dict(failed=True))
        z=s.scored(r,"capacity")
        self.assertEqual(z["covered"],1)
        self.assertEqual(z["usable_coverage"],0)
        self.assertEqual(z["failed"],1)

    def test_multiplicity_and_zero_variance(self):
        self.assertEqual(s.holm(dict(a=.01,b=.014,c=.7)),dict(a=.03,b=.03,c=.7))
        self.assertEqual(s.sign_flip(np.zeros(9)),1.)
        self.assertLess(s.sign_flip(np.ones(20)),.001)
        self.assertEqual(s.sign_flip(np.ones(6)),s.sign_flip(-np.ones(6)))

    def test_no_overwrite_or_unlocked_run(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)
            s.save(path/"x",dict(a=1))
            with self.assertRaises(FileExistsError):
                s.save(path/"x",dict(a=2))
            with self.assertRaises(ValueError):
                s.start(path/"bad","test",None,None)
            self.assertFalse((path/"bad").exists())


if __name__=="__main__":
    unittest.main()
