"""Small diagnostic checks. No held-out participant is required."""
from collections import Counter
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from direction import direction, recovery, coverage
from recount import draws, ci_values, stratify, ROOT, verify
from evaluate import contrast


class Test(unittest.TestCase):
    def test_strata(self):
        groups=np.asarray(["a","b","a","c"])
        idx=draws(groups,n=250)
        self.assertEqual(idx.shape,(250,4))
        self.assertTrue(all(Counter(row)==Counter(groups) for row in groups[idx]))
        self.assertTrue(np.array_equal(idx,draws(groups,n=250)))
        self.assertFalse(np.array_equal(idx,draws(groups,n=250,seed=9)))

    def test_direct_change_and_reentry(self):
        signals=[(x,0.) for x in (0.,.8,.95,0.,-.85,1.,0.)]
        x=direction(signals,[((),(),(None,None))]*len(signals),.8,True)
        self.assertNotIn("right",x)
        self.assertEqual([x[k] for k in ("entered","direct","exited","reversed","repeated_reversal","above")],
                         [2,1,2,2,1,4])
        self.assertEqual(direction(signals,[((),(),(1,0))]*7,.8,False)["right"],3)

    def test_recovery_censoring(self):
        seq=[((),(),(v,0)) for v in (0,1,1,0,1)]
        r=recovery([(0,0)]*5,seq)
        self.assertEqual((r["d0_n"],r["d1_n"],r["d2_n"]),(3,1,0))
        self.assertEqual((r["d0_ok"],r["d1_ok"]),(1,0))
        self.assertEqual((r["stable"],r["stable_edits"]),(5,0))

    def test_coverage(self):
        r=coverage([(((0,0),(0,1)),((True,(0,),0),(True,(0,1),1))), ((),())])
        self.assertEqual([r[k] for k in ("absent","two","linked_both","silent","ambiguous")],[3,1,0,1,1])

    def test_malformed_reference(self):
        from evaluate import counts,eligible
        mask=eligible([((),(),(0,0)),((),(),(1,1))])
        x=[counts(mask,[(0,0),(1,1)])]*3
        y=[counts(mask,[(0,1),(1,0)])]*3
        test={"a-b":contrast(x,y)}
        r=stratify(["a","a","b"],{"a":x,"b":y},test)
        self.assertEqual(r["a-b"]["match"]["stratified"]["ci"],[.5,.5])
        test["a-b"]["match"]["permutation_p"]=0.
        with self.assertRaisesRegex(ValueError,"swap"):
            stratify(["a","a","b"],{"a":x,"b":y},test)

    def test_portable_dev(self):
        self.assertEqual(verify(ROOT/"results/ghj","dev")["people"],33)


if __name__=="__main__":
    unittest.main()
