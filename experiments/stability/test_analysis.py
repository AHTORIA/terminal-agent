"""Synthetic counterexamples for the predeclared paired comparison code."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import analysis as st
import panel


def person(i,scene,hit,ref):
    return dict(actor=str(i),scene=scene,null=False,
                methods={k:dict(n=4,hits=h,edits=0) for k,h in (("a",hit),("b",ref))})


class Tests(unittest.TestCase):
    def test_exact_two_sided(self):
        self.assertEqual(st.signflip([0.]*20,"0")["p"],1.)
        self.assertEqual(st.signflip([.25,-.25],"0")["p"],1.)
        self.assertEqual(st.signflip([1.]*6+[0.]*3,"0")["p"],2/64)
        self.assertEqual(st.signflip([1.]*5+[-1.],"0")["p"],14/64)
        mc=st.signflip([.125]*100,"0",mc=4096)
        self.assertFalse(mc["exact"])
        self.assertEqual(mc["p"],1/4097)
        self.assertEqual(mc,st.signflip([.125]*100,"0",mc=4096))

    def test_bootstrap_preserves_stratum_weights(self):
        rows=[person(i,"a",4,0) for i in range(3)]+[person(4,"b",0,4)]
        x=st.compare(rows,"a","b","accuracy",key="a",primary=True,bootstrap=246)
        self.assertEqual((x["low"],x["high"],x["paired"]),(.5,.5,.5))
        self.assertEqual(x,st.compare(rows[::-1],"a","b","accuracy",key="a",primary=True,bootstrap=246))
        with self.assertRaises(ValueError):
            st.compare(rows*2,"a","b","accuracy",key="a")
        self.assertEqual(st.compare(rows,"a","b","recovery",key="a")["people"],0)
        rows[0]["methods"]["a"].update(benefit=1,edits=1)
        with self.assertRaises(ValueError):
            st.compare(rows,"a","b","precision",key="a")

    def test_holm_and_guards(self):
        self.assertEqual(st.holm([.2,.001,.04,.04]),[.2,.004,.12,.12])
        with self.assertRaises(ValueError):
            st.holm([1.01])
        a=dict(people=10,low=.01,high=.3,test=dict(p=.0001))
        guard=dict(minimum=.01,maximum=.299,estimate=a)
        entry=dict(estimate=a,direction=1,guards=[guard])
        result=st.conclude([deepcopy(entry)])[0]
        self.assertTrue(result["primary_pass"])
        self.assertFalse(result["pass"])
        guard["maximum"]=.3
        self.assertTrue(st.conclude([deepcopy(entry)])[0]["pass"])
        a["low"]=0.
        self.assertFalse(st.conclude([entry])[0]["primary_pass"])
        entry["estimate"]=dict(people=0)
        self.assertFalse(st.conclude([entry])[0]["pass"])

    def test_all_eight_with_expected_empty_recovery(self):
        day=(((0,1),(1,0)),((True,(0,1),0),))
        settings=panel.json.loads((panel.HERE/"thresholds.json").read_bytes())
        def make(y):
            return [panel.assess(str((j,y)),"x",[(*day,y)]*4,plan=settings)[0] for j in range(3)]
        x=make((1,0))
        y=make((None,None))
        st.validate(y,people=3,per_scene=3,days=4,null=True)
        z=st.study(x,y,bootstrap=30,mc=128)
        self.assertEqual(len(z["decisions"]),8)
        self.assertFalse(any(e["pass"] for e in z["decisions"]))
        with self.assertRaises(ValueError):
            st.study(y,x)
        y[0]["actor"]=x[0]["actor"]
        with self.assertRaises(ValueError):
            st.study(x,y)
        x[0]["methods"]["none"]["edits"]+=1
        with self.assertRaises(ValueError):
            st.validate(x,people=3,per_scene=3,days=4,null=False)


if __name__=="__main__":
    unittest.main()
