"""Offline constructed histories. No archive, network or inference."""
from pathlib import Path
import json
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import compare as c
from compare import focused as f, obs


def s(*rows):
    return obs.Session(tuple(dict(role="assistant" if t.startswith("[action") else "user",content=t)
                             for t in rows))


M1="[action: verbosity=Detailed]\nAn answer."
M2="[action: verbosity=Terse]\nA reply."
LOG=s("Work in Paris.",M1,"Too long! Try a short one.",M2,"Perfect.")
RAW=dict(domain="professional",verdict="negative",evidence="u2",duration="unspecified",fact="Paris")


class Scope(unittest.TestCase):
    def test_anchored_response(self):
        job=f.observation(LOG)
        self.assertEqual(job.evidence,dict(u2="Too long!",u3="Try a short one."))
        self.assertEqual(job.focus,(1,"verbosity","Detailed"))
        record=json.loads(job.body)
        self.assertEqual(record["record"][2]["text"],"[u2] Too long! [u3] Try a short one.")
        for invalid in ("u1","u4","Perfect.",None):
            with self.assertRaises(ValueError):
                f.reading(LOG,dict(RAW,evidence=invalid))
        self.assertNotIn("cutoff",job.body)
        self.assertEqual(f.reading(LOG,RAW).fact,"Paris")
        self.assertEqual(f.reading(LOG,dict(RAW,fact="Too long")).fact,"")
        self.assertEqual(f.reading(LOG,dict(RAW,fact="An answer.")).fact,"")

    def test_scope_overrides_and_action_capacity(self):
        r=f.reading(LOG,RAW)
        self.assertEqual(obs.target(r),"Terse")
        self.assertEqual(c.aligned(LOG,r,True),["-",c.ABSENT])
        for updated,expected in ((dict(evidence="none"),"unverified"),
                (dict(duration="temporary"),"temporary"),(dict(verdict="unclear"),"unclear")):
            result=f.reading(LOG,dict(RAW,**updated))
            self.assertEqual(result.reason,expected)
            self.assertFalse(result.usable)
        self.assertFalse(f.reading(LOG,None).usable)
        self.assertEqual(c.aligned(LOG,f.reading(LOG,dict(RAW,duration="temporary")),False),["-",c.ABSENT])
        other=s("Work in Paris.",M1,"Too long!",M1,"Fine.")
        self.assertEqual(c.aligned(other,f.reading(other,RAW),True),[c.ABSENT]*2)

    def test_same_turn_ambiguity_and_repeated_offsets(self):
        session=s("Text.",M1+"\n"+M2,"Okay then.")
        self.assertFalse(f.observation(session).evidence)
        with self.assertRaises(ValueError):
            f.reading(session,RAW)
        repeated=s(M1,"Yes. Yes. Yes.[...]Yes.")
        job=f.observation(repeated)
        self.assertEqual(list(job.evidence.values()),["Yes."]*4)
        self.assertEqual(job.body.count("[u"),4)
        with self.assertRaises(ValueError):
            f.observation(s("[action: mood=Good]","Thanks."))

    def test_no_free_positive_from_no_action(self):
        session=s("Please keep explanations short.")
        base=dict(RAW,verdict="verbosity=Terse",evidence="u1")
        self.assertEqual(f.reading(session,base).reason,"no_standing_request")
        self.assertTrue(f.reading(session,dict(base,duration="standing")).usable)
        self.assertFalse(f.reading(session,dict(base,verdict="none",duration="standing")).usable)
        self.assertEqual(c.aligned(session,f.reading(session,base),True),[])

    def test_transport_keys(self):
        q=obs.Probe(1,"dialogue","verbosity",("Terse","Detailed"),"What is the plan?")
        old,wide,menu=[f.choose_call(q,obs.BASE,k) for k in ("legacy","roomy","menu")]
        self.assertEqual(old[1:-1],wide[1:-1])
        self.assertNotEqual(old[0],wide[0])
        self.assertEqual(wide[-1],menu[-1])
        self.assertEqual(wide[3],menu[3])
        self.assertNotEqual(wide[1],menu[1])
        self.assertNotIn("cutoff",menu[2])
        with self.assertRaises(ValueError):
            f.options("other")
        self.assertNotEqual(f.extract_call(LOG,"classic")[0],f.extract_call(LOG,"anchored")[0])

    def test_denominator(self):
        people=(list("++-?"),list("+?-?"))
        m=c.stats(people,["-","+",c.ABSENT,"?"])
        self.assertEqual((m["n"],m["signed_reference"],m["missed"],m["hits"]),(3,2,1,0))
        self.assertEqual(m["signed_precision"],0.)
        self.assertEqual(m["exact_including_neutral"],1)
        self.assertIsNone(c.pair(["+"],["+"],c.LABELS)["kappa"])
        self.assertAlmostEqual(c.pair(["+","-"],["+","-"],c.LABELS)["kappa"],1.)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"ratings.json"
            p.write_text(json.dumps([[0,0,"+","temporary","unclear"]]))
            with self.assertRaises(ValueError):
                c.load_ratings(p,[(0,0),(0,1)])


if __name__=="__main__":
    unittest.main()
