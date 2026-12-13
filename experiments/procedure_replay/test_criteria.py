"""Synthetic unit tests for V3, never included in model results."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import interface as obs
import focused
import criteria

OBS=("criteria","criteria_reverse")
P=obs.Probe(12,"dialogue","verbosity",("Detailed","Terse"),"I need a map.")
S=obs.Session((dict(role="user",content=P.opening),
               dict(role="assistant",content="[action: verbosity=Detailed]\nHere it is."),
               dict(role="user",content="Please shorten! Thanks.")))
VALUE=dict(domain="personal",evidence="u2",desired="avoid",duration="unspecified",fact="I need a map.")


class Criteria(unittest.TestCase):
    def test_inventory_and_reverse(self):
        items=criteria.definitions()
        self.assertEqual((len(items),sum(len(a["instructions"]) for a in items.values())),(14,32))
        for k in items:
            for choice in obs.SETTINGS[k]:
                s=obs.Session((S.messages[0],dict(role="assistant",content=f"[action: {k}={choice}]"),
                               S.messages[-1]))
                forward,reverse=(json.loads(focused.extract_call(s,m)[2]) for m in OBS)
                self.assertEqual(forward["record"],json.loads(focused.observation(s).body)["record"])
                self.assertEqual(forward["reaction_ids"],["u2","u3"])
                self.assertEqual(set(forward),{"alternatives","marked","record","decision","reaction_ids"})
                self.assertEqual(forward["marked"],choice)
                self.assertEqual(list(forward["alternatives"].values()),
                                 list(reverse["alternatives"].values())[::-1])
                for key,mode in enumerate(OBS):
                    for code,data in (forward,reverse)[key]["alternatives"].items():
                        self.assertEqual(set(data),{"name","description"})
                        r=focused.extract_reading(s,{**VALUE,"desired":code},mode)
                        self.assertEqual((r.stance,r.setting,r.fact),
                                         ("accept" if choice==data["name"] else "reject",choice,VALUE["fact"]))

    def test_guard_and_scope(self):
        for name in OBS:
            for value,reason in [(None,"unparsed"),(VALUE,"eligible"),
                (dict(VALUE,evidence="none"),"unverified"),(dict(VALUE,duration="temporary"),"temporary"),
                (dict(VALUE,desired="unknown"),"unclear")]:
                self.assertEqual(focused.extract_reading(S,value,name).reason,reason)
            self.assertEqual(focused.extract_reading(S,dict(VALUE,fact="Please shorten!"),name).fact,"")
            for value in (dict(VALUE,desired="Z"),dict(VALUE,evidence="u1"),dict(VALUE,extra=True)):
                with self.assertRaises(ValueError):
                    focused.extract_reading(S,value,name)
        self.assertEqual({focused.extract_reading(S,VALUE,n).stance for n in OBS},{"reject"})

    def test_does_not_admit_future_reactions(self):
        s=obs.Session(S.messages+(S.messages[1],dict(role="user",content="A new reaction.")))
        for name in OBS:
            self.assertEqual(json.loads(focused.extract_call(s,name)[2])["reaction_ids"],["u2","u3"])
            with self.assertRaises(ValueError):
                focused.extract_reading(s,dict(VALUE,evidence="u4"),name)
        first=dict(role="assistant",content="[action: verbosity=Terse]\n[action: verbosity=Detailed]")
        self.assertFalse(focused.observation(obs.Session((first,S.messages[-1]))).evidence)

    def test_no_marker_no_menu(self):
        s=obs.Session((S.messages[0],))
        for name in OBS:
            self.assertEqual(focused.extract_call(s,name),focused.extract_call(s,"anchored"))
            self.assertEqual(focused.extract_reading(s,None,name),focused.extract_reading(s,None,"anchored"))

    def test_decision_has_no_test_metadata(self):
        key,system,body,fmt,lim=focused.choose_call(P,"a serialized policy","criteria")
        data=json.loads(body)
        self.assertEqual(lim,160)
        self.assertEqual(set(data),{"current_task","decision","attribute","previous_guide","choices"})
        self.assertEqual([r["setting"] for r in data["choices"]],list(P.options))
        self.assertEqual(fmt,obs.choose_schema(P))
        self.assertEqual(key,[system,body,fmt,lim])

    def test_definition_contract(self):
        items=criteria.definitions()
        criteria.definitions.cache_clear()
        with patch.object(Path,"read_bytes",return_value=json.dumps(dict(attributes={**items,
                 "verbosity":dict(**items["verbosity"],rubric="forbidden")})).encode()):
            with self.assertRaises(ValueError):
                criteria.definitions()
        self.assertEqual(items,criteria.definitions())

    def test_capacity_is_symmetric(self):
        v=obs.Session(tuple(dict(r,content=r["content"]+" maps"*70) for r in S.messages))
        guides=[obs.retrieval([v]*10,P,capacity=n) for n in obs.CAPACITIES]
        self.assertLess(len(guides[0]),len(guides[1]))
        for n,g in zip(obs.CAPACITIES,guides):
            self.assertTrue(obs.accepted(g,n))
            self.assertFalse(obs.accepted("m"*(n+1),n))


if __name__=="__main__":
    unittest.main()
