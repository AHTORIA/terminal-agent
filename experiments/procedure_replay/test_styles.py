"""Constructed, fully offline cases. These are interface tests, not benchmark trials."""
from dataclasses import replace
from itertools import product
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import interface as obs
from core.disputed_style import StyleLedger

R=obs.Reading("professional","verbosity","Detailed","accept","unspecified","eligible","")
KEY=("professional","verbosity")


class Menu(unittest.TestCase):
    def test_immediate_is_not_durable(self):
        a=StyleLedger(("short","long"))
        first=a.observe("long",True)
        self.assertEqual(first.advise,"long")
        self.assertIsNone(first.commit)
        second=a.observe("long",True)
        self.assertEqual(second.commit,"long")
        self.assertEqual(second.incumbent,"long")
        third=a.observe("long",False)
        self.assertIsNone(third.commit)
        self.assertEqual(third.incumbent,"long")
        a.reset()
        self.assertIsNone(a.recommend().incumbent)

    def test_no_manufactured_preference(self):
        x=StyleLedger(("a","b","c"))
        for _ in range(4):
            status=x.observe("a",False)
            self.assertIsNone(status.advise)
            self.assertIsNone(status.commit)
        for _ in range(2):
            status=x.observe("b",False)
        self.assertEqual(status.commit,"c")
        self.assertEqual(status.advise,"c")

    def test_ignore_temporary_and_preserve_request(self):
        temporary=replace(R,scope="temporary")
        negative=replace(R,stance="reject")
        request=replace(R,stance="request",scope="standing")
        for arm in obs.styles.ARMS:
            self.assertEqual(obs.typed([temporary]*4,arm),{})
            self.assertEqual(obs.typed([R,replace(R,reason="unverified")],arm),obs.typed([R],arm))
            self.assertEqual(obs.typed([negative]*8+[request],arm),{KEY:R.setting})
        for arm in obs.styles.VARIANTS:
            self.assertEqual(obs.typed([request]+[negative]*7,arm),{KEY:R.setting})
            self.assertEqual(obs.typed([request,replace(request,setting="Terse")],arm),{KEY:"Terse"})

    def test_domain_separation_and_order(self):
        for arm in obs.styles.ARMS:
            pre=obs.typed((R,R),arm)
            other=replace(R,domain="personal",setting="Terse")
            self.assertEqual(obs.typed([R,other,other,R],arm),
                             {**pre,**obs.typed([other,other],arm)})
        for n in (2,3):
            options=tuple("ABC"[:n])
            for stream in product(product(options,(False,True)),repeat=3):
                a=StyleLedger(options)
                b=StyleLedger(options[::-1])
                for k,z in stream:
                    x,y=a.observe(k,z),b.observe(k,z)
                    self.assertEqual(x,y)
                    self.assertTrue(x.commit is None or x.advise==x.commit)

    def test_requests_only(self):
        self.assertEqual(obs.typed([R,R],"ix_request"),{})
        self.assertEqual(obs.typed([R],"k_commit"),{})
        self.assertEqual(obs.typed([R],"k_advice"),{KEY:"Detailed"})
        self.assertEqual(obs.typed([R,R],"k_commit"),{KEY:"Detailed"})
        with self.assertRaises(ValueError):
            StyleLedger(("a","a"))
        with self.assertRaises(ValueError):
            StyleLedger(("a","b")).observe("c",True)


if __name__=="__main__":
    unittest.main()
