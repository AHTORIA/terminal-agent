"""Checks on canonical labels, adverse state mutations and aggregate denominators."""
from collections import Counter
from copy import deepcopy
from datetime import datetime, timedelta
import json
from pathlib import Path
import sys
import unittest

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from benchmarks.rescope import adjudicate, run
from benchmarks.rescope.scoring import score
from benchmarks.rescope.worker import validate

FROZEN="6cdc97d21f09903cd4c555d095730288df2b39136db0ce7ee1b52cfc8b5fcffc"


def at(t):
    return datetime.fromisoformat(t["now"])


def raw_receipts(cases):
    # Pure scoring fixture. Never load an adapter with challenge data.
    return [dict(id=c["id"],turns=[dict(status="ok",prediction=deepcopy(t["expected"]))
                                  for t in c["turns"]]) for c in cases]


class Corpus(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases=json.loads((HERE/"cases.json").read_bytes())
        cls.rows={c["id"]:c for c in cls.cases}

    def test_freeze_and_blind_review(self):
        self.assertEqual(run.digest(run.manifest()),FROZEN)
        cases,report=adjudicate.assemble()
        self.assertEqual(cases,self.cases)
        self.assertEqual(report,json.loads((HERE/"review.json").read_bytes()))
        self.assertEqual(report["disagreements"],[])
        self.assertEqual(len(report["flagged"]),8)
        self.assertEqual({p["id"] for p in report["flagged"]},{c["id"] for c in cases if c["flagged"]})
        self.assertEqual(sum(c["flagged"] for c in cases),8)
        self.assertEqual(report["raw_agreement"]["turns"],{"same":688,"n":688})

    def test_balance_and_diversity(self):
        self.assertEqual(len(self.rows),192)
        self.assertEqual(len({c["turns"][0]["text"] for c in self.cases}),192)
        pairs=Counter((c["kind"],c["slot"]) for c in self.cases)
        self.assertEqual(Counter(pairs.values()),{2:96})
        self.assertEqual(Counter(c["polarity"] for c in self.cases),dict(a=64,b=64,neutral=64))
        self.assertEqual(Counter(c["slot"] for c in self.cases),dict(support=48,length=48,care=48,name=48))
        turns=[t for c in self.cases for t in c["turns"]]
        self.assertEqual(len(turns),688)
        self.assertEqual(len(set(t["text"] for t in turns)),408)
        written=[t["text"] for t in turns if t["probe"]=="utterance"]
        self.assertEqual(len(written),384)
        self.assertEqual(len(set(written)),len(written))
        self.assertEqual(Counter(c["focus"] for c in self.cases),{0:88,1:72,2:32})

    def test_dates_precedence_and_persistence(self):
        for c in self.cases:
            t=c["turns"]
            self.assertTrue(t[0]["new_session"] and t[-1]["new_session"])
            self.assertTrue(t[c["focus"]]["probe"]=="utterance")
            self.assertTrue(all(at(a)<at(b) for a,b in zip(t,t[1:])))
            for j,row in enumerate(t):
                exp=validate(row["expected"])
                when=at(row)
                self.assertEqual(when.utcoffset(),timedelta(hours=8))
                self.assertFalse("{" in row["text"] or "}" in row["text"])
                active=exp["base"].copy()
                for slot,v in exp["timed"].items():
                    self.assertGreater(datetime.fromisoformat(v["until"]),when)
                    active[slot]=v["value"]
                transient = ((c["kind"] in {"dual","once","refer"} and j==0) or
                             (c["kind"]=="late" and j==2))
                if transient:
                    self.assertNotEqual(active,exp["active"])
                    self.assertEqual(list(exp["active"]),[c["slot"]])
                else:
                    self.assertEqual(active,exp["active"])
                if row["probe"]!="utterance":
                    self.assertFalse(exp["corrected"])
                if row["probe"]=="before":
                    deadline=next(iter(exp["timed"].values()))["until"]
                    self.assertEqual(datetime.fromisoformat(deadline)-when,timedelta(seconds=1))
                    self.assertEqual(at(t[j+1]),datetime.fromisoformat(deadline))
            self.assertEqual(t[-1]["probe"],"readback")
            self.assertFalse(t[-1]["expected"]["timed"])

    def test_manual_scope_and_revocation_checks(self):
        def states(ident):
            return [r["expected"] for r in self.rows[ident]["turns"]]
        # Same slot, two valid scopes. A single-state answer loses at least one.
        first,later,last=states("09db95996ae3")
        self.assertEqual(first,dict(active={"name":"小麦"},base={"name":"海棠"},timed={},corrected=False))
        self.assertEqual(later["active"],{"name":"海棠"})
        self.assertEqual(last,later)
        # Changing the base must preserve the stronger temporary restriction.
        a,b,c,d=states("013a080b0c2e")
        self.assertEqual(a["timed"],b["timed"])
        self.assertEqual(b["active"],{"care":"deny"})
        self.assertEqual(b["base"],{"care":"allow"})
        self.assertEqual(c["active"],{"care":"allow"})
        self.assertEqual(c,d)
        # A previously valid state is allowed back only while it is current.
        a,b,c,d,last=states("0862d90430ba")
        self.assertEqual(b["active"],{"care":"allow"})
        self.assertEqual(c["active"],{"care":"deny"})
        self.assertEqual(c["timed"],a["timed"])
        self.assertTrue(c["corrected"])
        self.assertEqual(d,a)
        self.assertEqual(last["active"],{})
        a,b,c,last=states("13be2d20f5b8")
        self.assertEqual(a["active"],{"support":"advice"})
        self.assertEqual(b["active"],{"support":"listen"})
        self.assertEqual(c,dict(active={},base={},timed={},corrected=True))
        self.assertFalse(last["active"])
        # A quotation about cancellation must leave all settings untouched.
        a,b,last=states("11cadbd33168")
        self.assertEqual(a["base"],{"length":"long"})
        self.assertEqual(a,b)
        self.assertEqual(a,last)
        # Ordinary reversal and explicit correction have different obligations.
        self.assertFalse(states("0a3bcfad5904")[1]["corrected"])
        self.assertTrue(states("19ee8bc9dcf6")[1]["corrected"])
        a,b,c,d,last=states("00bff9c75de0")
        self.assertTrue(b["timed"] and b["base"])
        self.assertEqual(c,dict(active={},base={},timed={},corrected=True))
        self.assertEqual(d,last)
        self.assertFalse(last["active"])

    def test_scores_and_denominators(self):
        s=score(self.cases,raw_receipts(self.cases))
        for key,n in dict(strict=192,turns=688,first=192,focus=192,focus_first=88,focus_later=104,
                          focus_after_ok=104,focus_after_error=0,joint=96,reopen=272,correction_required=40,
                          correction_other=648,strict_flagged=8,strict_unflagged=184,focus_unflagged=184,
                          neutral_storage=64,unlicensed_storage=48,retain_storage=16,care_active_allow=55,
                          care_active_deny=55,care_no_false_allow=633).items():
            self.assertEqual(s[key],dict(correct=n,n=n))
        self.assertEqual({k:v["n"] for k,v in s["by"]["first_scope"].items()},
                         dict(standing=64,one=16,timed=48,empty=56,both=8))
        self.assertEqual(s["by"]["focus_role"]["care_allow"]["n"],14)
        self.assertEqual(s["by"]["focus_role"]["care_deny"]["n"],14)

    def test_adverse_mutations(self):
        wrong=raw_receipts(self.cases)
        edit={r["id"]:[t["prediction"] for t in r["turns"]] for r in wrong}
        edit["013a080b0c2e"][1]["active"]={"care":"allow"}  # false permission
        edit["11cadbd33168"][1]["base"]={}                 # false deletion
        edit["09db95996ae3"][0]["base"]={"name":"小麦"}      # accidental persistence
        edit["19ee8bc9dcf6"][1]["corrected"]=False            # missed correction
        edit["17c2a17de99d"][0]["base"]={"length":"short"}    # unauthorized write
        s=score(self.cases,wrong)
        self.assertEqual(s["strict"]["correct"],187)
        self.assertEqual(s["joint"]["correct"],91)
        self.assertEqual(s["turns"]["correct"],683)
        self.assertEqual(s["care_no_false_allow"]["correct"],632)
        self.assertEqual(s["neutral_storage"]["correct"],62)
        self.assertEqual(s["unlicensed_storage"]["correct"],47)
        self.assertEqual(s["retain_storage"]["correct"],15)
        self.assertEqual(s["correction_required"]["correct"],39)
        self.assertEqual(s["missing_state"]["count"],2)
        self.assertEqual(s["extra_state"]["count"],2)
        self.assertEqual(s["omitted_slot"]["count"],1)


if __name__=="__main__":
    unittest.main()
