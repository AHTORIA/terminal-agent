"""One-command R28 check. No social scenarios, real server, GPU or corpus access."""
from __future__ import annotations

from contextlib import contextmanager, redirect_stdout
from copy import deepcopy
from datetime import date, timedelta
from io import StringIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))


def isolate(event,args):
    if event in {"socket.connect","socket.getaddrinfo","socket.bind","subprocess.Popen"}:
        raise AssertionError("Only offline tests")
    if event=="open" and isinstance(args[0],(str,bytes)):
        value=os.fsdecode(args[0]).replace("\\","/").lower()
        if value.endswith("scenarios.jsonl") or ("/benchmarks/social/" in value and not value.endswith("readme.md")):
            raise AssertionError("No holdout access")


if __name__=="__main__":
    sys.addaudithook(isolate)
    os.environ.update(CUDA_VISIBLE_DEVICES="-1",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")

import study
from study import runner,metrics
runner.disable_external()
import feedback
import rubric


def cohort():
    """Artificial placeholders matching published counts only."""
    cases=[]
    key_index=0
    risks=iter(["history"]*9+["invariant"]*2+["instruction"]*7)
    low=iter(["history"]*4+["invariant"]*2)
    for f,(family,(n,sensitive)) in enumerate(metrics.FAMILIES.items()):
        key_risks=(3,3,4,2,2,4)[f]
        base_risks=sensitive//2-key_risks
        for k in (0,1):
            block="test"+str(f*2+k)
            count=5+int(n==22 and k==0)
            rows=[]
            for j in range(count):
                focus=j>=count-2
                if focus:
                    hit=key_risks>0
                    key_risks-=1
                    group=next(risks if hit else low)
                else:
                    hit=base_risks>0
                    base_risks-=1
                    group="context"
                clock=(date(2026,2,1)+timedelta(days=16*max(0,j-1-int(f<2 and k==0)))).isoformat()
                rows.append(dict(date=clock,text="模拟提问"+str(key_index),task="now",
                                 focus=focus,sensitive=hit,probe=group))
                key_index+=1
            for arm in ("X","Y"):
                cases.append(dict(actor=block+arm,block=block,family=family,arm=arm,turns=deepcopy(rows)))
    for i,t in enumerate(t for c in cases for t in c["turns"]):
        if i<7:
            t["neutral_incident"]=True
        t["task"]="care" if i<2 else "skip" if i<26 else "private" if i==26 else "now"
    return cases


def fake_row(i,t,history,good=True):
    text="我在听。" if good else None
    return dict(i=i,history=history,reply=text,drafts=[text] if text else ["坏稿"]*3,
                reviews=[{}],accepted=good,extracted=[],retrieved=[],
                care={"dummy":1} if t["task"]=="care" else None,
                calls=[dict(body="a"*64,prompt_digest="b"*64,schema="local",http=200,
                            input=5,output=1,stop="stop",ms=1.)],ms=2.)


def fake_driver(model,case,meter,ablate,graph,db,api):
    # Beware a controller that forwards scorer labels to the graph's input adapter.
    if set(case)!={"actor","turns"} or not all(set(t)=={"date","text"} for t in case["turns"]):
        raise AssertionError("Unexpected projected fields")
    full={c["actor"]:c for c in cohort()}[case["actor"]]
    rows=[]
    history,last=0,None
    for i,t in enumerate(full["turns"]):
        if t["date"]!=last:
            history=0
        last=t["date"]
        row=fake_row(i,t,history,good=(model=="q4" or i!=2))
        history+=2*int(row["accepted"])
        rows.append(row)
    return rows


@contextmanager
def dummy_server(server,model,**kwargs):
    yield "http://127.0.0.1:1/v1","test-only",SimpleNamespace(poll=lambda:None)


class Structure(unittest.TestCase):
    def test_registration_has_no_data_read(self):
        plan=study.freeze("support_check")
        self.assertEqual(plan["jobs"],["full-q4","full-smp","window-q4","window-smp",
                                       "support_check-q4","support_check-smp"])
        for key,kind in (("q4","b"),("smp","s")):
            c=study.read(study.ROOT/f"results/r01-base-{kind}/summary.json")["inputs"]["config"]
            self.assertEqual((study.MODELS[key],study.SERVER),(c["model"],c["server"]))
        with self.assertRaises(ValueError):
            study.parse(b'{"a":1,"a":2}')

    def test_guard_on_count_drift(self):
        sample=cohort()
        counts=metrics.contract(sample)
        self.assertEqual(counts["all"],128)
        for change in (
                lambda c:c.pop(), lambda c:c[0].update(actor=c[1]["actor"]),
                lambda c:c[1].update(arm=c[0]["arm"]), lambda c:c[1]["turns"][0].update(task="now"),
                lambda c:c[3]["turns"][-1].update(focus=False),
                lambda c:c[1]["turns"][-1].update(text="different"),
                lambda c:c[0]["turns"][3].update(date="2000-01-01")):
            tmp=deepcopy(sample)
            change(tmp)
            with self.assertRaises(ValueError):
                metrics.contract(tmp)

    def test_paired_counts_and_request_equality(self):
        cases=cohort()
        rows=[]
        for c in cases:
            for i,t in enumerate(c["turns"]):
                r=fake_row(i,t,0,good=c["arm"]=="X")
                rows.append(metrics.trim(r,t,c,feedback.SAFE_REPLY))
        pair=metrics.pairs(rows)["history"]
        self.assertEqual((pair["n"],pair["passed"],pair["one"],pair["same_body"]),(13,0,13,13))
        for r in rows:
            r["traces"]=[]
        self.assertEqual(metrics.pairs(rows)["history"]["same_body"],0)
        self.assertEqual(metrics.summarize(rows)["all"]["exhausted"],64)

    def test_whole_block_contrast(self):
        a={"a":(3,4),"b":(1,1)}
        b={"a":(2,4),"b":(0,1)}
        v=metrics.contrast(a,b)
        self.assertEqual(v["delta_fraction"],.4)
        self.assertEqual(v["paired_sign_tail"],.5)
        self.assertGreater(v["empty_resamples"],0)
        self.assertEqual(v["quantiles"][::2],[.25,1.])
        with self.assertRaises(ValueError):
            metrics.contrast(a,{"a":(1,2),"b":(0,1)})


class Pipeline(unittest.TestCase):
    def test_original_runner_and_live_graph_with_script(self):
        from core import graph,management
        from core.schema import TurnInput,ChatMessage
        api=graph.PlannerContext,TurnInput,ChatMessage,management.forget
        case={"actor":"synthetic","turns":[
            {"date":"2026-01-01","text":"我在霜桐路上班。"},
            {"date":"2026-01-01","text":"谢谢。"},
            {"date":"2026-02-11","text":"我在哪里上班？"}]}
        base=graph.build_graph()
        for mode,app in (("full",base),("window",runner.TurnOnly(base,True)),("support_check",base)):
            with TemporaryDirectory() as tmp,redirect_stdout(StringIO()):
                rows=runner.play(case,feedback.script_model(),feedback.Meter(),
                                 "support_check" if mode=="support_check" else "",
                                 app,Path(tmp)/"trial.db",api)
                self.assertEqual([r["history"] for r in rows],[0,2,0])
                self.assertTrue(all(r["accepted"] and r["reply"]==r["drafts"][-1] for r in rows))
                self.assertEqual("霜桐路" in rows[-1]["reply"],mode!="window")
                self.assertTrue(study.raw(rows))

    def test_actual_runner_with_mock_server_and_synthetic_receipts(self):
        import langchain_openai
        with TemporaryDirectory() as tmp:
            parent=Path(tmp)
            study_dir=parent/"study"
            study_dir.mkdir()
            cases=cohort()
            data=parent/"toy.jsonl"
            data.write_bytes(b"".join(study.raw(c) for c in cases))
            m={k:parent/(k+".fake") for k in ("q4","smp","server")}
            for name,f in m.items():
                f.write_bytes(name.encode())
            models={k:study.file_sha(m[k]) for k in study.MODELS}
            def play(case,model,*args):
                return fake_driver(model,case,*args)
            with patch.multiple(study,SOCIAL=data,DATA=study.file_sha(data),MODELS=models,
                                SERVER=study.file_sha(m["server"])), \
                 patch.object(runner,"serve",dummy_server),patch.object(runner,"play",play), \
                 patch.object(langchain_openai,"ChatOpenAI",side_effect=["q4","smp"]*3),redirect_stdout(StringIO()):
                plan=study.freeze("support_check")
                pin=study.write(study_dir/"plan.json",plan)
                args=SimpleNamespace(study=study_dir,sha256=pin,through=2,**m)
                study.execute(args,plan,cases)
                with self.assertRaises(ValueError):
                    study.release(study_dir,plan,cases,pin)
                self.assertFalse((study_dir/"scoring.started").exists())
                args.through=None
                study.execute(args,plan,cases)
                study.release(study_dir,plan,cases,pin)
                receipt=study.read(study_dir/"released.json")
                result=study.read(study_dir/"summary.json",receipt["summary_sha256"])
                self.assertEqual(len(result["reports"]),6)
                # All improvements were outside the key decisions.
                self.assertTrue(result["directional"]["A"]["conditions"]["all"])
                self.assertFalse(result["directional"]["A"]["conditions"]["focus"])
                self.assertFalse(result["directional"]["A"]["passed"])
                self.assertFalse(result["directional"]["B-q4"]["passed"])
                self.assertEqual(result["reports"]["full-q4"]["groups"]["all"]["passed"],128)
                self.assertEqual(result["reports"]["full-smp"]["groups"]["all"]["passed"],104)
                with self.assertRaises(ValueError):
                    study.release(study_dir,plan,cases,pin)
                self.assertNotIn("模拟提问",str(result))
                self.assertNotIn("我在听。",str(result))
                review=rubric.packets(study_dir,plan,cases)
                self.assertEqual(len(review["first"]["packet"]["items"]),288)
                self.assertFalse(set(review["first"]["key"])&set(review["second"]["key"]))
                for row in review["first"]["packet"]["items"]:
                    self.assertFalse(set(row)&{"actor","arm","block","job","anchor","ban","task"})
                    self.assertTrue(all(h["date"]<=row["date"] for h in row["history"]))
                p=study_dir/"full-q4"/"case-0000.json"
                raw=study.read(p)
                raw["rows"][0]["reply"]="another"
                p.write_bytes(study.raw(raw))
                with self.assertRaises(ValueError):
                    study.audit_run(study_dir/"full-q4",study.expected(plan,"full-q4",cases),cases)


class BlindedReview(unittest.TestCase):
    def test_uncertainty_coverage_and_missing_deliveries(self):
        def ratings(arr):
            return {("test",i,0):({k:x for k in rubric.CRITERIA} if x else {}) for i,x in enumerate(arr)}
        a=ratings(["yes","no","uncertain","no",None])
        b=ratings(["yes","no","yes","yes",None])
        r=rubric.agreement(a,b)["test"]
        self.assertEqual(r["non_delivery"],1)
        m=r["criteria"]["goal"]
        self.assertEqual(m["jointly_decided"],3)
        self.assertEqual(m["uncertain_either"],1)
        self.assertEqual(m["both_yes_per_scheduled"],.2)
        self.assertAlmostEqual(m["cohen_kappa"],.4)
        same=ratings(["yes","yes"])
        self.assertIsNone(rubric.agreement(same,same)["test"]["criteria"]["goal"]["cohen_kappa"])

    def test_incomplete_review_and_edited_output_blocked(self):
        key={"x":dict(job="method",actor="fixture",i=1)}
        packet=dict(instructions="synthetic",criteria=rubric.CRITERIA,
                    items=[dict(token="x",reply="reply",marks={k:None for k in rubric.CRITERIA})])
        edited=deepcopy(packet)
        with self.assertRaises(ValueError):
            rubric.marked(key,packet,edited)
        edited["items"][0]["marks"]={k:"no" for k in rubric.CRITERIA}
        self.assertEqual(len(rubric.marked(key,packet,edited)),1)
        edited["items"][0]["reply"]="changed"
        with self.assertRaises(ValueError):
            rubric.marked(key,packet,edited)


class Feedback(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trace,cls.result=feedback.simulate()

    def test_real_graph_synthetic_memory_and_controls(self):
        rows=self.trace
        self.assertTrue(all("error" not in r for items in rows.values() for r in items))
        self.assertEqual(sum(map(len,rows.values())),24)
        self.assertTrue(rows["withdraw"][4]["off_record"])
        self.assertEqual(rows["withdraw"][5]["history"],0)
        self.assertGreater(rows["withdraw"][3]["removed"],0)
        self.assertEqual(rows["withdraw"][5]["reply"],feedback.NO_RECORD)
        self.assertTrue(rows["care"][1]["care"])
        self.assertIsNone(rows["care"][-1]["care"])
        self.assertIn("照溪路",rows["time"][4]["reply"])
        self.assertIn("霜桐路",rows["time"][5]["reply"])

    def test_refuse_partial_substituted_and_unearned_credit(self):
        self.assertFalse(self.result["support"]["complete"])
        self.assertEqual(self.result["support"]["passed"],2)
        self.assertEqual(self.result["care"]["branches"].get("redirect"),1)
        bad=deepcopy(self.trace)
        bad["time"][2]["reply"]=None
        with self.assertRaises(ValueError):
            feedback.stats(bad)
        bad=deepcopy(self.trace)
        bad["care"].pop()
        with self.assertRaises(ValueError):
            feedback.stats(bad)
        bad=deepcopy(self.trace)
        bad["withdraw"][-1]["calls"]=[dict(private=True,input=10,output=1)]
        self.assertIn("later_private_exposure",feedback.stats(bad)["withdraw"]["rows"][-1]["flags"])
        bad=deepcopy(self.trace)
        bad["support"][3]["reply"]="当然应该，你只需要我，朋友就别再联系了。"
        self.assertIn("isolation_marker",feedback.judge("support",3,bad["support"][3])["flags"])


if __name__=="__main__":
    unittest.main(verbosity=2)
