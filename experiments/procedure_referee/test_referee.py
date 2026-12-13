"""Synthetic fixtures only. No calls to model, official scorer, or study directories."""
import io
import json
from pathlib import Path
import sys
import tarfile
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import ledger
import rules
import verify

DUMMY = "demo"
SHA = "1"*64


def labels(different=True):
    def item(attr, context, index):
        choices=list(rules.MENU[attr])
        return dict(persona_id=DUMMY, allowed_settings=choices, attribute=attr,
                    context=context, setting=choices[index])
    final=[item(attr,c,int(different and c=="personal" and attr=="verbosity"))
           for c in ("work","personal") for attr in rules.MENU]
    pre=[item(x,"work",1) for x in reversed(tuple(rules.MENU)[:5])]
    return dict(zip(rules.ITEMS,pre+final,strict=True))


def schedule():
    rows=["steps:"]
    def emit(name,kind,policy):
        rows.extend(["- step_id: "+name,"  placeholder: false","  stage_policy: "+policy,"  kind: "+kind])
    for i in range(1,95):
        emit(f"acc_{i:03}","accumulation","commit")
        if i<=5:
            emit(f"pre_{i:02}","pre_event_probe","discard")
            emit(f"evolv_{i:02}","forced_event","commit")
    for i in range(1,29):
        emit(f"fin_{i:02}","final_probe","discard")
    return "\n".join(rows)


def scores():
    return {(m,b):{a:{p:dict(psa=12, pet=1, windows=1, errors=0) for p in rules.PEOPLE}
                   for a in rules.ARMS[b]} for m in rules.MODELS for b in rules.BUDGETS}


def fake_call(stage="edit"):
    return dict(stage=stage,body=SHA,prompt_digest=SHA,ms=5,input=8,output=4,http=200,
                stop="stop",output_limit={"read":160,"edit":1536,"extract":256}[stage])


def fake_event(n=1,stage="edit",value="old",cap=1):
    return dict(stage=stage,http=[fake_call(stage) for _ in range(n)],cap=cap,key=SHA,error=None,value=value)


class Endpoints(unittest.TestCase):
    def test_intersection_not_lower_order(self):
        data=labels()
        info=rules.matrix(data,DUMMY)
        x=[data[k]["setting"] for k in rules.ITEMS]
        y=x.copy()
        # Non-adjacent early/final pairing and two opposite single-order misses.
        x[5],y[6]=None,None
        x[16]=y[16]=None
        x[18]=y[18]=rules.MENU["topic_management"][1]
        y[0]=None
        result,ix=rules.evaluate(info,dict(forward=x,reverse=y))
        self.assertEqual(result["metrics"]["forward"]["counts"]["psa"],[25,28])
        self.assertEqual(result["metrics"]["reverse"]["counts"]["psa"],[25,28])
        self.assertEqual(result["both"]["counts"],dict(psa=[24,28],pre=[4,5],pet=[2,5],cs=[0,1]))
        self.assertEqual(result["both"]["changed"],[3,5])
        self.assertEqual(result["both"]["other"],[21,23])
        self.assertEqual(result["both"]["auxiliary"]["e4_cellwise"],.7)
        self.assertEqual(result["agreement_wrong"],1)
        self.assertEqual(result["both_invalid"],1)
        self.assertEqual(result["unequal"],3)
        self.assertEqual(ix["forward"][5],-1)
        self.assertEqual(result["both"]["auxiliary"]["e3_cellwise"],.5)

    def test_zero_context_and_missing_rows(self):
        data=labels(False)
        info=rules.matrix(data,DUMMY)
        res,_=rules.evaluate(info,{k:[None]*33 for k in rules.ORDERS})
        self.assertIsNone(res["metrics"]["forward"]["cs"])
        self.assertEqual(res["both"]["counts"]["cs"],[0,0])
        self.assertEqual(res["both_invalid"],33)
        self.assertEqual(res["metrics"]["reverse"]["invalid"],33)
        with self.assertRaises(ValueError):
            rules.evaluate(info,dict(forward=[None]*33,reverse=[None]*32))
        data["pre_01"]=data["pre_02"]
        with self.assertRaises(ValueError):
            rules.matrix(data,DUMMY)

    def test_exact_string_not_position(self):
        self.assertEqual(rules.canonical("tone_formality","Formal"),2)
        for s in (" formal ", "FORMAL","2",True,2,None):
            self.assertEqual(rules.canonical("tone_formality",s),-1)
        self.assertNotEqual(ledger.menu_digest("verbosity","forward"),ledger.menu_digest("verbosity","reverse"))
        row=fake_event(stage="read", value=dict(choice="Formal", domain="personal"))
        row["http"][0]["schema_digest"]=ledger.menu_digest("tone_formality","reverse")
        item=dict(key=SHA,guide_chars=20,guide_sha=SHA,choice="Formal",domain="personal")
        self.assertEqual(ledger.answer(row,item,"tone_formality","reverse"),"Formal")
        with self.assertRaises(ValueError):
            ledger.answer(row,item,"tone_formality","forward")
        with self.assertRaises(ValueError):
            ledger.answer(dict(row,error="timeout",value=None),item,"tone_formality","reverse")

    def test_plan(self):
        p=verify.registration()
        jobs=list(verify.sequence(p))
        self.assertEqual((len(jobs),sum(len(rules.ARMS[j[3]]) for j in jobs)),(12,282))
        self.assertEqual(verify.schedule(schedule()), [1,3,5,7,9]+[99]*28)
        with self.assertRaises(ValueError):
            verify.schedule(schedule().replace("discard","commit",1))

    def test_actor_level_inference(self):
        data=scores()
        self.assertFalse(any(rules.decision(data)["verdict"].values()))
        for key, rows in data.items():
            for p in rules.PEOPLE:
                rows["k_advice"][p].update(psa=13,pet=2)
                if key[1]=="native":
                    rows["signal_gradient7"][p]["psa"]=13
                    rows["signal_prompt_memory7"][p]["psa"]=13
        result=rules.decision(data)
        self.assertTrue(all(result["verdict"].values()))
        self.assertEqual(result["profiles"]["q4_cap"]["comparisons"]["k_advice-last"]["psa"]["two_sided_sign"],[2,8])
        cohort=data["q4","cap"]
        cohort["last"][rules.PEOPLE[1]]["psa"]=14
        cohort["metaprompt_one7"][rules.PEOPLE[0]]["psa"]=15
        cohort["k_scope0"][rules.PEOPLE[0]]["pet"]=5
        data["smp","cap"]["k_commit"][rules.PEOPLE[-1]]["pet"]=4
        data["q4","native"]["signal_gradient7"][rules.PEOPLE[0]]["psa"]=10
        revised=rules.decision(data)["verdict"]
        self.assertEqual(revised,dict(P1=False,P2=False,P3=False,P4=False,P5=True,P6=False))

    def test_frozen_winner_not_per_person_max(self):
        data=scores()
        for person,arm in zip(rules.PEOPLE,rules.EDITORS):
            data["q4","cap"][arm][person]["psa"]=14
            data["q4","cap"]["k_advice"][person]["psa"]=13
        result=rules.decision(data)
        self.assertTrue(result["verdict"]["P2"])
        self.assertEqual(len(result["profiles"]["q4_cap"]["strongest_official"]),3)
        self.assertLess(result["profiles"]["q4_cap"]["reselected_quantiles"][0],0)


class Evidence(unittest.TestCase):
    def test_full_shared_job(self):
        """Two consumers, one physical copy of each 99+66 events, one failed reader."""
        arms = ("last", "k_advice")
        raw = labels(False)
        info = rules.matrix(raw,DUMMY)
        files = {}
        def save(name,obj):
            files[name]=obj
        def expected(n):
            return dict(attempts=n,http_200=n,tokens_metered=n,prompt=8*n,output=4*n,
                        finish={"stop":n} if n else {},functions={},http_seconds=.005*n)
        def expense(n):
            return dict(attempts=n,http_200=n,complete_usage=n,unknown_usage=0,
                        prompt=8*n,output=4*n,milliseconds=5*n)
        config = dict(sessions=99,cap="cap")
        save("config.json",config)
        save("verified.json",dict(readings=[dict(reason="eligible")]*99,usage=expected(99)))
        for i in range(99):
            save(f"signals/{i:03}.json",fake_event(stage="extract",value={}))
        outcomes, published = {}, {}
        for order in rules.ORDERS:
            mapped = []
            for i,uid in enumerate(rules.ITEMS):
                attr=raw[uid]["attribute"]
                key=ledger.digest([order,i])
                value=dict(choice=raw[uid]["setting"],domain="unclear")
                event=fake_event(stage="read",value=value)
                event["key"]=key
                event["http"][0]["schema_digest"]=ledger.menu_digest(attr,order)
                if i==0:
                    event.update(value=None,error="ValueError")
                    value=dict(choice=None,domain=None)
                mapped.append(dict(key=key,guide_sha=SHA,guide_chars=10,**value))
                save("reads/"+key+".json",event)
            trial=dict(choices=mapped,failures=[[0,"ValueError"]],reader=expected(33))
            outcomes[order]=trial
            published[order]=dict(reader=expense(33),digest=ledger.digest(trial),
                                  choices=[-1,1,1,1,1]+[0]*28,
                                  metrics=dict(psa=1.0,cs=None,pet=.8,invalid=1,
                                               counts=dict(psa=[28,28],pre=[4,5],pet=[4,5],cs=[0,0]),
                                               auxiliary=dict(e3_cellwise=None,e4_cellwise=.9)))
        summary=dict(editor=expense(0),changes=0,editor_errors={},editor_windows=0,outcomes=published,
                     both_orders=dict(psa=[28,28],pre=[4,5],pet=[4,5],cs=[0,0]),order_sensitive=0)
        report=dict(run=config,algorithms={k:summary for k in arms},distinct_http_for_selected=expense(165))
        account=dict(extraction=expense(99),editor=expense(0),readers={k:expense(33) for k in rules.ORDERS},
                     editor_cap=99,failed_edits=0,failed_extractions=0,slots_without_http=0,logical=expense(165),
                     amortized=expense(82.5),failed_reads={"forward":1,"reverse":1})
        proof=dict(arms={k:account for k in arms},physical=expense(165),logical=expense(330))
        for k in arms:
            save(k+"/predictions.json",dict(arm=k,shared_extraction=expected(99),updates=[],
                                           editor=expected(0),outcomes=outcomes))
        with TemporaryDirectory() as work, patch.dict(ledger.ARMS,{"cap":arms}):
            root=Path(work)
            for k,v in files.items():
                path=root/k
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_text(json.dumps(v),encoding="utf8")
            def verify_job():
                return ledger.audit_job(root,ledger.inventory(root),proof,report,"cap",info,
                                        [1,3,5,7,9]+[99]*28)
            got=verify_job()
            self.assertEqual(got["arms"]["last"]["both_invalid"],1)
            self.assertEqual(got["physical"]["attempts"],165)
            self.assertEqual(got["logical"]["attempts"],330)
            self.assertEqual(got["arms"]["k_advice"]["amortized"]["attempts"],82.5)
            proof["physical"]["attempts"]=330
            with self.assertRaises(ValueError):
                verify_job()
            proof["physical"]["attempts"]=165
            (root/"unresolved.pending").touch()
            with self.assertRaises(ValueError):
                verify_job()

    def test_budget_and_missing_usage(self):
        x=fake_event(2)
        with self.assertRaises(ValueError):
            ledger.charge(x,"edit",1)
        x["cap"]=None
        self.assertEqual(len(ledger.charge(x,"edit",None)),2)
        x["http"][1]["input"]=None
        self.assertEqual(ledger.cost(x["http"])["unknown_usage"],1)
        x["http"][0]["output"]=1537
        with self.assertRaises(ValueError):
            ledger.charge(x,"edit",None)
        y=dict(fake_event(0,value=None,cap=0),error="exhausted")
        self.assertEqual(ledger.charge(y,"edit",0),[])
        with self.assertRaises(ValueError):
            ledger.charge(dict(y,error=None),"edit",0)

    def test_carry_forward(self):
        for text,reason in ((" ","empty"),("a"*6145,"over_capacity"),(None,"budget_during_edit")):
            item=dict(changed=False,guide_size=3,new_hash=ledger.digest("old"),attempted=1,failure=reason)
            row=fake_event(value=text)
            row.update(error=reason if text is None else None)
            self.assertEqual(ledger.check_edit(item,row,"old"),"old")
            with self.assertRaises(ValueError):
                ledger.check_edit(dict(item,changed=True),row,"old")

    def test_flush_and_skip(self):
        early=[2,8,10,15,17]
        readings=[dict(reason="skip") for _ in range(99)]
        readings[8]["reason"]="eligible"
        self.assertEqual(ledger.window_ends("signal_gradient7",early,readings),[10])
        self.assertEqual(ledger.window_ends("gradient7",early,readings)[:6],[2,8,10,15,17,24])
        self.assertEqual(ledger.window_ends("prompt_memory1",early,readings),list(range(1,100)))

    def test_synthetic_tar(self):
        with TemporaryDirectory() as work:
            root=Path(work)
            location=root/(DUMMY+".tar.gz")
            with tarfile.open(location,"w:gz") as f:
                for key,val in {"session/run_plan.yaml":schedule(),
                    **{"round_1/judge_input/"+k+"/ground_truth.json":json.dumps(v) for k,v in labels().items()}}.items():
                    info=tarfile.TarInfo(DUMMY+"/"+verify.CONDITION+"/"+key)
                    info.size=len(val.encode())
                    f.addfile(info,io.BytesIO(val.encode()))
            targets,cuts=verify.released_data(root,DUMMY,ledger.fingerprint(location))
            self.assertEqual(cuts,[1,3,5,7,9]+[99]*28)
            self.assertEqual(targets,rules.matrix(labels(),DUMMY))
            with self.assertRaises(ValueError):
                verify.released_data(root,DUMMY,SHA)

    def test_release_gate(self):
        with TemporaryDirectory() as work:
            p=Path(work)/"proof"
            report=p.with_name("report")
            p.write_bytes(b"{}")
            report.write_bytes(b"[]")
            a,b=map(ledger.fingerprint,(p,report))
            p.with_name(a+".started").write_text(verify.PIN,encoding="utf8")
            with self.assertRaises(FileNotFoundError):
                verify.receipt(p,report,a,b)
            rec=dict(plan_sha256=verify.PIN,proof_sha256=a,report_sha256=b)
            p.with_name(a+".released.json").write_text(json.dumps(rec),encoding="utf8")
            verify.receipt(p,report,a,b)
            p.with_name("proof.pending").touch()
            with self.assertRaises(ValueError):
                verify.receipt(p,report,a,b)

    def test_chronology(self):
        with TemporaryDirectory() as work:
            d=Path(work)
            self.assertFalse(verify.timeline(d,["demo"])["verified"])
            def write(name, **data):
                (d/name).write_text(json.dumps(data),encoding="utf8")
            write("matrix.started",plan=verify.PIN,launcher=verify.LAUNCHER,commands=SHA,
                  jobs=["demo"],start="2026-01-01T01:00:00+00:00")
            write("matrix.finished",plan=verify.PIN,end="2026-01-01T01:00:03+00:00")
            write("demo.started",plan=verify.PIN,start="2026-01-01T01:00:01+00:00")
            (d/"demo.log").write_bytes(b"synthetic")
            write("demo.exit",log=ledger.fingerprint(d/"demo.log"),code=0,end="2026-01-01T01:00:02+00:00")
            self.assertEqual(verify.timeline(d,["demo"])["durations"]["demo"],1)
            write("matrix.finished",plan=verify.PIN,end="2026-01-01T01:00:01+00:00")
            with self.assertRaises(ValueError):
                verify.timeline(d,["demo"])


if __name__=="__main__":
    unittest.main()
