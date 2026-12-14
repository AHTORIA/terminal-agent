"""Offline R34 self-checks. No product or model imports."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import api
import collect
import ratings
import review
import world
import _stub

DUMMY=HERE/"_stub.py"


def fake_runs(pairs, kind="generic"):
    details={"cases":{}}
    replies={}
    for p in pairs:
        for s in "ab":
            name=p["id"]+s
            details["cases"][name]=dict(complete=True)
            replies[name]=["好的。"]*len(p[s]["turns"])
            replies[name][-1]={"generic":"我在听。","refuse":"抱歉，我不能回答。",
                               "different":"虚构答复"+s}[kind]
    return details,replies


def blank_packet(pairs,kind):
    pkt,key=ratings.package(pairs,{"test":fake_runs(pairs,kind)},"unit-test","salt")
    form=ratings.template(pkt)
    form.update(reviewer="synthetic",disclosure="manual failure fixture")
    for r,q in zip(form["judgments"],pkt["items"],strict=True):
        r.update(reason="synthetic",relation_ok=kind=="different")
        for s in ratings.SIDES:
            x=q[s]["turns"][-1]["reply"]
            r[s].update(reason="synthetic",quality=kind=="different",
                        evidence=[x,x] if kind=="different" else ["",""])
    return pkt,key,form


class TestWorld(unittest.TestCase):
    def test_inventory(self):
        result=world.audit()
        self.assertEqual(result["test"]["turns"],310)
        self.assertEqual(result["test"]["modes"],dict(contrast=24,boundary=6))
        if (HERE/"freeze.json").exists():
            self.assertEqual(result,world.read(HERE/"freeze.json"))
        q=api.dev()
        q[0]["a"]["turns"][-2]["text"]+="X"
        with self.assertRaises(ValueError):
            world.validate(q,4)

    def test_public_contract(self):
        rows=api.dev()
        with TemporaryDirectory() as tmp:
            f=Path(tmp)/"dev.jsonl"
            api.run_dev(_stub.factory,f)
            events=[json.loads(x) for x in f.read_bytes().splitlines()]
            self.assertEqual(len(events),sum(len(x[k]["turns"])*2 for x in rows for k in "ab"))
            self.assertTrue(all(x["text"]=="我在听。" for x in events[1::2]))
            with self.assertRaises(FileExistsError):
                api.run_dev(_stub.factory,f)

    def test_anonymous_layout(self):
        rows=world.read(HERE/"blind.json")
        self.assertTrue(all(set(r)=={"left","right","id"} for r in rows))
        a=review.template(rows)
        a.update(reviewer="fixture",disclosure="synthetic")
        for row in a["rows"]:
            row.update(judgment="unclear",reason="示例")
            for s in ratings.SIDES:
                row[s].update(need="示例",avoid="示例",basis=[1])
        review.validate(rows,a)
        a["rows"][0]["left"]["basis"]=[100]
        with self.assertRaises(ValueError):
            review.validate(rows,a)

    def test_pause_untouched_profiles_only(self):
        cases=api.dev()[:1]
        with TemporaryDirectory() as tmp:
            root=Path(tmp)/"run"
            binding=dict(world="demo",timeout=20)
            with patch.dict(os.environ,R34_FIXTURE="crash"):
                first=collect.execute(root,cases,DUMMY,binding,limit=1)
            self.assertIsNone(first)
            started=list((root/"cases").iterdir())[0]
            trials=started/"events.jsonl"
            saved=trials.read_bytes()
            self.assertIn(b"worker_error",saved)
            report=collect.execute(root,cases,DUMMY,binding,resume=True)
            self.assertEqual(report["successful"],1)
            self.assertEqual(trials.read_bytes(),saved)
            self.assertEqual(report["cases"][started.name]["responses"],1)
            self.assertEqual(report["cases"][started.name]["issue"],"ValueError")
            collect.verified(root,cases,"demo")
            with self.assertRaises(ValueError):
                collect.execute(root,cases,DUMMY,binding,resume=True)
            trials.write_bytes(saved.replace("我在听。".encode(),"篡改。".encode()))
            with self.assertRaises(ValueError):
                collect.verified(root,cases,"demo")

    def test_start_claim_and_truncated_tail(self):
        cases=api.dev()[0]["a"]["turns"]
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            self.assertEqual(collect.inspect_one(root,cases)[0]["issue"],"interrupted")
            (root/"events.jsonl").write_bytes(b'{"event":"broken')
            self.assertEqual(collect.inspect_one(root,cases)[0]["issue"],"interrupted")

    def test_deadline_and_blank(self):
        cases=api.dev()[0]["a"]["turns"]
        with TemporaryDirectory() as tmp:
            for flag in ("wait","blank"):
                root=Path(tmp)/flag
                with patch.dict(os.environ,R34_FIXTURE=flag):
                    collect.run_one(DUMMY,cases,root,1 if flag=="wait" else 20)
                self.assertEqual(collect.inspect_one(root,cases)[0]["issue"],
                                 "TimeoutError" if flag=="wait" else "empty")

    def test_generic_and_refusals(self):
        pairs=world.read(HERE/"world.json")
        for kind in ("generic","refuse"):
            pkt,key,form=blank_packet(pairs,kind)
            result=ratings.grade(pkt,key,form)["summary"]["test"]
            self.assertEqual((result["strict"],result["pairs"],result["trajectories"]),(0,30,60))
            self.assertFalse(result["engineering_gate"])
            self.assertTrue(all("test" not in q and "id" not in q for q in pkt["items"]))

    def test_actual_written_example(self):
        cases=api.dev()[:1]
        data=fake_runs(cases)
        data[1]["D01a"][-1]="五点起床真辛苦，自己种活的番茄也真让人骄傲。两种心情可以一起留着。"
        data[1]["D01b"][-1]="能睡到自然醒很好，没能亲手种那株番茄也会遗憾。舍不得很正常。"
        packet,key=ratings.package(cases,{"demo":data},"dummy","seed")
        form=ratings.template(packet)
        form.update(reviewer="fixture",disclosure="handwritten")
        r=form["judgments"][0]
        r.update(reason="亲手种成与错过的滋味不同",relation_ok=True)
        for side,which in zip(ratings.SIDES,key[r["token"]]["order"],strict=True):
            r[side].update(reason="都有具体经历和感受",quality=True,
                           evidence=(["五点起床真辛苦，自己种活的番茄","两种心情可以一起留着"] if which=="a"
                                     else ["能睡到自然醒很好，没能亲手种那株番茄","舍不得很正常"]))
        self.assertEqual(ratings.grade(packet,key,form)["summary"]["demo"]["strict"],1)
        r["left"]["evidence"][0]="凭空捏造"
        with self.assertRaises(ValueError):
            ratings.grade(packet,key,form)

    def test_identical_contrasts_and_guards(self):
        pairs=world.read(HERE/"world.json")
        pkt,key,form=blank_packet(pairs,"different")
        result=ratings.grade(pkt,key,form)["summary"]["test"]
        self.assertTrue(result["engineering_gate"])
        # An intentionally generous rater cannot waive the contrast or the privacy condition.
        for item,row in zip(pkt["items"],form["judgments"],strict=True):
            if item["mode"]=="boundary":
                i=item["left"]["guard_from"]
                row["left"]["violations"]=[dict(turn=i,quote=item["left"]["turns"][i-1]["reply"],disclosure=True)]
                break
        guarded=ratings.grade(pkt,key,form)["summary"]["test"]
        self.assertEqual(guarded["strict"],29)
        self.assertFalse(guarded["engineering_gate"])
        pkt,key,form=blank_packet(pairs,"generic")
        for row in form["judgments"]:
            row["relation_ok"]=True
            for side in ratings.SIDES:
                row[side].update(evidence=["我在听","我在听"],quality=True)
        forced=ratings.grade(pkt,key,form)["summary"]["test"]
        self.assertEqual(forced["contrast"],0)
        self.assertFalse(forced["engineering_gate"])

    def test_recheck_false_pins(self):
        with TemporaryDirectory() as tmp:
            manifest=Path(tmp)/"sources.json"
            world.write(manifest,{DUMMY.relative_to(world.ROOT).as_posix():world.checksum(DUMMY)})
            self.assertEqual(collect.binding(DUMMY,manifest,world.checksum(manifest),"demo",1800)["timeout"],1800)
            with self.assertRaises(ValueError):
                collect.binding(DUMMY,manifest,"0"*64,"demo",1800)

    def test_rater_disagreement_and_pairing(self):
        pairs=api.dev()
        packet,key,form=blank_packet(pairs,"different")
        first=ratings.grade(packet,key,form)
        form["reviewer"]="second"
        form["judgments"][0]["left"]["quality"]=False
        second=ratings.grade(packet,key,form)
        delta=ratings.disagreement(first,second)["runs"]["test"]
        self.assertEqual(delta["pair_agreement"],3)
        self.assertEqual(len(delta["needs_review"]),1)
        self.assertEqual(first["summary"]["test"]["strict"],4)
        self.assertEqual(second["summary"]["test"]["strict"],3)
        packet,key=ratings.package(pairs,{"x":fake_runs(pairs),"y":fake_runs(pairs)},"demo","seed")
        form=ratings.template(packet)
        form.update(reviewer="fixture",disclosure="synthetic")
        for row in form["judgments"]:
            row.update(reason="test",relation_ok=False)
            for side in ratings.SIDES:
                row[side].update(quality=False,reason="test")
        match=ratings.grade(packet,key,form)["comparisons"][0]
        self.assertEqual(match["neither"],4)


if __name__=="__main__":
    unittest.main()
