"""Protocol-only test doubles. No real method and no challenge items are loaded."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from benchmarks.rescope import run
from benchmarks.rescope.worker import INPUT, validate

ADAPTER = r'''
import os
import sys
import time
from sibling import PLACE
assert PLACE=="local"
assert os.environ["R32_PRIOR_HOME"]=="prior"
assert os.environ["R30_LEGACY_HOME"]=="legacy"
assert sys.flags.isolated and sys.dont_write_bytecode and sys.flags.utf8_mode
class TestProfile:
    def __init__(self):
        self.closed=False
        self.calls=0

    def step(self,*,text,now,new_session):
        self.calls+=1
        if text=="check_fresh":
            assert self.calls==1
        if text=="hard_fault":
            print("before_exit",file=sys.stderr,flush=True)
            os._exit(17)
        if text=="invalid":
            return {"corrected":None}
        if text=="raise":
            raise RuntimeError("test fault")
        if text=="hang":
            time.sleep(30)
        if text=="close_fault":
            self.closed=True
        return {"active":{},"base":{},"timed":{},"corrected":False}

    def close(self):
        if self.closed:
            raise ValueError("fault on close")

def factory():
    return TestProfile()
'''

EMPTY = dict(active={},base={},timed={},corrected=False)


def toy(ident,*texts):
    turns=[dict(text=text,now=f"2026-01-01T15:00:{i:02d}+08:00",new_session=(i==0),
                expected=EMPTY,probe="utterance") for i,text in enumerate(texts)]
    return dict(id=ident,turns=turns,focus=len(turns)-1,slot="support",kind="test",
                polarity="neutral",role="unlicensed",flagged=False)


class Harness(unittest.TestCase):
    def setUp(self):
        wd=tempfile.TemporaryDirectory(prefix="fixture-",dir=HERE)
        self.addCleanup(wd.cleanup)
        self.out=Path(wd.name)
        self.adapter=self.out/"toy.py"
        self.adapter.write_text(ADAPTER,encoding="utf8")
        (self.out/"sibling.py").write_text('PLACE="local"',encoding="utf8")
        run.save(self.out/"header.json",dict(settings="dummy"))
        env=patch.dict("os.environ",{"R32_PRIOR_HOME":"prior","R30_LEGACY_HOME":"legacy"})
        env.start()
        self.addCleanup(env.stop)

    def evaluate(self,cases,timeout=10):
        with redirect_stdout(StringIO()):
            run.collect(cases,self.adapter,self.out,timeout)
        sha=run.finalize(cases,self.out,True)
        self.assertEqual(run.finalize(cases,self.out,False),sha)
        return run.read(self.out/"summary.json")

    def test_hard_exit(self):
        first=toy(1,"ok","hard_fault","never")
        cases=[first,toy(2,"check_fresh")]
        s=self.evaluate(cases)
        self.assertEqual(s["strict"],dict(correct=1,n=2))
        self.assertEqual(s["joint"],dict(correct=0,n=1))
        self.assertEqual(s["turns"],dict(correct=2,n=4))
        self.assertEqual(s["no_prediction"],dict(count=2,n=4))
        self.assertEqual(s["neutral_storage"],dict(correct=1,n=2))
        self.assertEqual(s["field_base"],dict(correct=2,n=4))
        self.assertEqual(s["cases"][0]["first_error"],1)
        r=run.load_case(self.out/"0000",first)
        self.assertEqual([t["status"] for t in r["turns"]],["ok","failed","skipped"])
        self.assertEqual(r["error"]["exit_code"],17)
        self.assertIn("before_exit",(self.out/r["error"]["stderr"]).read_text())
        self.assertTrue((self.out/"worker-0001.stderr.log").exists())
        run.collect(cases,self.adapter,self.out,10)
        target=self.out/"0000"/"00.json"
        rec=run.read(target)
        rec["prediction"]["corrected"]=True
        target.write_bytes(run.dumps(rec))
        with self.assertRaises(ValueError):
            run.finalize(cases,self.out,False)

    def test_bad_schema_exception_and_close_fault(self):
        cases=[toy(1,"invalid"),toy(2,"raise"),toy(3,"close_fault"),toy(4,"check_fresh")]
        s=self.evaluate(cases)
        self.assertEqual(s["worker_fault_cases"],{"turn":2,"close":1})
        self.assertEqual(s["strict"]["correct"],2)
        self.assertEqual(s["no_prediction"]["count"],2)
        self.assertIn("RuntimeError",(self.out/"worker-0001.stderr.log").read_text())

    def test_timeout(self):
        s=self.evaluate([toy(1,"hang","never"),toy(2,"check_fresh")],timeout=1.5)
        self.assertEqual(s["strict"]["correct"],1)
        self.assertEqual(run.read(self.out/"0000"/"error.json")["kind"],"TimeoutError")

    def test_open_fault(self):
        self.adapter.write_text("raise RuntimeError('diagnostic')",encoding="utf8")
        s=self.evaluate([toy(1,"ok")])
        self.assertEqual(s["worker_fault_cases"],{"open":1})
        self.assertEqual(s["strict"]["correct"],0)
        self.assertEqual((self.out/"0000"/"00.json").is_file(),True)

    def test_parent_restart_keeps_prefix(self):
        first=toy(1,"hard_fault","ok")
        folder=self.out/"0000"
        folder.mkdir()
        run.save(folder/"start.json",dict(id=1,case=run.digest(first)))
        item={k:first["turns"][0][k] for k in INPUT}
        run.save(folder/"00.json",dict(index=0,input=run.digest(item),status="ok",prediction=EMPTY))
        s=self.evaluate([first,toy(2,"check_fresh")])
        self.assertFalse((self.out/"worker-0000.stderr.log").exists())
        self.assertEqual(s["worker_fault_cases"],{"parent_interrupted":1})
        self.assertEqual(s["turns"],dict(correct=2,n=3))

    def test_profiles_are_fresh(self):
        s=self.evaluate([toy(1,"check_fresh"),toy(2,"check_fresh")])
        self.assertEqual(s["joint"],dict(correct=1,n=1))
        self.assertEqual(len(list(self.out.glob("worker-*.stderr.log"))),1)

    def test_cli_with_synthetic_manifest(self):
        root=self.out/"benchmarks"/"rescope"
        root.mkdir(parents=True)
        script=root/"run.py"
        cases=[toy(1,"ok","hard_fault","never"),toy(2,"check_fresh")]
        for name in ("run.py","worker.py","scoring.py"):
            shutil.copyfile(HERE/name,root/name)
        (root/"PROTOCOL.md").write_text("test-only",encoding="utf8")
        run.save(root/"cases.json",cases)
        digest=run.digest({f.name:run.checksum(f) for f in root.iterdir()})
        out=self.out/"result"
        def invoke(command,where=out,frozen=digest,registered=True):
            args=[sys.executable,"-I","-B","-X","utf8",str(script),command,
                  "--adapter",str(self.adapter),"--out",str(where),"--freeze",frozen]
            if registered:
                args.append("--registered")
            return subprocess.run(args,cwd=self.out,capture_output=True,timeout=20)
        self.assertNotEqual(invoke("launch",frozen="wrong").returncode,0)
        self.assertNotEqual(invoke("launch",registered=False).returncode,0)
        self.assertFalse(out.exists())
        result=invoke("launch")
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(run.read(out/"summary.json")["turns"],dict(correct=2,n=4))
        self.assertEqual(invoke("verify").returncode,0)
        self.assertNotEqual(invoke("launch").returncode,0)
        self.assertNotEqual(invoke("resume").returncode,0)
        second=self.out/"interrupted"
        second.mkdir()
        shutil.copyfile(out/"header.json",second/"header.json")
        (second/"0000").mkdir()
        for name in ("start.json","00.json"):
            shutil.copyfile(out/"0000"/name,second/"0000"/name)
        self.assertEqual(invoke("resume",second).returncode,0)
        self.assertEqual(invoke("verify",second).returncode,0)
        self.assertEqual(run.read(second/"summary.json")["worker_fault_cases"],{"parent_interrupted":1})
        self.assertFalse((second/"worker-0000.stderr.log").exists())
        self.adapter.write_text("raise SystemExit",encoding="utf8")
        self.assertNotEqual(invoke("verify").returncode,0)

    def test_validator(self):
        for update in [dict(corrected=1),dict(timed={"care":{"value":"allow","until":"9:00"}}),
                       dict(active={"length":"wrong"}),dict(base={"name":False}),dict(unknown={})]:
            with self.assertRaises(ValueError):
                validate({**EMPTY,**update})


if __name__=="__main__":
    unittest.main()
