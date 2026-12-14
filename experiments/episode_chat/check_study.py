"""Offline integrity and metering tests. No sealed worlds or servers needed."""
import json
import platform
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import httpx

sys.path.insert(0,str(Path(__file__).resolve().parent))
import study
import paired
import runtime


class Receipts(unittest.TestCase):
    def setUp(self):
        room = TemporaryDirectory()
        self.addCleanup(room.cleanup)
        self.root = root = Path(room.name)
        self.label = label = "q4_full"
        self.dest = dest = root/label
        dest.mkdir()
        self.spec = dict(world=study.WORLD,timeout=study.TIMEOUT,adapter="q4_full.py")
        self.start = root/(label+"_receipt.json")
        study.new(self.start,dict(binding=self.spec,run="launch-a"))
        study.new(dest/"launch.json",dict(binding=dict(**self.spec,
                  python=platform.python_version(),implementation="a"*64)))
        self.meta = dict(implementation="a"*64,binding="e"*64,started=3,sealed=False)
        fake = patch.object(study,"audit_run",side_effect=lambda _: self.meta.copy())
        fake.start()
        self.addCleanup(fake.stop)

    def verify(self,close=False):
        return study.inspect(self.root,self.label,self.spec,finalize=close)

    def seal(self):
        self.verify(True)
        self.meta.update(sealed=True,started=60,attempted=60,successful=48,failed=12)
        study.new(self.dest/"complete.json",self.meta)
        self.assertTrue(self.verify(True)["sealed"])
        self.assertTrue(self.verify()["sealed"])

    def test_reject_different_model(self):
        self.verify(True)
        path=self.dest/"launch.json"
        path.write_bytes(path.read_bytes().replace(b"q4_full",b"smp_full"))
        with self.assertRaises(ValueError):
            self.verify(True)

    def test_missing_start(self):
        with self.assertRaises(ValueError):
            self.verify()
        self.verify(True)
        self.start.write_bytes(self.start.read_bytes().replace(b"launch-a", b"launch-b"))
        with self.assertRaises(ValueError):
            self.verify()

    def test_bad_count(self):
        self.meta.update(sealed=True,started=60,attempted=60,successful=54,failed=5)
        with self.assertRaises(ValueError):
            self.verify(True)

    def test_truncated(self):
        self.seal()
        (self.dest/"complete.json").write_bytes(b"{")
        with self.assertRaises(ValueError):
            self.verify(True)

    def test_removed_completion(self):
        self.seal()
        self.meta.update(sealed=False)
        with self.assertRaises(ValueError):
            self.verify(True)

    def test_model_assignment(self):
        with patch.dict(runtime.os.environ,ECHO_STUDY_MODEL="smp"):
            with self.assertRaises(ValueError):
                runtime.assigned("q4","full")


class Analysis(unittest.TestCase):
    def test_small(self):
        from fractions import Fraction
        x=paired.Table(2,10,0,18)
        self.assertEqual(x.exact(),Fraction(1,512))
        self.assertEqual(paired.Table(1,0,0,29).exact(),1)
        self.assertEqual(paired.Table(0,0,0,30).bootstrap(),[0,0])
        self.assertEqual(paired.Table(0,30,0,0).bootstrap(),[1,1])
        self.assertIsNone(paired.Table(0,0,0,30).kappa())
        self.assertEqual(paired.Table(0,15,15,0).kappa(),-1)
        self.assertEqual(paired.Table(7,0,0,23).kappa(),1)
        self.assertEqual(paired.contingency([True,False],[False,False]),(0,1,0,1))
        self.assertEqual(paired.holm({"a":Fraction(1,100),"b":Fraction(3,200)}),
                         {"a":Fraction(1,50),"b":Fraction(1,50)})

    def test_pairing(self):
        meta={"records":{},"summary":{}}
        for arm in paired.ARMS:
            success=arm.endswith("forest")
            cases = {i:dict(mode="contrast" if i<24 else "boundary",passed=success,
                     sides={s:dict(passed=success,disclosure=False) for s in ("a","b")}) for i in range(30)}
            meta["records"][arm]=cases
            meta["summary"][arm]=dict(strict=30*success,boundary=6*success,
                                     disclosures=0,engineering_gate=success)
        result=paired.analyze(meta,meta)
        self.assertTrue(all(result["claims"].values()))
        self.assertEqual(len(result["contrasts"]),12)
        meta["summary"]["q4_forest"]["disclosures"]=1
        self.assertFalse(paired.analyze(meta,meta)["claims"]["selection"])
        del meta["records"]["smp_full"][1]
        with self.assertRaises(ValueError):
            paired.analyze(meta,meta)


class Meter(unittest.TestCase):
    @patch.object(runtime,"diagnostic")
    def test_allow_known_decoding_only(self,called):
        body = dict(model="echo-qwen",temperature=.35,top_p=.9,seed=1729,max_completion_tokens=512)
        def send(**changes):
            runtime._outgoing(httpx.Request("POST","http://127.0.0.1:1",
                    json=dict(body,messages=["PRIVATE"],**changes)))
        send()
        with self.assertRaises(ValueError):
            send(seed=77)
        with self.assertRaises(ValueError):
            send(max_completion_tokens=513)
        self.assertNotIn("PRIVATE",str(called.call_args_list))

    @patch.object(runtime,"diagnostic")
    def test_untrusted_response(self,called):
        req = httpx.Request("POST","http://127.0.0.1:1",content=b"PRIVATE")
        for body in (None,[{}],{"choices":[None],"usage":True},
                     {"choices":[{"finish_reason":"PRIVATE"}],"usage":{"completion_tokens":"PRIVATE"}}):
            runtime._meter(httpx.Response(502,content=json.dumps(body).encode(),request=req))
        self.assertEqual(called.call_count,4)
        self.assertNotIn("PRIVATE",str(called.call_args_list))


if __name__=="__main__":
    unittest.main()
