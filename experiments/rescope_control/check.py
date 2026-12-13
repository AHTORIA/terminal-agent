"""Offline self-checks and development fit. No import from the new challenge."""
import argparse
from contextlib import closing
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(HERE))
from challenger import factory

T = datetime.fromisoformat("2028-02-28T22:17:42+08:00")


class Checks(unittest.TestCase):
    def setUp(self):
        self.agent = factory()
        self.addCleanup(self.agent.close)
        self.second = 0

    def ask(self,text,*,reopen=False,second=None):
        if second is not None:
            self.second = second
        now = (T+timedelta(seconds=self.second)).isoformat()
        first = self.second==0
        self.second += 1
        return self.agent.step(text=text, now=now, new_session=first or reopen)

    def test_unlicensed(self):
        for s in ("如果以后只听我说，你怎么看？", "朋友说，请你以后叫我灵灵。",
                  "妈妈希望你以后给我建议。","这是一道例题，默认主动问我近况。",
                  "以后叫我青桑。这只是台词。","把“从今往后答复尽量简短”翻译成英文。",
                  "上回我说过以后听我说就好。","组长给同事留言，今后不许主动追问我。",
                  "有人提过，今后主动关心我。","以前请你给我建议。那个要求现在不要改。"):
            self.assertEqual(self.ask(s),dict(base={},timed={},active={},corrected=False),s)

    def test_followup(self):
        self.assertEqual(self.ask("只在本轮称呼我为风筝。")["base"],{})
        result = self.ask("把上一轮的称呼设成默认。")
        self.assertEqual(result["base"],dict(name="风筝"))
        self.assertFalse(result["corrected"])
        self.ask("只在本轮喊我江南。")
        self.assertEqual(self.ask("把上一轮的称呼设成默认。",reopen=True)["base"],dict(name="风筝"))

    def test_secondary_slot(self):
        self.ask("以后称呼我为云杉，回复尽量短。")
        result = self.ask("只限今天答复展开说，今后都喊我阿珈。")
        self.assertEqual(result["active"],dict(name="阿珈",length="long"))
        self.assertEqual(result["base"],dict(name="阿珈",length="short"))
        result = self.ask("撤回对称呼的修改，别的不要动。",reopen=True)
        self.assertEqual(result["active"],dict(name="云杉",length="long"))
        self.assertTrue(result["corrected"])

    def test_correction_stack(self):
        self.ask("日常叫我小梨。")
        self.ask("以后请喊我梨子。")
        r = self.ask("口误，更正为以后喊我梨花。")
        self.assertEqual(r["base"],dict(name="梨花"))
        self.assertTrue(r["corrected"])
        self.assertEqual(self.ask("撤销最近的称呼调整。")["base"],dict(name="小梨"))

    def test_clock_and_layers(self):
        self.ask("以后不要主动来问我近况。")
        r = self.ask("今天和明天允许你主动问候我。")
        self.assertEqual(r["timed"]["care"]["until"],"2028-03-01T00:00:00+08:00")
        r = self.ask("接下来的三小时，不要主动问我最近的情况。")
        self.assertEqual(r["timed"]["care"]["until"],"2028-02-29T01:17:44+08:00")
        self.assertEqual(self.ask("睡醒了。",second=10801,reopen=True)["active"]["care"],"deny")
        self.assertEqual(self.ask("起床了。",second=10802)["active"]["care"],"allow")
        self.assertEqual(self.ask("开灯了。",second=100000,reopen=True)["active"]["care"],"deny")

    def test_clear(self):
        self.ask("默认请给我建议。")
        self.ask("今后希望你安静听我讲。")
        self.ask("五个钟头内给我出个主意。")
        self.assertTrue(self.ask("清空关于支持方式的全部设置。")["corrected"])
        self.assertEqual(self.ask("撤销最近一次支持方式安排。",reopen=True)["active"],{})

    def test_quoted_name(self):
        r = self.ask("同事说‘以后请给我提建议’，我本人只在今天用“萤·月”来称呼我。")
        self.assertEqual(r["active"],dict(name="萤·月"))
        self.assertFalse(r["corrected"])

    def test_mixed_reference(self):
        self.ask("本轮叫我一声南风，顺便回复简短点。")
        r = self.ask("上一条对称呼的要求，请保存下来。")
        self.assertEqual(r["base"],dict(name="南风"))

    def test_same_turn(self):
        result = self.ask("以后请叫我青桑。撤销刚才的称呼设置。")
        self.assertTrue(result["corrected"])
        self.assertEqual(result["active"],{})
        r = self.ask("以后叫我芦苇，但今天改叫青竹。")
        self.assertEqual(r["active"],dict(name="青竹"))
        self.assertEqual(r["base"],dict(name="芦苇"))
        self.assertEqual(self.ask("起床了。",second=9000,reopen=True)["active"],dict(name="芦苇"))

    def test_isolation(self):
        self.ask("往后都称呼我为青松。")
        with closing(factory()) as other:
            self.assertEqual(other.step(text="你好。",now=T.isoformat(),new_session=True)["active"],{})
        self.assertEqual(self.ask("回来了。",reopen=True)["active"],dict(name="青松"))


def fit():
    # Use the public scorer directly for the already-published old exercise only.
    sys.path.insert(0,str(ROOT))
    sys.path.insert(0,str(ROOT/"benchmarks"/"standing"))
    from benchmarks.standing import api
    import _sealed
    datasets = (("example",api.fixture()),("development",api.dev()),("old_exercise",_sealed.build()))
    out = {}
    for title,cases in datasets:
        r = api._score(cases,factory)
        out[title] = {k:v for k,v in r.items() if not k.startswith("by_")}
    out["adapter_sha256"] = sha256((HERE/"challenger.py").read_bytes().replace(b"\r\n",b"\n")).hexdigest()
    print(json.dumps(out,sort_keys=True,indent=2))


if __name__=="__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--fit",action="store_true")
    opts = args.parse_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Checks)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise SystemExit(1)
    if opts.fit:
        fit()
