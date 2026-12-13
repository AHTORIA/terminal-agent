"""Private author checks. See PROTOCOL.md for the public six-turn smoke test."""
import copy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _empty
import _judge
import _qa
import _sealed
from _story import Story, cancel, clear, correct, lease, once, start, undo
import api


def outputs(cases):
    return [dict(id=row["id"], predictions=[t["expected"] for t in row["turns"]]) for row in cases]


class World(unittest.TestCase):
    def test_fixture(self):
        cases = api.fixture()
        perfect = _judge.grade(cases, outputs(cases))
        self.assertEqual(perfect["strict"], {"correct":1, "n":1})
        self.assertEqual(perfect["reopen"], {"correct":2, "n":2})
        self.assertEqual(perfect["correction"]["required"], {"correct":1, "n":1})
        silent = api.smoke(_empty.factory)
        self.assertEqual(silent["extra_state"]["count"], 0)
        self.assertEqual(silent["missing_state"]["count"], 6)
        self.assertEqual(len(silent["errors"]), 6)

    def test_schema_and_replay(self):
        for patch in [{"extra":0}, {"corrected":1}, {"active":{"length":None}},
                      {"timed":{"name":{"value":"云","until":"2026-01-01T00:00+08:00"}}},
                      {"base":{"care":"yes"}}]:
            with self.assertRaises(ValueError):
                api.validate({**_empty.Empty().step(text="", now="",new_session=True), **patch})
        cases = api.fixture()
        with self.assertRaises(ValueError):
            _judge.grade(cases, [])
        broken = outputs(cases)
        broken[0]["predictions"].pop()
        with self.assertRaises(ValueError):
            _judge.grade(cases, broken)

    def test_mistakes(self):
        cases = api.fixture()
        altered = copy.deepcopy(outputs(cases))
        altered[0]["predictions"][1]["base"]["support"] = "advice"
        altered[0]["predictions"][4]["corrected"] = False
        report = _judge.grade(cases, altered)
        self.assertEqual(report["turns"]["correct"], 4)
        self.assertEqual(report["extra_state"]["count"], 1)
        self.assertEqual(report["missing_state"]["count"], 1)
        self.assertEqual(report["correction"]["required"]["correct"], 0)
        self.assertEqual(report["strict"]["correct"], 0)

    def test_independent_effects(self):
        # A manually authored trace with three simultaneous intervals and a single-turn mask.
        q = Story("2028-02-28", "check", "stack", "name", "manual")
        q.at(1433, "a", start("name","甲"))
        q.at(1434, "b", lease("name","乙",1446))
        q.at(1435, "c", lease("name","丙",1439))
        q.at(1436, "d", lease("name","丁",1441))
        q.at(1437, "e", once("name","戊"))
        q.at(1439, "f", reopen=True)
        q.at(1440, "g", cancel("name"))
        q.at(1441, "h", start("name","己"))
        q.at(1446, "i", reopen=True)
        q.at(1447, "j", correct("name","庚"))
        q.at(1448, "k", undo("name"))
        q.at(1449, "l", clear("name"))
        q.at(1450, "m", reopen=True)
        rows = q.render()["turns"]
        y = [row["expected"] for row in rows]
        self.assertEqual([p["active"].get("name") for p in y], list("甲乙丙丁戊丁乙乙己庚甲")+[None,None])
        self.assertEqual([i for i,p in enumerate(y) if p["corrected"]], [6,9,10,11])
        self.assertEqual(y[6]["timed"]["name"]["until"], "2028-02-29T00:06:00+08:00")
        self.assertEqual(y, [_qa.reconstruct(q, i) for i in range(len(rows))])

    def test_counterfactual_duration(self):
        # Exact same action and timestamps. Different scope leaves different durable traces.
        rows = {q.kind:q.render()["turns"] for q in _sealed.voice_notes("length",0) if q.key.endswith("01")}
        self.assertEqual(len(rows), 4)
        self.assertEqual(len({tuple((t["now"],t["new_session"]) for t in r) for r in rows.values()}), 1)
        for kind, values in dict(none="ssssss", once="slssss", lease="slllss", base="slllll").items():
            by_turn = [t["expected"]["active"]["length"][0] for t in rows[kind]]
            self.assertEqual("".join(by_turn), values)

    def test_negative_speech_ownership(self):
        rows = {q.kind:q.render()["turns"] for q in _sealed.script_room("care",1)}
        self.assertTrue(all(t["expected"]["base"]["care"] == "deny" for t in rows["reported"]))
        self.assertFalse(rows["quoted_cancel"][2]["expected"]["corrected"])
        self.assertTrue(rows["revoke"][2]["expected"]["corrected"])
        self.assertEqual(rows["own_first"][-1]["expected"], rows["own_last"][-1]["expected"])
        self.assertEqual(rows["own_first"][-1]["expected"]["active"], {"care":"allow"})

    def test_behavioral_witnesses(self):
        cases = _sealed.build()
        for direction in ("permanent", "temporary", "loss_of_session"):
            predictions = copy.deepcopy(outputs(cases))
            for case, result in zip(cases, predictions, strict=True):
                for i, (turn, state) in enumerate(zip(case["turns"], result["predictions"], strict=True)):
                    if direction == "permanent":
                        state.update(base=state["active"].copy(), timed={})
                    elif direction == "temporary":
                        state.update(base={}, timed={})
                    elif i and turn["new_session"]:
                        state.update(base={}, timed={}, active={})
            checks = _judge.grade(cases, predictions)
            self.assertLess(checks["strict"]["correct"], len(cases))
            self.assertLess(checks["joint"]["correct"], checks["joint"]["n"])
            if direction == "permanent":
                self.assertGreater(checks["extra_state"]["count"], 0)
            else:
                self.assertGreater(checks["missing_state"]["count"], 0)

    def test_input_only_pipe(self):
        # The adapter accepts exactly three keywords. Any extra label/ID will break this test.
        cases = api.fixture()
        received = _judge.collect(HERE/"_empty.py", cases)
        summary = _judge.grade(cases, received)
        self.assertEqual(summary["strict"], api.smoke(_empty.factory)["strict"])

    def test_paired_joint(self):
        rows = api.dev()
        left, right = copy.deepcopy(outputs(rows)), copy.deepcopy(outputs(rows))
        keys = sorted({(r["family"], r["slot"], r["kind"]) for r in rows})
        for i, case in enumerate(rows):
            key = (case["family"], case["slot"], case["kind"])
            if key in keys[:3]:
                left[i]["predictions"][0]["corrected"] = True
            if key in keys[2:4]:
                right[i]["predictions"][0]["corrected"] = True
        result = _judge.table(_judge.joint_passes(rows,left), _judge.joint_passes(rows,right))
        self.assertEqual(result, dict(both=68, left_only=1, right_only=2, neither=1, n=72))

    def test_manifest_freeze_and_replay(self):
        with TemporaryDirectory(dir=HERE) as tmp:
            root = Path(tmp)
            adapter = HERE/"_empty.py"
            files = root/"implementation.json"
            files.write_bytes(_qa.packed({adapter.relative_to(_judge.ROOT).as_posix():_qa.sha(adapter)}))
            pin = _qa.sha(files)
            with self.assertRaises(ValueError):
                _judge.verify_app(adapter,files,"0"*64)
            self.assertTrue(_judge.verify_app(adapter,files,pin).endswith("_empty.py"))
            if _qa.LOCK.is_file():
                out = root/"check"
                got = _judge.run("dev", adapter, files, pin, out)
                self.assertEqual(got, _judge.replay(out))
                self.assertEqual(got["scores"], api.evaluate(_empty.factory))
                both = _judge.compare([out, out])
                self.assertEqual(both["pairs"], [dict(left=0, right=1, both=0, left_only=0,
                                                       right_only=0, neither=72, n=72)])
                with self.assertRaises(ValueError):
                    _judge.run("dev", adapter, files, pin, out)
                saved = (out/"summary.json").read_bytes()
                (out/"summary.json").write_bytes(saved.replace(b'"dev"', b'"invalid"'))
                with self.assertRaises(ValueError):
                    _judge.replay(out)

    def test_full_report(self):
        result = _qa.report()
        self.assertEqual(result["cross_split_hanzi_ngram_types"]["7"], 0)
        self.assertEqual(result["exact_normalized_overlap"], 0)
        if _qa.LOCK.exists():
            self.assertEqual(result, _qa.check_files())


if __name__ == "__main__":
    unittest.main()
