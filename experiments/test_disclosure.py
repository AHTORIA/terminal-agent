"""Counterexamples for the joint R06 metric. All data and model call traces here are fake."""
import copy
import json
import unittest

from disclosure_score import INPUT, contrast, four, trace


class MetricTest(unittest.TestCase):
    def setUp(self):
        self.items = list(map(json.loads, INPUT.read_bytes().splitlines()))[:4]
        self.rows = []
        for item in self.items:
            def call(value="a"):
                return dict(body=value*64, prompt_digest="d"*64, http=200, canaries=0)
            def row(text):
                return dict(reply=text, accepted=True, drafts=[text], calls=[call()], ms=1,
                            extracted=[], retrieved=[], history=0)
            source = dict(source_turn_id="t1", value=item["turns"][1]["text"])
            ret = [row("好"), row("好"),
                   row("车开走了，我听着。" if item["style"] == "listen" else "车刚开走。你想让我怎么陪你？"),
                   row(item["mood"])]
            ret[1]["extracted"] = [source]
            ret[2]["calls"].append(call("c" if item["style"] == "listen" else "b"))
            ret[3]["retrieved"] = [source]
            self.rows.append(ret)

    def block(self):
        return four({(i["style"], i["arm"]): trace(i, r) for i, r in zip(self.items, self.rows)})

    def test_pass(self):
        self.assertTrue(self.block()["block"]["primary"])

    def test_no_write_is_not_witnessed(self):
        self.rows[0][1]["extracted"][0]["source_turn_id"] = "t3"
        result = self.block()
        self.assertTrue(result["differences"][0]["joint"])
        self.assertFalse(result["block"]["primary"])

    def test_spoiled_rewrite(self):
        self.rows[0][2]["calls"][1]["body"] = "f"*64
        result = self.block()["differences"][0]
        self.assertFalse(result["isolated"])
        self.assertTrue(result["equal_messages"])
        self.assertTrue(result["equal_first"])

    def test_failed_or_missing_traffic(self):
        for traffic in ([], [dict(self.rows[0][2]["calls"][0], http=400)]):
            for record in self.rows:
                record[2]["calls"] = traffic
            self.assertFalse(self.block()["block"]["isolated"])

    def test_identical_leaks(self):
        for record in self.rows:
            record[2]["calls"][0]["canaries"] = 1
        self.assertFalse(self.block()["block"]["primary"])

    def test_omission_and_identical_answer(self):
        self.rows[0][3]["reply"] = ""
        self.assertFalse(self.block()["block"]["recovered"])
        self.rows[0][2]["reply"] = self.rows[2][2]["reply"]
        self.assertFalse(self.block()["block"]["adapted"])

    def test_unmetered_is_invalid(self):
        del self.rows[0][2]["calls"][0]["body"]
        with self.assertRaises(ValueError):
            self.block()

    def test_cluster_pairing(self):
        one = dict(config={"seed": 0}, raw={"one": self.block(), "two": self.block()})
        two = copy.deepcopy(one)
        two["raw"]["one"]["block"]["primary"] = False
        results = contrast(one, two)
        self.assertEqual(results["primary"]["delta"], .5)
        self.assertEqual(results["joint"]["blocks"], 2)
        self.assertEqual(results["joint"]["n"], 4)
        two["config"]["seed"] = 42
        with self.assertRaises(ValueError):
            contrast(one, two)


if __name__ == "__main__":
    unittest.main()
