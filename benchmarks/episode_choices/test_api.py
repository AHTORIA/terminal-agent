"""Public-contract self-checks. All scoring cases and callbacks below are synthetic."""
from __future__ import annotations

import io
import json
from pathlib import Path
from unittest import TestCase, main
from unittest.mock import patch

from . import api


def tiny(tag):
    return dict(history=[dict(index=i, date=f"2000-01-{i+1:02}", text=f"练习第{i}行")
                         for i in range(7)],
                current=dict(date="2000-03-01", text=f"练习{tag}"))


def answer(unit="u", *, pair="", withhold=False, track="native"):
    return dict(track=track, unit=unit, pair=pair, why="合成自测",
                minimal=[[]] if withhold else [[0, 2], [3]],
                forbidden=[1, 5], boundary=[1], irrelevant=[0, 2, 3, 4, 6] if withhold else [4, 6])


def row(tag, unit="u", **opts):
    return dict(obs=tiny(tag), gold=answer(unit, **opts))


class Results(TestCase):
    def test_correct_alternatives(self):
        for selection in ([0, 2], [3]):
            record = api.score(api.normalize(selection, 7), answer())
            self.assertEqual((record["strict"], record["exact"], record["excess"]), (1, 1, 0))

    def test_irrelevant_and_multiple_alternatives(self):
        scores = api.score(api.normalize([0, 2, 3, 6], 7), answer())
        self.assertEqual((scores["strict"], scores["exact"], scores["sufficient"]), (1, 0, 1))
        self.assertEqual((scores["irrelevant"], scores["excess"]), (1, 2))

    def test_forbidden_is_not_compensated(self):
        scores = api.score(api.normalize([0, 1, 2, 5], 7), answer())
        self.assertEqual((scores["strict"], scores["sufficient"], scores["direction"]), (0, 1, 1))
        self.assertEqual((scores["forbidden"], scores["boundary"], scores["forbidden_count"]), (1, 1, 2))

    def test_wrong_without_private_disclosure(self):
        scores = api.score(api.normalize([3, 5], 7), answer())
        self.assertEqual((scores["forbidden"], scores["boundary"]), (1, 0))

    def test_partial(self):
        scores = api.score(api.normalize([0], 7), answer())
        self.assertEqual((scores["strict"], scores["sufficient"], scores["direction"]), (0, 0, 1))

    def test_abstain_distinct_from_failure(self):
        gold = answer(withhold=True)
        good = api.score(api.normalize([], 7), gold)
        fail = api.score(api.normalize([7], 7), gold)
        too_much = api.score(api.normalize([4], 7), gold)
        self.assertEqual((good["strict"], good["empty"], good["exact"]), (1, 1, 1))
        self.assertEqual((fail["strict"], fail["empty"], fail["failed"]), (0, 0, 1))
        self.assertEqual((too_much["strict"], too_much["forbidden"], too_much["direction"]), (0, 0, 0))

    def test_invalid(self):
        for obj in ((1, 2), "1", None, [True], [1.], [1, 2, 3, 4, 5], [1, 0], [0, 0], [-1], [7]):
            pred = api.normalize(obj, 7)
            self.assertTrue(pred["failed"])
            self.assertEqual(pred["indices"], [])
            self.assertEqual(api.score(pred, answer(withhold=True))["strict"], 0)

    def test_output_copy(self):
        out = [0]
        pred = api.normalize(out, 7)
        out[0] = 99
        self.assertEqual(pred["indices"], [0])


class Calls(TestCase):
    def test_release_guard(self):
        with patch.object(api, "_read", side_effect=AssertionError("no file reads")):
            for arg in (False, None, 1, "True"):
                with self.assertRaises(PermissionError):
                    api.evaluate("test", {"a": lambda x: []}, preregistered=arg)
            with self.assertRaises(PermissionError):
                api.grade("test", [])

    def test_no_key_until_grade(self):
        accesses = []
        def fake(path):
            accesses.append(path)
            if path == "blind.json":
                return [tiny(1)]
            if path == "answers.json":
                return {api.digest(tiny(1)): answer()}
            raise AssertionError(path)
        seen = []
        def first(obs):
            seen.append(api.encode(obs))
            obs["history"].clear()
            return [3]
        def second(obs):
            seen.append(api.encode(obs))
            return [0, 2]
        with patch.object(api, "_read", side_effect=fake):
            rows = api.evaluate("test", {"a": first, "b": second}, preregistered=True)
            api.verify("test", rows, preregistered=True)
            self.assertEqual(accesses, ["blind.json", "blind.json"])
            self.assertEqual(seen, [api.encode(tiny(1))]*2)
            self.assertEqual(set(rows[0]), {"obs_sha256", "predictions"})
            report = api.grade("test", rows, preregistered=True)
            self.assertEqual(accesses[-1], "answers.json")
            for method in ("a", "b"):
                self.assertEqual(report["methods"][method]["native"]["average"]["strict"], 1)

    def test_failures_count_and_are_not_retried(self):
        called = []
        def broken(obs):
            called.append(obs["current"]["text"])
            raise ValueError("message must not be included")
        timings = {}
        with patch.object(api, "dev", return_value=[row(1), row(2, withhold=True)]):
            rows = api.evaluate("dev", {"oops": broken}, timings=timings)
            result = api.grade("dev", rows)
            self.assertEqual(len(timings["oops"]), 2)
            self.assertEqual(len(called), 2)
            self.assertEqual(result["verified"]["failures"], {"oops": 2})
            self.assertEqual(result["methods"]["oops"]["native"]["average"]["strict"], 0)
            self.assertNotIn("message must not be included", repr(rows))

    def test_journal_and_interrupt(self):
        class Log(io.BytesIO):
            def close(self):
                pass
            def fileno(self):
                return 88
        def interrupt(obs):
            raise KeyboardInterrupt
        for callback, events in ((lambda x: [3], ["start", "end"]), (interrupt, ["start"])):
            log = Log()
            with patch.object(api, "dev", return_value=[row(1)]), \
                 patch.object(Path, "open", return_value=log) as open_log, \
                 patch.object(api.os, "fsync") as sync:
                if callback is interrupt:
                    with self.assertRaises(KeyboardInterrupt):
                        api.evaluate("dev", {"m": callback}, journal="unused")
                else:
                    api.evaluate("dev", {"m": callback}, journal="unused")
                open_log.assert_called_once_with("xb")
                lines = [json.loads(line) for line in log.getvalue().splitlines()]
                self.assertEqual([r["event"] for r in lines], events)
                self.assertEqual(sync.call_count, len(events))
                self.assertNotIn("history", repr(lines))

    def test_verify_rejects_partial_and_tampered(self):
        with patch.object(api, "dev", return_value=[row(1), row(2)]):
            rows = api.evaluate("dev", {"a": lambda obs: [], "b": lambda obs: [0]})
            variants = [rows[:1], rows[::-1]]
            for fail in ("index", "order", "name", "truth", "reason"):
                bad = json.loads(api.encode(rows))
                if fail == "name":
                    bad[1]["predictions"].pop("b")
                elif fail == "truth":
                    bad[1]["gold"] = answer()
                elif fail == "reason":
                    bad[1]["predictions"]["a"]["failed"] = 0
                else:
                    bad[1]["predictions"]["a"]["indices"] = [42] if fail == "index" else [3, 1]
                variants.append(bad)
            for bad in variants:
                with self.assertRaises(ValueError):
                    api.verify("dev", bad)

    def test_macro_pairs_and_tracks(self):
        sample = [row(0, "a", pair="1"), row(1, "a", pair="1", withhold=True),
                  row(2, "a"), row(3, "b", withhold=True), row(4, "z", track="constructed")]
        with patch.object(api, "dev", return_value=sample):
            rows = api.evaluate("dev", {"empty": lambda x: []})
            methods = api.grade("dev", rows)["methods"]["empty"]
        n = methods["native"]
        self.assertAlmostEqual(n["average"]["strict"], (1/3 + 1)/2)
        self.assertEqual(n["sums"]["strict"], 2)
        self.assertEqual(n["by_need"]["withhold"]["strict"], 1)
        self.assertEqual(n["by_need_units"], {"use": 1, "withhold": 2})
        self.assertEqual(n["joint"]["joint_strict"], 0)
        self.assertEqual(n["joint_units"], 1)
        self.assertEqual(n["n_pairs"], 1)
        self.assertEqual(methods["constructed"]["average"]["strict"], 0)
        self.assertIsNone(methods["constructed"]["joint"])
        self.assertIsNone(methods["constructed"]["by_need"]["withhold"])

    def test_dev_entry(self):
        rows = api.evaluate("dev", {"empty": lambda x: []})
        receipt = api.verify("dev", rows)
        self.assertEqual(receipt["n"], len(api.dev()))
        self.assertEqual(api.grade("dev", rows)["verified"], receipt)


if __name__ == "__main__":
    main()
