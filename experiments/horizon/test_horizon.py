"""Synthetic invariants. No benchmark, external endpoint or model needed."""
from __future__ import annotations

from datetime import datetime
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
import unittest
from unittest.mock import patch
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import source
import actions as act
import projection
import small_pages
import local_reader as trial
import score
import shift
import shortcut
import numpy as np


def segment(date, *text):
    return dict(date=date, turns=[dict(role="user" if i%2==0 else "assistant", content=t)
                                  for i,t in enumerate(text)])


class Isolation(unittest.TestCase):
    def test_membership_guard(self):
        for split, flag in (("dev", False), ("holdout", True)):
            source.gate(split, flag)
            with self.assertRaises(ValueError):
                source.gate(split, not flag)
        with self.assertRaises(ValueError):
            source.gate("train", False)
        pop = {"a":set("1234567"), "b":set("89abcdef")}
        left = source.allocate(pop, "dev")
        right = source.allocate(pop, "holdout")
        self.assertEqual(len(left), 3)
        self.assertFalse(set(left).intersection(right))
        self.assertEqual(len(left) + len(right), 15)
        with self.assertRaises(ValueError):
            source.allocate({"a":{"1"}, "b":{"1"}}, "dev")

    def test_input_surface(self):
        data = [dict(letter=k, option="example "+k, value="hidden", label=k) for k in "ABCD"]
        a = source.visible_options(json.dumps(data))
        for row in data:
            row["value"] = "different"
        self.assertEqual(a, source.visible_options(json.dumps(data)))
        self.assertEqual(set(projection.public_options(a)[0]), {"option","letter"})
        with self.assertRaises(ValueError):
            source.visible_options(json.dumps(data[::-1]))
        with self.assertRaises(ValueError):
            source.ensure_private(source.HERE / "scratch")

    def test_fail_closed(self):
        with TemporaryDirectory() as root:
            file = Path(root)/"locked"
            source.save(file, {"a":1})
            source.save(file, {"a":1})
            with self.assertRaises(ValueError):
                source.save(file, {"a":2})
            self.assertEqual(source.load(file), {"a":1})

    def test_timestamp_and_roles(self):
        current = segment("2025-02-16T10:00Z", "question", "ok", "final")
        previous = segment("2025-02-14", "begin", "past", "next")
        wrong = [segment("2025-02-16T11:00+01:00", "ignored", "a"),
                 segment("2025-02-17", "future", "decoy"),
                 segment("2025-xx", "invalid", "error")]
        result = act.history_slice([previous] + wrong + [current])
        self.assertEqual(result[:3], act.history_slice([previous,current])[:3])
        self.assertEqual(result[3], dict(future=1, same=1, bad=1))
        self.assertEqual(result[0][0].next_user, "next")
        self.assertEqual(result[1], "question\nfinal")
        self.assertNotIn("decoy",result[2])
        self.assertEqual(projection.timestamp("2024-01-01T00:00+01:00"),datetime(2023,12,31,23))
        for target in (segment("invalid", "question"), segment("2025-02-16","q","ans"), segment("2025-02-16")):
            self.assertEqual(act.history_slice([previous,target])[:3], ((),"",""))

    def test_no_cross_session_association(self):
        arr = [segment("2025-1-2", "q"),segment("2025-02-01","a","b"),
               segment("2025-02-02","thanks"), segment("2025-02-03","present")]
        units = act.history_slice(arr)[0]
        self.assertEqual(len(units),1)
        self.assertEqual(units[0].next_user,"")
        self.assertEqual([act.feedback(t) for t in ("not what I mean", "thanks", "thanks, too long", "")],
                         [-1,1,0,0])

    def test_sampling_independent_of_options(self):
        rows = [{"actor":str(i//3), "key":str(i)} for i in range(12)]
        old = projection.sample_keys(rows)
        self.assertEqual(len(old),4)
        self.assertEqual(old,projection.sample_keys([r | {"options":["different"]} for r in reversed(rows)]))


class Comparisons(unittest.TestCase):
    def setUp(self):
        arr = [segment(f"2026-03-{i:02d}", "review bugs "+str(i), f"Step {i}. Short reply?",
                       "thanks" if i%2 else "too long", "Second reply.") for i in range(1,11)]
        self.units, self.query, _, _ = act.history_slice(arr + [segment("2026-04-02","review steps")])
        self.options = ["shorter", "a review", "longer phrase", "I hear you!", "a 2-step plan"]

    def test_invariance_and_budget(self):
        base, panels, stats = act.decide(self.units, self.query, self.options)
        self.assertEqual(stats["selected"], 6)
        for rows in panels.values():
            self.assertEqual(rows, sorted(rows))
            self.assertEqual(len({self.units[i].date[:10] for i in rows}),6)
        for seq in ([1,3,2,4,0],[4,3,2,1,0]):
            other, same, _ = act.decide(self.units, self.query, [self.options[i] for i in seq])
            self.assertEqual(base, {k:seq[v] for k,v in other.items()})
            self.assertEqual(panels,same)
        self.assertEqual(act.select([0.,0.,0.], ["a","b","b"]), [0,2])

    def test_shift_agrees_with_naive_full_replay(self):
        from dataclasses import replace
        expected = shift.shifts(self.units, self.query, self.options)
        days = sorted({u.date for u in self.units})
        anchors = [min(u.age for u in self.units if u.date == d) for d in days]
        result = {k:0 for k in "ABCDE"}
        for k in range(len(days)):
            units = []
            for unit in self.units:
                j = days.index(unit.date)
                units.append(replace(unit, age=unit.age-anchors[j]+anchors[(j-k)%len(days)]))
            pick = act.decide(tuple(units), self.query, self.options)[0]["contrast"]
            if k:
                result["ABCDE"[pick]] += 1
            else:
                self.assertEqual(expected["true"], "ABCDE"[pick])
        self.assertEqual(expected["full"],result)
        self.assertEqual(expected["rotations"],9)
        one = shift.shifts(self.units[:1], self.query, self.options[:3])
        self.assertEqual(one["rotations"], 0)
        self.assertEqual(one["full"][one["true"]],1)

    def test_length_preview(self):
        visible = shortcut.visible(["c"*502, "c"*500, "a"*499, "c"*503])
        self.assertEqual(visible["choices"]["shortest"],3)
        self.assertEqual(visible["ties"]["preview500"],[3])
        self.assertEqual(shortcut.visible(["a"*510, "b"*511])["ties"]["preview500"],[1,2])

    def test_cluster_and_errors(self):
        samples = []
        for i in range(8):
            pred = dict(contrast="B" if i%2 else "", current="A", bm25="A", recent="D")
            samples.append(dict(actor=str(i//2), gen=str(i//4), gold="A", old="B", present=True, evolved=i%3!=2,
                                duplicate=False, m=5, future=False, same=False, copies=1, status="ok", pred=pred))
        cluster = score.Cluster(samples, 64)
        self.assertTrue(np.all(cluster.weight[:,:2].sum(axis=1) == 2))
        self.assertTrue(np.all(cluster.weight[:,2:].sum(axis=1) == 2))
        complete = score.evaluate(samples, True, 64)
        all_ = complete["by"]["all"]["methods"]
        self.assertEqual(all_["contrast"]["missing"],4)
        self.assertEqual(all_["contrast"]["old"],3)
        self.assertEqual(all_["contrast"]["eligible_old_per_error"],.5)
        self.assertEqual(complete["contrast_minus"]["bm25"]["evolved"]["diff"],-1)
        self.assertEqual(complete["by"]["evolved"]["uniform_conditional"],.25)
        self.assertIsNone(complete["by"]["duplicates"]["methods"]["contrast"]["accuracy"])

    def test_balanced(self):
        rank = np.array([1,1,1,2,3,4,5])
        cluster = score.Cluster([{"actor":"a","gen":"f"}]*len(rank), 16)
        info,_ = shortcut.equivocation(cluster,(rank==1).astype(float),np.ones(len(rank),bool),
                                       rank, np.ones(len(rank),int))
        self.assertEqual(info["balanced"],.2)
        self.assertEqual(info["raw_minus_marginal"],0)
        info,_ = shortcut.equivocation(cluster,(rank==1).astype(float),rank!=5,rank,np.ones(len(rank),int))
        self.assertIsNone(info["balanced"])
        self.assertEqual(info["valid_bootstraps"],0)


class Loopback(unittest.TestCase):
    def test_score_all_arms_and_keep_missing(self):
        rows = {}
        items = []
        for method in act.READER:
            k = "synthetic"
            req = trial.payload("fake " + method, 5)
            locator = trial.address(k, method, req)
            pred = "" if method == "current" else "B"
            value = dict(pred=pred, request={"http":200 if pred else None, "input":23, "output":1},
                         elapsed_ms=1, error=None if pred else "Synthetic", single_letter=bool(pred), logprobs={})
            items.append((locator, req, value))
        rows[k] = {"status":"ok", "choices":{"current":"A"}}
        order = [(loc,p) for loc,p,_ in items]
        with TemporaryDirectory() as temp:
            base = Path(temp)
            folder = base/"dev"
            folder.mkdir()
            target = folder/"synthetic.jsonl"
            with target.open("xb") as stream:
                trial.append(stream,dict(config={},binary={"model":"synthetic"}))
                for loc,_,v in items:
                    trial.append(stream,loc|v)
            with patch.object(trial,"trial",return_value=({},order,None)):
                reading = score.local(rows, base, base, "dev", False,target)
                self.assertEqual(reading["resources"]["current"]["errors"],1)
                self.assertEqual(rows[k]["choices"],dict(current="",contrast="B",recent="B",bm25="B"))
                # The same validation must reject incomplete observations even if all prior calls were valid.
                with target.open("wb") as stream:
                    trial.append(stream,dict(config={},binary={"model":"synthetic"}))
                with self.assertRaises(ValueError):
                    score.local(rows,base,base,"dev",False,target)

    def test_mock_no_network(self):
        import httpx
        def fake(request):
            return httpx.Response(200, json=dict(usage=dict(prompt_tokens=32,completion_tokens=1),
                choices=[dict(message=dict(content="B"), finish_reason="stop", logprobs=dict(
                    content=[dict(top_logprobs=[dict(token="B",logprob=-.2),dict(token="hidden",logprob=-.1)])]))]))
        meter = trial.RequestMeter()
        payload = trial.payload("synthetic private prompt", 3)
        locator = trial.address("abc", "bm25", payload)
        with httpx.Client(transport=httpx.MockTransport(fake),
                          event_hooks={"request":[meter.start],"response":[meter.finish]}) as client:
            row = trial.ask(client,"http://127.0.0.1:1234/v1","local-test-key",meter,payload,lambda s:s[0])
        self.assertEqual(row["pred"],"B")
        self.assertEqual(row["request"]["prompt_digest"],locator["prompt_digest"])
        self.assertEqual(row["logprobs"],{"B":-.2})
        for token in ("local-test-key", "private prompt", "hidden"):
            self.assertNotIn(token,json.dumps(row))
        with self.assertRaises(ValueError):
            meter.start(httpx.Request("POST","https://example.invalid",json=payload))
        with TemporaryDirectory() as temp:
            p = Path(temp)/"trial.jsonl"
            with p.open("xb") as f:
                trial.append(f, dict(config={},binary={"model":"hash"}))
                trial.append(f, locator | row)
            order = [(locator,payload)]
            self.assertEqual(len(trial.validate(p,{},order)[1]),1)
            for spec, plan in (({"ctx":2},order), ({},[]), ({},[(locator|{"key":"other"},payload)])):
                with self.assertRaises(ValueError):
                    trial.validate(p,spec,plan)


class Pages(unittest.TestCase):
    def test_dictionary(self):
        size = 282
        # RLE-encoded present bits and 9-bit packed identity dictionary indices.
        raw = bytearray([3,0,0,0,180,4,1,9,73])
        for base in range(0, size, 8):
            block = sum((base+j) << (9*j) for j in range(8))
            raw.extend(block.to_bytes(9,"little"))
        self.assertEqual(small_pages.dictionary_order(bytes(raw),size),list(range(size)))
        raw[10] ^= 1
        with self.assertRaises(ValueError):
            small_pages.dictionary_order(bytes(raw),size)
        with self.assertRaises(ValueError):
            small_pages.header(BytesIO(b"\x17"))

    @unittest.skipUnless(shutil.which("gcc") or shutil.which("clang"), "Optional streamed path requires a C compiler")
    def test_stream_matches_arrow_codec(self):
        import pyarrow as pa
        with TemporaryDirectory() as td:
            exe = small_pages.compile_reader(td)
            rng = np.random.default_rng(1729)
            for prefix,n in ((b"",282),(bytes([3,0,0,0,210,6,1]),425)):
                rows = [rng.bytes(i+2) + (("跨日合成 "+str(i))*40).encode() for i in range(n)]
                rows[0] = b"long"*55000
                rows[-1] = rows[0]
                raw = prefix + b"".join(len(r).to_bytes(4,"little")+r for r in rows)
                packed = pa.Codec("snappy").compress(raw).to_pybytes()
                self.assertEqual(pa.Codec("snappy").decompress(packed,len(raw)).to_pybytes(),raw)
                mask = [i%3==0 or i==len(rows)-1 for i in range(n)]
                with TemporaryFile("w+b", buffering=0) as stream:
                    stream.write(packed)
                    stream.seek(0)
                    keep = dict(small_pages.extract(exe,stream,len(packed),len(raw),len(prefix),mask))
                self.assertEqual(keep,{i:r for i,r in enumerate(rows) if mask[i]})


if __name__ == "__main__":
    unittest.main(verbosity=2)
