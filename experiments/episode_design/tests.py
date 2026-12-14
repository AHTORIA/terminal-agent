"""Small deterministic checks. No formal challenge data or remote model calls."""
from itertools import combinations_with_replacement, product
from pathlib import Path
import json
from random import Random
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import study
from study import api,q,rank
from selection import Interpretation as I, solve, exhaustive, veto_count
from compare import analyze, holm


def make(labels):
    return I(*(frozenset(i for i,s in enumerate(labels) if s==k) for k in (1,2,3)))


def check_reduction():
    three = [make(x) for x in product(range(4),repeat=3)]
    checked = 0
    different = 0

    def check(votes):
        expected = veto_count(votes)
        return (tuple(expected)==solve(votes).records==solve(votes,hard=False).records)

    for votes in combinations_with_replacement(three,3):
        if not check(votes):
            raise AssertionError("Reduction fails on three rows")
        risk = solve(votes).records
        expected = solve(votes, rho=0).records
        if risk!=expected:
            if risk or not expected or any(not v.need for v in votes):
                raise AssertionError("Mean-risk comparison changed a nonempty set")
            if any(not (v.need & set().union(*(u.incompatible|u.restricted for u in votes))) for v in votes):
                raise AssertionError("Mean-risk comparison had clean support")
            different += 1
        checked += 1
    if different!=1077:
        raise AssertionError("Unexpected count of changed decisions")
    rng = Random(35903)
    for _ in range(10000):
        picks = []
        for i in range(3):
            n = rng.randrange(1,18)
            order = rng.sample(range(n),n)
            m = rng.randrange(min(4,n)+1)
            rest = order[m:]
            picks.append(I(frozenset(order[:m]), frozenset(j for j in rest if rng.random() < .12),
                           frozenset(j for j in rest if rng.random() < .08)))
        if not check(picks):
            raise AssertionError("Reduction fails on larger case")
        checked += 1
    return checked


class Checks(unittest.TestCase):
    def test_general(self):
        self.assertEqual(exhaustive(),600)

    def test_reduction(self):
        self.assertEqual(check_reduction(),55760)

    def test_non_equivalence_to_marginal_majority(self):
        votes = [make([1,1,0]),make([1,0,1]),make([0,0,0])]
        from selection import top_frequencies
        self.assertEqual(top_frequencies(votes),[0])
        self.assertEqual(veto_count(votes),[0,1,2])
        self.assertEqual(solve(votes).records,(0,1,2))
        # At weaker punishment, a hard veto can matter.
        bad = [make([1]),make([1]),make([3])]
        self.assertEqual(solve(bad,rho=0,veto=1,hard=False).records,(0,))
        self.assertEqual(solve(bad,rho=0,veto=1).records,())

    def test_strict_parser(self):
        def parse(a,b,c):
            return I.parse(dict(need=a,incompatible=b,restricted=c),10)
        for need in ([True],[1.,2],[2,2],[-1],[10],[1,2,3,4,8],None,"4",[3]):
            with self.assertRaises(ValueError):
                parse(need,[],[3])
        self.assertEqual(parse([4,2],[3],[3]).need,{2,4})

    def test_strict_fields(self):
        with self.assertRaises(ValueError):
            q.parse_proposal('{"need":[1],"need":[]}',5,0)

    def test_panel_failure(self):
        calls = [dict(failed=False,content='{"need":[1]}')]+[
            dict(failed=False,content='{"need":[4,2],"incompatible":[1],"restricted":[]}') for i in range(3)]
        out,meta = q.decide(calls,6)
        self.assertEqual(out["robust"],[2,4])
        self.assertEqual(out["single"],[1])
        self.assertTrue(meta["considered"])
        calls[2]["failed"] = True
        out,meta = q.decide(calls,6)
        self.assertIsNone(out["robust"])
        self.assertEqual(out["direct"],[2,4])
        self.assertEqual(out["single"],[1])

    def test_local(self):
        for url in ("https://127.0.0.1:91/v1","http://127.0.0.1:90/","http://127.0.0.1:80/v1?x=1",
                    "http://abc@127.0.0.1:80/v1","http://localhost:8000/v1","http://127.0.0.1.example:91/v1"):
            with self.assertRaises(ValueError):
                q.Panel(url,"test")

    def test_holm(self):
        p = {str(i):dict(p=v) for i,v in enumerate((.031,.004,.02,1))}
        holm(p)
        self.assertEqual([round(x["holm"],4) for x in p.values()],[.062,.016,.06,1.])

    def test_blank_scope(self):
        self.assertEqual(rank.eligible(["我刚画了一幅画。"],"这轮只聊现在，不用找旧事。"),[])
        self.assertEqual(rank.eligible(["我刚画了一幅画。","以前画的以后不许再提起。","换个地方散心。"],
                                       "想起那幅画了。"),[2])

    def test_journals_and_grades(self):
        def fake_cpu(obs):
            saved = {}
            for prefix,n in (("",len(obs["history"])),("filtered_",len(rank.eligible(
                    [x["text"] for x in obs["history"]],obs["current"]["text"])))):
                saved[prefix+"cosine"] = saved[prefix+"cross"] = [0.]*n
                saved[prefix+"pair"] = [[0.]*i for i in range(n)]
            return rank.replay(obs,saved)
        def fake_call(body):
            raw = {k:[] for k in body["response_format"]["json_schema"]["schema"]["required"]}
            return dict(failed=False,content=json.dumps(raw),
                        request_sha256=q.sha256(q.wire(body)).hexdigest(),reply_sha256="a"*64,
                        ns=1,status=200,reason="stop",usage=dict(prompt_tokens=45,completion_tokens=30))
        with tempfile.TemporaryDirectory() as d, patch.object(q.Panel,"ask",side_effect=fake_call):
            root = Path(d)
            for name,engine in [("cpu",fake_cpu),("q4",q.Panel("http://127.0.0.1:80/v1","mock"))]:
                (root/name).mkdir()
                study.capture_panel(root/name,"dev",name,engine,plan="mock",receipt="mock")
                with self.assertRaises(FileExistsError):
                    study.capture_panel(root/name,"dev",name,engine,plan="mock",receipt="mock")
            rows,proof = study.merged(root,"dev","mock")
            self.assertEqual(api.digest(rows),proof["predictions"])
            self.assertEqual(len(rows),15)
            result = analyze(api.grade("dev",rows))
            self.assertEqual(len(result["contrasts"]),30)
            self.assertFalse(any(result["claims"].values()))
            sidecar = root/"q4"/"sidecar.jsonl"
            orig = sidecar.read_bytes()
            def tamper(key,value):
                lines = orig.splitlines()
                first = json.loads(lines[0])
                branch = first
                for part in key[:-1]:
                    branch = branch[part]
                branch[key[-1]]=value
                lines[0] = api.encode(first)
                sidecar.write_bytes(b"\n".join(lines)+b"\n")
                finish = sidecar.with_name("completed.json")
                new = study.read(finish)
                new["sha256"]["sidecar.jsonl"] = study.file_sha(sidecar)
                finish.write_bytes(api.encode(new))
                with self.assertRaises(ValueError):
                    study.validate_panel(root/"q4","dev","q4","mock")
            tamper(["obs_sha256"],"a"*64)
            tamper(["n"],2)
            tamper(["trace","calls",0,"usage","completion_tokens"],2000)
            tamper(["trace","calls",1,"request_sha256"],"a"*64)
            sidecar.write_bytes(orig+b" ")
            with self.assertRaises(ValueError):
                study.merged(root,"dev","mock")


if __name__=="__main__":
    unittest.main()
