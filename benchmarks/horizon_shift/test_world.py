"""R33 author tests. Private test designs use an unrelated synthetic key stream.

No formal batch, holdout seed, actual model or calibration fitting is used here.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256, shake_256
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from benchmarks.horizon_shift import api, world
from benchmarks.horizon_shift.checks import _check_physical

OBS={"query","max_delay","drift","r_min","r_max","days","reports"}
DAY={"day","authorized","p","action","can_verify","q","verified"}
MSG={"day","sources","hint","y"}


def fixed(_):
    return dict(lo=-1.,hi=1.,estimate=0.)


def _independent_bits(key,day):
    raw=shake_256(b"r33/noise/"+key+day.to_bytes(2,"big")).digest(40)
    return [int.from_bytes(raw[j:j+2],"big")//16 for j in range(0,len(raw),2)]


def endpoint(spec,key,level):
    # Independent expression for day 256 rather than repeating the daily schedule.
    b=_independent_bits(key,257)
    m=2016+(b[0]>>6)
    d=spec.size-64+(b[2]>>5)
    if spec.mode=="shock":
        d=-d
    if spec.mode=="null":
        m+=64*spec.drift
        d=0
    if spec.mode=="static_fan":
        d=(b[2]>>6)-32+spec.size*level//max(spec.levels)
    if spec.mode in ("tail","offset"):
        days=128-(b[6]>>8)
        d=(d if spec.mode=="offset" else 0)+level*days*spec.drift//max(spec.levels)
    if b[1]>=2048:
        d=-d
    return (m-d,m+d)


def specimens(spec,key):
    for x in spec.levels:
        for q in api.BUDGETS:
            j=world.Ticket(spec,key,x,"synthetic",str(x),"fixture",q)
            obs,truth=world._make(j)
            yield j,obs,truth


def design(obs):
    return (obs["query"],obs["max_delay"],obs["r_min"],obs["r_max"],obs["drift"],
            tuple((d["p"],d["action"],d["can_verify"],d["q"],d["verified"] is not None)
                  for d in obs["days"]))


class PrivateMechanisms(unittest.TestCase):
    def test_independent_streams_and_balanced_units(self):
        self.assertEqual(len(set(world.DOMAINS.values())),3)
        self.assertEqual(len(set(world.DOMAINS)-set(api.SIZES)),0)
        for split in api.SIZES:
            specs=world._catalog(split)
            self.assertEqual(api.SIZES[split]%len(specs),0)
            if split=="test":
                self.assertGreaterEqual(api.SIZES[split]//len(specs),30)
            for spec in specs:
                self.assertEqual(len(set(spec.levels)),len(spec.levels))
                self.assertTrue(spec.lower<=spec.upper<=world.N)
                if spec.channel=="balanced":
                    self.assertGreaterEqual(len(spec.levels),3)
                    self.assertEqual(spec.drift%max(spec.levels),0)

    def test_equal_law_exact_enumeration(self):
        # Sweep all 4096 draws, including admissible extreme means, at every
        # distinct sign-mass phase. Check joint masses, not sample frequencies.
        spec=next(s for s in world._catalog("test") if s.mode=="static_fan")
        person=(0,)*20
        for t in (0,37,74):
            for a in (0,1):
                masses=world._mass(person,t,a)
                for u in (640,736,2048,3360,3456):
                    observed=Counter()
                    tape=[0]*20
                    for w in range(4096):
                        tape[4+a]=w
                        y,sent,rates=world._potential(spec,person,t,a,1,u,tape)
                        observed[y,sent]+=1
                    self.assertEqual([observed[z,True] for z in (0,1)],list(masses))
                    self.assertEqual(observed[1,False]+observed[1,True],u)
                    for z in (0,1):
                        cond=F(observed[z,True],observed[z,True]+observed[z,False])
                        self.assertEqual(cond,F(*rates[z]))
                        self.assertTrue(F(1,16)<=cond<=F(15,16))

    def test_counterfactuals_with_synthetic_keys(self):
        # Exercise every formal mechanism with 32 synthetic clusters per scene.
        # The formal key namespace is not used for this internal test.
        for i,spec in enumerate(world._catalog("test")):
            for j in range(32):
                key=sha256(b"authoring/run-only/"+bytes([i,j])).digest()
                last={}
                hashes=defaultdict(set)
                designs=defaultdict(set)
                endpoints=set()
                shared={}
                for job,obs,truth in specimens(spec,key):
                    x,q=job.level,job.budget
                    _check_physical(job,obs,truth)
                    a,b=endpoint(spec,key,x)
                    self.assertEqual((a,b),truth["schedule"][-1])
                    self.assertEqual(world._metadata(job,obs,truth)["delta"],(b-a)/4096)
                    endpoints.add((a,b))
                    hashes[q].add(sha256(api.encode(obs)).digest())
                    designs[q].add(design(obs))
                    checked={(d["day"],d["verified"]) for d in obs["days"] if d["verified"] is not None}
                    self.assertTrue(last.get(x,set())<=checked)
                    if not q:
                        self.assertFalse(checked)
                    last[x]=checked
                    # True schedule and all report contents are budget-invariant.
                    relation=(truth,obs["reports"])
                    self.assertEqual(shared.setdefault(x,relation),relation)
                    if spec.mode=="trend":
                        self.assertEqual(len(set(truth["schedule"]))==1,x==0)
                    if spec.permit=="shut":
                        self.assertFalse(any(d["can_verify"] for d in obs["days"][144:]))
                self.assertTrue(all(len(v)==1 for v in designs.values()))
                if spec.channel=="balanced":
                    self.assertEqual(len(endpoints),len(spec.levels))
                    self.assertEqual(len(hashes[0.]),1)
                    if spec.permit=="shut":
                        self.assertTrue(all(len(h)==1 for h in hashes.values()))
                if spec.mode in ("channel","trend"):
                    self.assertEqual(len(endpoints),1)
                if spec.mode=="channel":
                    a,b=(shared[k][0]["events"] for k in spec.levels)
                    self.assertEqual([[p[0] for p in ps] for ps,_ in a],[[p[0] for p in ps] for ps,_ in b])
                    self.assertTrue(any(p[0][0][2]!=q[0][0][2] for p,q in zip(a,b)))

    def test_endpoint_and_capacity_corruption(self):
        spec=world._catalog("dev")[0]
        job,obs,hidden=next(specimens(spec,sha256(b"synthetic/error").digest()))
        tampered=deepcopy(hidden)
        a,b=tampered["schedule"][-1]
        tampered["schedule"][-1]=(a+1,b)
        with self.assertRaisesRegex(ValueError,"query truth"):
            _check_physical(job,obs,tampered)
        duplicate=deepcopy(hidden)
        duplicate["origins"][0]=duplicate["origins"][1]
        with self.assertRaisesRegex(ValueError,"report capacity"):
            _check_physical(job,obs,duplicate)

    def test_assignment_and_gate_before_outcomes(self):
        # Direct reconstruction of independent assignment, permission and
        # censoring bits. Inspect both physical potential outcomes.
        for i,spec in enumerate(world._catalog("test")):
            key=sha256(b"r33/fixtures/tapes"+bytes([i])).digest()
            person=_independent_bits(key,257)
            for j,obs,truth in specimens(spec,key):
                for t,d in enumerate(obs["days"]):
                    r=_independent_bits(key,t)
                    p=(4+(t//13+person[9]+r[1]%5)%9)/16
                    if spec.permit=="all":
                        permit=True
                    elif spec.permit=="patchy":
                        permit=r[0]<(576 if (t+person[4])%83<24 else 3456)
                    else:
                        permit=t<128+person[6]//256 or (spec.permit=="return" and t>=212 and r[0]<3584)
                    self.assertEqual((d["p"],d["action"],d["can_verify"]),(p,int(r[2]<4096*p),permit))
                    self.assertEqual(d["verified"] is not None,permit and r[3]<4096*j.budget)
                    for a,(y,sent,rates) in enumerate(truth["events"][t][0]):
                        u=truth["schedule"][t][a]
                        if spec.channel=="balanced":
                            mass0,mass1=(v[0] for v in rates)
                            self.assertEqual(sent,r[4+a]<mass0+mass1)
                            self.assertEqual(y,int(mass0<=r[4+a]<mass0+u))
                        else:
                            self.assertEqual(y,int(r[4+a]<u))
                            self.assertEqual(sent,r[6+a]<rates[y][0])

    def test_final_day_censor_and_overlap(self):
        examples=world._catalog("test")
        found=[False,False,False,False]
        for i in range(4):
            key=sha256(bytes([i])).digest()
            for spec in examples:
                for job,obs,hidden in specimens(spec,key):
                    found[0]|=any(m["day"]==256 for m in obs["reports"])
                    found[1]|=any(m is not None and m["day"]>256 for _,m in hidden["events"])
                    found[2]|=any(obs["days"][d]["verified"] is not None for d in hidden["origins"])
                    found[3]|=any(m["day"]==d+5 for d,m in zip(hidden["origins"],obs["reports"]))
                    if all(found):
                        return
        self.fail("Boundary, censored or overlapping observations not exercised")


class PublicContract(unittest.TestCase):
    def test_release_guard(self):
        for f in (lambda:api.evaluate("test",dict(stub=fixed)),lambda:api.verify("test",[]),
                  lambda:world._tickets("test"),lambda:api.evaluate("test",dict(stub=fixed),preregistered=1)):
            with self.assertRaises(PermissionError):
                f()

    def test_score_and_invalid(self):
        self.assertEqual(api.score(dict(lo=0.,hi=.25,estimate=1.),.25)["direction"],0)
        self.assertEqual(api.score(dict(lo=.125,hi=.375,estimate=0.),0.)["interval_score"],2.75)
        self.assertEqual(api.score(dict(lo=-.5,hi=-.25,estimate=0.),0.)["wrong"],1)
        for obj in (None,{},dict(lo=1.,hi=0.,estimate=.1),dict(lo=False,hi=1.,estimate=.25),
                    dict(lo=-2.,hi=1.,estimate=0.),dict(lo=0.,hi=0.,estimate=float("nan")),
                    dict(lo=0.,hi=0.,estimate=0.,failed=True)):
            p=api.normalize(obj)
            self.assertTrue(p["failed"])
            self.assertEqual(api.score(p,.5)["interval_score"],2.)

    def test_development_and_calibration_separate(self):
        seen=set()
        expected={"dev":"19c75ebd6e42cce1414541ace44917091106d57f802c51ed2e38667c732cdfe9",
                  "calibration":"81a1c84a312cbb70da6739a799c7376417418e641440995ad61aa6b9e615d65c"}
        for split in expected:
            rows=api.evaluate(split,{"baseline":fixed})
            report=api.verify(split,rows)
            self.assertEqual(report["clusters"],api.SIZES[split])
            self.assertEqual(report["records_sha256"],expected[split])
            self.assertEqual(report["failures"],{"baseline":0})
            self.assertEqual(report["disagreement"],{"baseline":0})
            self.assertGreater(report["shared_groups"],0)
            ids={r["cluster"] for r in rows}|{r["uid"] for r in rows}|{r["obs_sha256"] for r in rows}
            self.assertFalse(ids&seen)
            seen.update(ids)

    def test_callback_isolation_and_audit(self):
        snapshots=[]
        def corrupt(view):
            snapshots.append(sha256(api.encode(view)).hexdigest())
            view["days"][0]["action"]=9
            view["reports"].clear()
            view["uid"]="spoof"
            return fixed(None)
        def inspect(view):
            if set(view)!=OBS or any(set(d)!=DAY for d in view["days"]) or any(set(r)!=MSG for r in view["reports"]):
                raise AssertionError("Unexpected observation fields")
            digest=sha256(api.encode(view)).hexdigest()
            return dict(lo=-1.,hi=1.,estimate=0.,meta={"digest":digest})
        def fault(view):
            raise RuntimeError("fixture")
        times={}
        data=api.evaluate("dev",dict(first=corrupt,next=inspect,bad=fault),timings=times)
        self.assertEqual({len(v) for v in times.values()},{len(data)})
        self.assertEqual([r["predictions"]["next"]["meta"]["digest"] for r in data],snapshots)
        self.assertEqual([r["obs_sha256"] for r in data],snapshots)
        seen=set()
        for r in data:
            if r["obs_sha256"] in seen:
                r["predictions"]["first"]["estimate"]=.25
                break
            seen.add(r["obs_sha256"])
        report=api.verify("dev",data)
        self.assertEqual(report["failures"],dict(first=0,next=0,bad=len(data)))
        self.assertEqual(report["disagreement"],dict(first=1,next=0,bad=0))
        wrong=deepcopy(data)
        wrong[0]["delta"]+=1/4096
        with self.assertRaises(ValueError):
            api.verify("dev",wrong)
        with self.assertRaises(ValueError):
            api.verify("dev",data[1:])
        with self.assertRaises(ValueError):
            api.verify("dev",data[::-1])


if __name__=="__main__":
    unittest.main()
