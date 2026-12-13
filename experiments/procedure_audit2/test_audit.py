"""All reference arrays below are mathematical fixtures, never benchmark labels."""
from __future__ import annotations

from copy import deepcopy
from itertools import product
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit as a
from measures import paired, paired_bounds, rate


def calls(n):
    return dict(attempts=n, http_200=n, complete_usage=n, prompt=n*5, output=n*2, seconds=n/1000)


def arm_fixture(c, correct):
    # Fourteen two-cell axes. The first c require different choices.
    # Five artificial transitions on the even-indexed final cells.
    labels = [1]*5 + [int(j % 2 == 1 and j < 2*c) for j in range(28)]
    predictions = labels if correct else [1-x for x in labels]
    outcome = [int(x==y) for x, y in zip(labels, predictions)]
    pre, final = outcome[:5], outcome[5:]
    cs = sum(final[j] * final[j+1] for j in range(0, 2*c, 2))
    pet = sum(pre[j] * final[2*j] for j in range(5))
    counts = dict(pre=[sum(pre),5], psa=[sum(final),28], cs=[cs,c], pet=[pet,5])
    auxiliary = dict(e3_cellwise=rate(sum(final[:2*c]), 2*c),
                     e4_cellwise=(sum(pre) + sum(final[:10:2]))/10)
    trial = dict(choices=predictions, reader=calls(33), metrics=dict(
        counts=counts, invalid=0, psa=sum(final)/28, cs=rate(cs,c), pet=pet/5, auxiliary=auxiliary))
    return dict(editor_windows=0, editor_errors={}, changes=0, extraction=calls(0), editor=calls(0),
                outcomes={k:deepcopy(trial) for k in a.ORDERS}, order_sensitive=0,
                both_orders=deepcopy(counts))


def suite_fixture():
    # Three virtual people, different CS denominators, two seeds. Simulate
    # one exact job-level aggregate receipt per person and seed.
    actors = ["fixture_x","fixture_y","fixture_z"]
    arms = ["candidate", "control"]
    seeds = [5, 6]
    common = dict(output=1536, guide_limit=6144, observer="anchored", reader="menu",
                  orders=list(a.ORDERS), server="d"*64)
    allowed = [dict(common, model="c"*64, seed=seed, cap="cap") for seed in seeds]
    plan = dict(format="R14P-3", actors=actors, archives={k:k for k in actors}, seeds=seeds,
                arms=arms, models={"tiny":"c"*64}, allowed=allowed,
                profiles=[dict(model="tiny", budget="cap", arms=arms)], **common)
    proof = dict(plan_sha256="e"*64, jobs={})
    release = dict(plan_sha256="e"*64, proof_sha256="f"*64, reports={})
    for actor, c in zip(actors, (0,1,3)):
        for base in allowed:
            name = actor+"--tiny--cap--s"+str(base["seed"])
            run = dict(base, visible=actor, sessions=99, original_chars=8, messages=99, view_chars=5,
                       probe_sha=actor, archive=actor)
            algorithms = {arm:arm_fixture(c, (arm=="candidate") == (c==1)) for arm in arms}
            release["reports"][name] = dict(run=run, archive=actor, algorithms=algorithms,
                                             distinct_http_for_selected=calls(132), scorer_sha256="a"*64)
            estimates = {arm:dict(logical=a.meter(calls(66)), extraction=a.meter(calls(0)),
                              editor=a.meter(calls(0)), readers={k:a.meter(calls(33)) for k in a.ORDERS},
                              failed_reads={k:0 for k in a.ORDERS}, editor_cap=99, slots_without_http=0,
                              failed_extractions=0, failed_edits=0, amortized=a.meter(calls(66)))
                         for arm in arms}
            proof["jobs"][name] = dict(physical=a.meter(calls(132)), logical=a.meter(calls(132)),
                                      slots_per_order=33, sessions=99, arms=estimates)
    proof["physical"] = a.meter(calls(792))
    proof["logical"] = a.meter(calls(792))
    return plan, proof, release, "e"*64, "f"*64


class Algebra(unittest.TestCase):
    def test_nonidentification(self):
        # Same canonical predictions and marginal scores. Two different joint scores.
        f, r = (0,0,0), (0,1,1)
        pairs = []
        for gold in ((0,2,2), (2,0,1)):
            self.assertEqual([sum(x == y for x,y in zip(row, gold)) for row in (f,r)], [1,1])
            pairs.append(sum(x==y==label for x,y,label in zip(f,r,gold)))
        self.assertEqual(pairs, [1,0])
        self.assertEqual(paired_bounds(f,r,1,1,max_ternary=3)["robust"], [0,1])

    def test_exhaustive_short_sequences(self):
        cases = [(n,x,y,g) for n in (2,3) for x,y,g in product(range(-1,n), range(-1,n), range(n))]
        self.assertEqual(len(cases), 66)
        n = 0
        for rows in product(cases, repeat=3):
            arity, f, r, labels = zip(*rows)
            hf, hr = [sum(x == y for x,y in zip(p, labels)) for p in (f,r)]
            both = sum(x==y==label for x,y,label in zip(f,r,labels))
            lo, hi = paired_bounds(f,r,hf,hr,max_ternary=arity.count(3))["robust"]
            if not lo <= both <= hi:
                self.fail("Outer interval missed a possible joint count")
            n += 1
        self.assertEqual(n, 287496)

    def test_all_invalid_is_not_consistency(self):
        result = paired_bounds([-1]*28, [-1]*28, 0, 0, max_ternary=8)
        self.assertEqual(result["both_invalid"], 28)
        self.assertEqual(result["robust"], [0,0])
        self.assertIsNone(result["valid_change_rate"])

    def test_reject_wrong_counts_and_orders(self):
        for mutation in (
            lambda d: d["both_orders"].update(psa=[27,28]),
            lambda d: d["outcomes"].pop("reverse"),
            lambda d: d["outcomes"]["forward"]["metrics"]["auxiliary"].update(e4_cellwise=.45),
            lambda d: d["outcomes"]["reverse"]["metrics"]["auxiliary"].update(e3_cellwise=.5),
            lambda d: d["outcomes"]["forward"]["choices"].__setitem__(2,-1),
            lambda d: d.update(order_sensitive=1),
            lambda d: d["outcomes"]["forward"]["metrics"]["counts"].update(pre=[5,6]),
        ):
            row = arm_fixture(2, True)
            mutation(row)
            with self.assertRaises(ValueError):
                paired(row)


class Matrix(unittest.TestCase):
    def test_person_not_seed_unit_and_undefined_cs(self):
        jobs = a.validate_suite(*suite_fixture())
        result = a.summarize(jobs, ["candidate:control"])
        profile = result["profiles"]["tiny:cap"]
        self.assertEqual((profile["actors"], profile["actors_with_cs"]), (3,2))
        self.assertEqual(profile["macro"]["candidate"]["cs"], .5)
        self.assertEqual(profile["macro"]["candidate"]["cs_micro"], .25)
        diff = profile["contrasts"]["candidate:control"]
        self.assertEqual(diff["psa"]["n"], 3)
        self.assertAlmostEqual(diff["psa"]["mean"], -1/3)
        self.assertEqual(diff["psa"]["leave_one_out_range"], [-1,0])
        self.assertEqual(diff["cs"]["mean"], 0)
        self.assertEqual(result["physical"]["attempts"], 792)
        rendered = json.dumps(result)
        for field in ("choices", "messages", "prompt_digest", "predictions", "model"):
            self.assertNotIn('"' + field + '"', rendered)

    def test_reject_substitution(self):
        for mutation in (
            lambda p,v,r,j: r["reports"].pop(j),
            lambda p,v,r,j: v["jobs"][j]["arms"]["candidate"]["amortized"].update(attempts=2),
            lambda p,v,r,j: v["jobs"][j]["arms"]["candidate"].update(slots_without_http=2),
            lambda p,v,r,j: p["allowed"][0].update(reader="another"),
            lambda p,v,r,j: r["reports"][j]["run"].update(visible="different"),
            lambda p,v,r,j: r["reports"][j]["algorithms"].pop("control"),
            lambda p,v,r,j: v.update(plan_sha256="a"*64),
            lambda p,v,r,j: r["reports"][j].update(scorer_sha256="9"*64),
        ):
            data = suite_fixture()
            mutation(*data[:3], next(iter(data[1]["jobs"])))
            with self.assertRaises(ValueError):
                a.validate_suite(*data)


class PublicDevelopmentOnly(unittest.TestCase):
    def test_pinned_user_a_snapshots(self):
        for version, n, logical, physical in (("all",23,3386,1314), ("v2-D",35,4898,1774)):
            job = a.dev(version)["user_a"]
            self.assertEqual(len(job["arms"]), n)
            self.assertEqual(job["logical"]["attempts"], logical)
            self.assertEqual(job["physical"]["attempts"], physical)
        self.assertEqual(job["arms"]["last"]["robust"]["psa"], [23,23])
        self.assertEqual(job["arms"]["none"]["robust"]["psa"], [7,10])
        self.assertEqual(job["arms"]["last"]["orders"]["forward"]["change_post_hits"], 3)


if __name__ == "__main__":
    unittest.main()
