"""Registered directional checks on an already released, complete R14P-3 export.

Standard library only. No dataset, model, prompt files or label lookups. Output
uses counts per person, never canonical option indices or per-question scores.
"""
from __future__ import annotations

from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from proof import NATIVE, OFFICIAL, PIN, scrutinize
from audit import check, count, read, summarize, validate_receipt, validate_suite

ACTORS = ("user_b", "user_c", "user_d")
DENOM = {"psa": 28, "pet": 5}
PRIMARY = "k_advice"
PAIR = (("signal_gradient7", "gradient7"), ("signal_prompt_memory7", "prompt_memory7"))


def sensitivity(differences, denominator):
    """Equal weights. Enumerate 8 sign vectors and 27 ordered cluster triples exactly."""
    check(set(differences) == set(ACTORS) and denominator in DENOM.values(), "Three people required")
    x = tuple(differences[k] for k in ACTORS)
    check(all(type(v) is int and abs(v) <= denominator for v in x), "Expected hit differences")
    s = sum(x)
    signs = [sum(a*b for a, b in zip(x, t, strict=True)) for t in product((-1, 1), repeat=3)]
    boot = sorted(sum(t) for t in product(x, repeat=3))
    loo = [(s-v)/(2*denominator) for v in x]
    return dict(
        denominator_per_person=denominator, delta_hits=differences, mean_delta=s/(3*denominator),
        wins=sum(v > 0 for v in x), ties=x.count(0), losses=sum(v < 0 for v in x),
        leave_one_out=[min(loo), max(loo)], sign_sums=signs,
        two_sided_tail=sum(abs(v) >= abs(s) for v in signs)/8,
        sorted_resampled_sums=boot,
        # Inverse empirical CDF at .025/.50/.975. No interpolation.
        cluster_quantiles=[boot[i]/(3*denominator) for i in (0, 13, 26)],
    )


def difference(rows, arm, baseline, metric):
    delta = {who: rows[arm][metric][who]-rows[baseline][metric][who] for who in ACTORS}
    return sensitivity(delta, DENOM[metric])


def official_sensitivity(rows, controls):
    """Repeat model selection at the *group* level, never per person.

    A fixed rival can lose under every draw used by a different rival.
    This diagnostic recomputes the strongest comparator for each draw.
    """
    def compare(people):
        def score(k):
            return sum(rows[k]["psa"][a] for a in people)
        best = max(map(score, controls))
        return dict(best=[k for k in controls if score(k) == best],
                    delta=(score(PRIMARY) - best)/(len(people)*DENOM["psa"]))
    dropped = {who:compare(tuple(a for a in ACTORS if a != who)) for who in ACTORS}
    boot = [compare(t) for t in product(ACTORS, repeat=3)]
    ordered = sorted(x["delta"] for x in boot)
    return dict(full=compare(ACTORS), omit=dropped,
                cluster_quantiles=[ordered[i] for i in (0, 13, 26)],
                cluster_wins=sum(x > 0 for x in ordered),
                cluster_ties=ordered.count(0), cluster_losses=sum(x < 0 for x in ordered),
                cluster_best_including_ties={k:sum(k in x["best"] for x in boot) for k in controls})


def summarize_profile(batch, native):
    check(set(batch) == set(ACTORS), "Incomplete cohort")
    arms = sorted(batch[ACTORS[0]])
    check(all(set(p) == set(arms) for p in batch.values()), "Mismatched arms")
    rows = {}
    for name in arms:
        users = {who: row[name] for who, row in batch.items()}
        check(all(r["joint_from_scorer"] for r in users.values()), "Exact joint counts required")
        hits = {}
        for metric, n in DENOM.items():
            values = {}
            for who, row in users.items():
                a, b = row["robust"][metric]
                check(count(a) and a == b <= n, "Joint endpoint missing or invalid")
                values[who] = a
            hits[metric] = values
        rows[name] = dict(**hits, totals={m:sum(v.values()) for m,v in hits.items()})
    controls = NATIVE if native else OFFICIAL
    best = max(rows[k]["totals"]["psa"] for k in controls)
    strongest = [k for k in controls if rows[k]["totals"]["psa"] == best]
    pairs = [(PRIMARY, other) for other in arms if other != PRIMARY]
    pairs.extend(PAIR if native else (("k_advice_fast", "k_scope0_fast"),))
    comparisons = {a+"-"+b:{m:difference(rows, a, b, m) for m in DENOM} for a, b in pairs}
    summary = dict(joint_hits=rows, strongest_official=strongest, comparisons=comparisons,
                   official_sensitivity=official_sensitivity(rows,controls))
    if native:
        # Descriptive only. Keep every arm in the full comparison, including
        # no-change returns and failures. No per-user or per-window deletion.
        clean = [k for k in controls if all(p[k]["cost"]["editor_windows"] > 0 and
                                           p[k]["cost"]["editor_failures"] == 0
                                           for p in batch.values())]
        summary["official_zero_failed_windows"] = clean
        summary["best_clean_official_total"] = max((rows[k]["totals"]["psa"] for k in clean), default=None)
        summary["zero_failure_sensitivity"] = official_sensitivity(rows,clean) if clean else None
    return summary


def verdict(profiles):
    """Strict rules use integers so a one-hit difference or exact tie survives aggregation."""
    def delta(profile, a, b, metric="psa"):
        return profiles[profile]["joint_hits"][a]["totals"][metric] - profiles[profile]["joint_hits"][b]["totals"][metric]

    def beats_simple(name):
        hits = profiles[name]["joint_hits"]
        return {**{k:delta(name, PRIMARY, k) > 0 for k in ("last", "log_last", "fewshot")},
                **{"last_nonloss_"+who:hits[PRIMARY]["psa"][who] >= hits["last"]["psa"][who]
                   for who in ACTORS}}

    def beats_official(name):
        return {k:delta(name, PRIMARY, k) > 0 for k in OFFICIAL}

    rules = {
        "P1": beats_simple("q4:cap"),
        "P2": beats_official("q4:cap"),
        "P3": dict(psa_gain=delta("q4:cap", PRIMARY, "k_scope0") > 0,
                   pet_nonloss=delta("q4:cap", PRIMARY, "k_scope0", "pet") >= 0),
        "P4": {k+"_"+key:passed for k in ("q4:cap", "smp:cap") for key, passed in (
            ("pet_gain", delta(k, PRIMARY, "k_commit", "pet") > 0),
            ("psa_nonloss", delta(k, PRIMARY, "k_commit") >= 0))},
        "P5": {**beats_simple("smp:cap"), **beats_official("smp:cap")},
        "P6": {a:delta("q4:native", a, b) > 0 for a, b in PAIR},
    }
    return {k:dict(conditions=v, passed=all(v.values())) for k, v in rules.items()}


def analyze(jobs):
    groups = {}
    for j in jobs.values():
        current = groups.setdefault(j["profile"], {})
        check(j["actor"] not in current and j["seed"] == 1729, "One registered seed per person")
        current[j["actor"]] = j["arms"]
    check(set(groups) == {m+":"+b for m in ("q4", "smp") for b in ("cap", "native")}, "Missing profile")
    profiles = {k:summarize_profile(v, k.endswith(":native")) for k, v in groups.items()}
    decisions = verdict(profiles)
    return dict(profiles=profiles, decisions=decisions,
                joint_model_replication=all(decisions[k]["passed"] for k in ("P1", "P2", "P5")))


def repeatability(report, plan):
    # A separate native process repeats these cap arms with the same nominal
    # observer/reader settings. Count discordant and invalid pairs independently.
    result = {}
    for actor in ACTORS:
        result[actor] = {}
        for model in plan["models"]:
            def trials(budget):
                return report["reports"][f"{actor}--{model}--{budget}--s1729"]["algorithms"]

            cap, native = trials("cap"), trials("native")
            result[actor][model] = {}
            for arm in ("none", "last", PRIMARY):
                by_order = {}
                for order in plan["orders"]:
                    x, y = [q[arm]["outcomes"][order]["choices"] for q in (cap, native)]
                    by_order[order] = dict(
                        different=sum(i != j for i,j in zip(x, y, strict=True)),
                        invalid_either=sum(min(i,j) < 0 for i,j in zip(x, y, strict=True)),
                        n=len(x))
                result[actor][model][arm] = by_order
    return result


def confirmed(args):
    plan, proof, costs = scrutinize(args.proof, args.proof_sha256)
    claim = args.proof.with_name(args.proof_sha256+".started")
    receipt = args.proof.with_name(args.proof_sha256+".released.json")
    check(claim.is_file() and not claim.is_symlink() and claim.read_bytes() == PIN.encode()
          and not args.proof.with_name(args.proof.name+".pending").exists(), "Missing or unresolved start")
    # Check the receipt before opening the scored export.
    ref = dict(plan_sha256=PIN, proof_sha256=args.proof_sha256, report_sha256=args.report_sha256)
    body = (json.dumps(ref, sort_keys=True, separators=(",",":"))+"\n").encode()
    check(receipt.is_file() and not receipt.is_symlink() and receipt.stat().st_size <= 4096
          and receipt.read_bytes().replace(b"\r\n",b"\n") == body, "Missing or mismatched receipt")
    release = read(args.report, args.report_sha256)
    ref["receipt_lf_sha256"] = validate_receipt(
        SimpleNamespace(**vars(args), plan_sha256=PIN, receipt=receipt, scorer=None), plan, release)
    jobs = validate_suite(plan, proof, release, PIN, args.proof_sha256)
    report = analyze(jobs)
    ledger = summarize(jobs, [])
    per_job = {}
    for key, job in jobs.items():
        per_job[key] = {}
        raw = release["reports"][key]["algorithms"]
        for arm, r in job["arms"].items():
            x = raw[arm]
            stats = dict(extraction=x["extraction"], editor=x["editor"],
                         **{o:v["reader"] for o,v in x["outcomes"].items()})
            per_job[key][arm] = dict(
                editor_errors=x["editor_errors"],
                stop_counts={s:t["finish"] for s,t in stats.items()},
                truncated={s:t["finish"].get("length",0) for s,t in stats.items()},
                http_not_200={s:t["attempts"]-t["http_200"] for s,t in stats.items()})
    code = [Path(__file__), HERE/"proof.py", *(HERE.parent/p for p in ("audit.py","measures.py","joint.py"))]
    return dict(scope="R14P-3, complete post-release audit, descriptive only", inputs=ref,
                source_lf_sha256={p.name:sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
                                  for p in code}, actor_order=list(ACTORS),
                **report, summary=ledger, transport=per_job,
                repeatability=repeatability(release, plan), preflight=costs)


def main():
    cli = ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("proof", "report"):
        cli.add_argument("--"+name, type=Path, required=True)
        cli.add_argument("--"+name+"-sha256", required=True)
    cli.add_argument("--released", action="store_true", required=True)
    target = cli.add_mutually_exclusive_group(required=True)
    target.add_argument("--out", type=Path)
    target.add_argument("--match", type=Path)
    args = cli.parse_args()
    result = confirmed(args)
    data = (json.dumps(result, sort_keys=True, separators=(",",":"), allow_nan=False)+"\n").encode()
    if args.match:
        check(args.match.read_bytes().replace(b"\r\n", b"\n") == data, "Summary differs")
    else:
        with args.out.open("xb") as handle:
            handle.write(data)
    print("R14P-3 summary SHA-256", sha256(data).hexdigest())
    print({k:v["passed"] for k,v in result["decisions"].items()})


if __name__ == "__main__":
    main()
