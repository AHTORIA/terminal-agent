"""Receipt-gated R1 review. Independent new-matrix decisions and abandoned-run costs only."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import os
from pathlib import Path
import sys
from types import SimpleNamespace


HERE = Path(__file__).resolve()
REFEREE = HERE.parents[1] / "procedure_referee"
PINS = {
    "rebuild.py": "4c7f8e9b8b6be6fb8f1b4e17ba31547ebd96ec3a8402db54e3ea8841c8336bae",
    "verify.py": "dcf9cdbec2ac55d152015ea483463b5660c8b169c0cab69fe6fa559faac5e9c9",
    "ledger.py": "99373a13b52bdac5e80cff110a607ef6e54b32f9285bd1b1fcfb9dece99e557d",
    "rules.py": "9e3a9ed499c10fe0b3213e023dd84c9d90d86f92421f28bf6713549a66971224",
}
NOTE = "d2a006592ff776f496ba22b3e36eed33e626d72fd3c19aac99d3d00120402b96"
OLD_KEY = "user_d--smp--cap--s1729"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def lf_hash(path):
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


for name, pin in PINS.items():
    folder = HERE.parent if name == "rebuild.py" else REFEREE
    check(lf_hash(folder / name) == pin, "Review dependency changed " + name)
sys.path[:0] = [str(HERE.parent), str(REFEREE)]
import rebuild as r
import ledger
import rules
import verify

for module in (r, ledger, rules, verify):
    path = Path(module.__file__).resolve()
    check(path.parent == (HERE.parent if module is r else REFEREE) and lf_hash(path) == PINS[path.name],
          "Unexpected reviewer import")


def offline(event, args):
    if event in ("subprocess.Popen", "socket.connect", "socket.bind", "socket.getaddrinfo"):
        raise RuntimeError("Offline review only")


class Study:
    """Supply the unchanged referee with three whitelisted roots after release."""
    def __init__(self, old, new):
        self.map = {"data": old / "data", "runs": new / "runs", "logs": new / "logs"}

    def __truediv__(self, name):
        return self.map[name]


def gate(a):
    """Check explicit authorization and the completed receipt before reading any report bytes."""
    check(a.released and ledger.HEX.fullmatch(a.proof_sha256) and ledger.HEX.fullmatch(a.report_sha256),
          "Post-release authorization and two earlier pins required")
    proof = a.proof
    check(not os.path.lexists(proof.with_name(proof.name + ".pending")), "Scoring still pending")
    started = r.direct(proof.with_name(a.proof_sha256 + ".started"))
    check(started.read_bytes() == r.PLAN.encode(), "Invalid scoring claim")
    receipt = r.direct(proof.with_name(a.proof_sha256 + ".released.json"))
    ids = dict(plan_sha256=r.PLAN, proof_sha256=a.proof_sha256, report_sha256=a.report_sha256)
    check(receipt.read_bytes().replace(b"\r\n", b"\n") == r.encode(ids) + b"\n", "Incomplete release")
    verify.receipt(r.direct(proof), r.direct(a.report), a.proof_sha256, a.report_sha256)
    return dict(**ids, receipt_lf_sha256=lf_hash(receipt))


def origins(a, plan):
    """Reconstitute the source, command substitutions and the two-job execution receipts."""
    old, new = a.study, a.new_study
    m = r.read(new / r.MANIFEST, a.manifest_sha256)
    jobs = [SimpleNamespace(key=k, arms=list(rules.ARMS[b])) for k, _, _, b, _ in verify.sequence(plan)]
    check(m["format"] == r.FORMAT and m["source_path"] == str(old) and m["new_path"] == str(new)
          and m["plan"] == verify.PIN == r.PLAN and m["launcher"] == PINS["rebuild.py"]
          and m["registration"] == NOTE == lf_hash(r.PLAN_NOTE)
          and m["copied"] == [j.key for j in jobs[:10]] and m["fresh"] == [j.key for j in jobs[10:]],
          "Wrong rebuild registration or roots")
    original = r.direct(a.commands).read_bytes()
    canonical = "\n".join(original.decode("utf-8-sig").splitlines())
    check(sha256(original).hexdigest() == m["archived_commands"]
          and sha256(canonical.encode()).hexdigest() == m["original_commands"], "Old commands changed")
    check(r.digest(m["source"]) == m["source_sha256"] == a.source_sha256
          and r.source_inventory(old, jobs, m["original_commands"]) == m["source"],
          "Old receipts or checkpoints changed")
    before = r.parse_matrix(canonical, jobs, range(1, 13))
    text = r.direct(new / r.COMMANDS).read_text(encoding="utf8")
    after = r.parse_matrix(text, jobs, [11, 12])
    for n in (11, 12):
        cmd = list(before[n])
        job = jobs[n-1]
        check(cmd.count("--out") == cmd.count("--root") == cmd.count("--release") == 1
              and "--resume" not in cmd and cmd[cmd.index("--root")+1] == str(old / "data")
              and cmd[cmd.index("--freeze")+1] == m["plan_path"]
              and cmd[cmd.index("--arms")+1:-1] == job.arms, "Unexpected replay command")
        i = cmd.index("--out") + 1
        check(cmd[i] == str(old / "runs" / job.key), "Source output mismatch")
        cmd[i] = str(new / "runs" / job.key)
        check(cmd == after[n], "Changed replay apart from output directory")
    ctx = SimpleNamespace(args=a, src=old, dst=new, jobs=jobs, pair=SimpleNamespace(commands=after),
                          manifest=m, logs=new / "logs")
    return m, r.verify(ctx)


def stage_summary(calls):
    return dict(known=ledger.cost(calls), missing_input=sum(c.get("input") is None for c in calls),
                missing_output=sum(c.get("output") is None for c in calls),
                missing_ms=sum("ms" not in c for c in calls),
                status=dict(Counter(str(c["http"]) for c in calls)),
                length_stops=sum(c.get("stop") == "length" for c in calls))


def abandoned(old, files, new, confirmed):
    """Count unique physical files and reconcile old aggregates. Never compute old accuracy."""
    used = {r.PENDING}
    cache = {}
    stages = {stage: [] for stage in ("extract", "edit", "read")}

    def load(name):
        check(name in files, "Missing abandoned-run receipt")
        used.add(name)
        return r.read(old / name, files[name])

    def reference(name):
        # New configuration and deterministic raw schedule only. No value or cost substitution.
        return r.read(new / name, confirmed[name])

    def event(name, stage, cap):
        if name not in cache:
            row = load(name)
            calls = ledger.charge(row, stage, cap)
            stages[stage].extend(calls)
            cache[name] = row
        row = cache[name]
        check(row["stage"] == stage and row["cap"] == cap, "Inconsistent cache reference")
        return row

    check(r.fingerprint(old / r.PENDING) == files[r.PENDING]
          and ledger.HEX.fullmatch((old / r.PENDING).read_text(encoding="ascii")), "Missing edit marker")
    cfg = load("config.json")
    check(cfg == reference("config.json") and cfg["cap"] == "cap" and cfg["sessions"] == 99,
          "Old job configuration mismatch")
    verified = load("verified.json")
    check(len(verified["readings"]) == 99, "Missing extractions")
    for i in range(99):
        event(f"signals/{i:03}.json", "extract", 1)
    extracts = stages["extract"]
    ledger.usage(extracts, verified["usage"])
    arms = rules.CAP_ARMS[:31]
    check(rules.CAP_ARMS[31] == "gradient7", "Unexpected registered interruption")
    by_editor, slots, old_failures = {}, 0, 0
    for arm in arms:
        pred = load(arm + "/predictions.json")
        check(pred["arm"] == arm and set(pred["outcomes"]) == set(rules.ORDERS), "Incomplete old arm")
        needs = arm not in (*rules.RAW, "none", "fewshot") and not arm.startswith("log_")
        ledger.usage(extracts if needs else [], pred["shared_extraction"])
        updates = pred["updates"]
        ends = [x["after"] for x in reference(arm + "/predictions.json")["updates"]] if arm in rules.RAW else []
        check([x["after"] for x in updates] == ends, "Abandoned editor schedule mismatch")
        edits, policy = [], ledger.BASE
        for item in updates:
            row = event(f"{arm}/edits/{item['after']:03}.json", "edit", 99-len(edits))
            policy = ledger.check_edit(item, row, policy)
            edits.extend(row["http"])
        ledger.usage(edits, pred["editor"])
        if ends:
            by_editor[arm] = dict(windows=len(ends), physical=ledger.cost(edits))
        for order in rules.ORDERS:
            branch = pred["outcomes"][order]
            check(len(branch["choices"]) == 33, "Wrong number of old read slots")
            calls, failures = [], []
            for i, item in enumerate(branch["choices"]):
                key = item["key"]
                check(ledger.HEX.fullmatch(key), "Invalid old reader key")
                row = event("reads/" + key + ".json", "read", 1)
                check(row["key"] == key, "Unbound old reader")
                calls.extend(row["http"])
                slots += 1
                if row["error"]:
                    failures.append([i, row["error"]])
            check(failures == branch["failures"], "Failed reader count mismatch")
            old_failures += len(failures)
            ledger.usage(calls, branch["reader"])

    # Gradient has no completed arm aggregate. Include each preceding edit once.
    ends = [x["after"] for x in reference("gradient7/predictions.json")["updates"]]
    check(42 in ends and ends == sorted(set(ends)), "Unregistered pending window")
    preceding = ends[:ends.index(42)]
    partial = []
    for cursor in preceding:
        row = event(f"gradient7/edits/{cursor:03}.json", "edit", 99-len(partial))
        partial.extend(row["http"])
    by_editor["gradient7"] = dict(windows=len(preceding), physical=ledger.cost(partial))
    check(used == set(files), "Unallocated old checkpoint")
    calls = [c for group in stages.values() for c in group]
    return dict(verified=True, completed_arms=len(arms), completed_arm_read_slots=slots,
                logical_failed_read_slots=old_failures,
                physical_read_files=sum(e["stage"] == "read" for e in cache.values()),
                physical_checkpoints=len(cache), zero_http_checkpoints=sum(not e["http"] for e in cache.values()),
                stages={stage: stage_summary(group) for stage, group in stages.items()},
                known_physical=ledger.cost(calls), editors=by_editor, old_accuracy_computed=False,
                pending_call_ceiling_under_cap=99-len(partial))


def spending(matrix, old, files, new, confirmed):
    unresolved = dict(job=OLD_KEY, path=r.PENDING, attempts=None, input=None, output=None, milliseconds=None)
    try:
        abandoned_job = abandoned(old, files, new, confirmed)
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, OSError, OverflowError) as exc:
        # Never print raw stored fields or assume a corrupt row consumed no resources.
        abandoned_job = dict(verified=False, known_physical=None,
                             reason="abandoned receipt reconciliation failed", category=type(exc).__name__)
    known = (ledger.sumcost([matrix, abandoned_job["known_physical"]])
             if abandoned_job["verified"] else None)
    return dict(matrix_physical=matrix, abandoned=abandoned_job, known_physical_subtotal=known,
                unresolved=[unresolved], exact_research_cost=None, historical_cost_complete=False)


def compare(summary, conclusions, ids):
    check(summary["inputs"] == ids, "Decision summary bound to different evidence")
    check(set(summary["decisions"]) == set(conclusions["verdict"]), "Missing decision")
    for label, verdict in conclusions["verdict"].items():
        row = summary["decisions"][label]
        expected = conclusions["checks"][label]
        if label == "P4":
            expected = {k.replace("_", ":cap_", 1): v for k, v in expected.items()}
        check(row["passed"] is verdict and r.digest(row["conditions"]) == r.digest(expected),
              "Disagreement on a preregistered clause")
    joint = all(conclusions["verdict"][p] for p in ("P1", "P2", "P5"))
    check(summary["joint_model_replication"] is joint, "Cross-model decision mismatch")
    check(set(summary["profiles"]) == {k.replace("_", ":") for k in conclusions["profiles"]},
          "Unexpected comparison groups")
    for name, values in conclusions["profiles"].items():
        group = summary["profiles"][name.replace("_", ":")]
        check(set(group["joint_hits"]) == set(values["hits"])
              and group["strongest_official"] == values["strongest_official"], "Official comparison mismatch")
        for arm, people in values["hits"].items():
            reported = group["joint_hits"][arm]
            for metric in ("psa", "pet"):
                counts = {who: row[metric] for who, row in people.items()}
                check(r.digest(reported[metric]) == r.digest(counts)
                      and reported["totals"][metric] == sum(counts.values()), "Joint hit count mismatch")


def audit(a):
    ids = gate(a)
    plan = verify.registration()
    manifest, finish = origins(a, plan)
    args = SimpleNamespace(released=True, proof=a.proof, report=a.report, proof_sha=a.proof_sha256,
                           report_sha=a.report_sha256, study=Study(a.study, a.new_study))
    reviewed = verify.validate(args, plan)
    check(reviewed["launch"]["verified"] is False, "A single-run timeline cannot replace the two stages")
    if a.summary:
        compare(r.read(a.summary, a.summary_sha256), reviewed["conclusions"], ids)
    source = manifest["source"]
    old, new = a.study / "runs" / OLD_KEY, a.new_study / "runs" / OLD_KEY
    costs = spending(reviewed["totals"]["physical"], old, source["jobs"][OLD_KEY]["files"],
                     new, finish["runs"][OLD_KEY]["files"])
    check(r.inventory(old) == source["jobs"][OLD_KEY] and r.inventory(new) == finish["runs"][OLD_KEY],
          "Job 11 changed during accounting")
    check(gate(a) == ids, "Release changed during review")
    for name, pin in [(r.MANIFEST, a.manifest_sha256), (r.FINISH, a.finish_sha256)]:
        check(r.fingerprint(a.new_study / name) == pin, "Reconstruction evidence changed")
    return dict(scope="R14P-3-R1, 235 carried forward and 47 freshly generated conditions",
                original_complete=False, pinned=dict(**ids, source_sha256=a.source_sha256,
                manifest_sha256=a.manifest_sha256, finish_sha256=a.finish_sha256,
                summary_sha256=a.summary_sha256, review_lf_sha256=lf_hash(HERE), dependencies=PINS),
                launch=dict(two_stage_records_checked=True, old_job11_exit_recorded=bool(source["timeline"][-1]["exit"]),
                            old_process_stop_independently_proven=False, single_run_verified=False),
                decision_summary_matched=True if a.summary else None,
                spending=costs, independent_review=reviewed)


def arguments():
    cli = ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--released", action="store_true", required=True)
    for name in ("study", "new-study", "commands", "proof", "report", "summary"):
        cli.add_argument("--" + name, required=name != "summary", type=Path)
    for name in ("source", "manifest", "finish", "proof", "report", "summary"):
        cli.add_argument("--" + name + "-sha256", required=name != "summary", type=str.lower)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--match", type=Path)
    a = cli.parse_args()
    check(bool(a.summary) == bool(a.summary_sha256), "Summary and its prior digest must be supplied together")
    for name in ("source", "manifest", "finish", "proof", "report", "summary"):
        pin = getattr(a, name + "_sha256")
        check(pin is None or ledger.HEX.fullmatch(pin), "Invalid pin")
    a.study, a.new_study = [r.direct(p, True).resolve(strict=True) for p in (a.study, a.new_study)]
    check(not (a.new_study.is_relative_to(a.study) or a.study.is_relative_to(a.new_study)),
          "Use the original and rebuilt external roots")
    paths = [a.report, a.out or a.match] + ([a.summary] if a.summary else [])
    check(a.proof.resolve().parent == a.new_study and not a.new_study.is_relative_to(r.REPO)
          and all(not p.resolve().is_relative_to(d) for p in paths
                  for d in (a.study, a.new_study / "runs", a.new_study / "logs", a.new_study / "data")),
          "Use the rebuilt proof and keep exports away from source, checkpoints and logs")
    check(not a.out or not a.out.resolve().is_relative_to(r.REPO), "Keep review output outside the repository")
    check(not a.out or not os.path.lexists(a.out), "Choose a new output file")
    return a


def main():
    sys.addaudithook(offline)
    a = arguments()
    review = audit(a)
    data = r.encode(review) + b"\n"
    if a.out:
        r.write_new(a.out, data)
    else:
        check(r.direct(a.match).read_bytes() == data, "Earlier review differs")
    ok = review["spending"]["abandoned"]["verified"]
    print("review_sha256", sha256(data).hexdigest(), "old_receipts_verified", ok,
          "exact_research_cost", "unknown", "summary_matched", review["decision_summary_matched"])
    if not ok:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
