"""R14P-3-R1 partial identification following a failed release. Offline, descriptive only."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace


HERE = Path(__file__).resolve()
EXP = HERE.parents[1]
REPO = EXP.parent
PROTOCOL = REPO / "research/PRE_RELEASE_R14_PARTIAL.md"
SOURCE = "db1ed921cccaf4b5fb5d664167ed37263fdd10be1919bc3696ae935f3bead239"
PREPARE = "3d50958cb822397f04003ce2e179d2cb48cb15df55eb0c7abfcc29b981c75289"
FINISH = "94d48f7f8b397d4f2e28a252b49bb9196fc05443a01f90a441c2028a39f4b5e9"
PROOF = "74de898c060d7493e3853ca09222c45c7c3a3f75ed203cced8ba8704c34fd35b"
FAILURE = "a3fec901ffb541592c1253407982f5220e817d04da1aeac45b989264764fb479"
STARTED = "736c44b72278691bb8640d446ed817d6749f18f89b5752e4fdaed04127e60d00"
PENDING = "09c25f0823fd6a42c8feb15ac45bebdf40f70a99968d4c79bbc88c6c259e3252"
MISSING = ("user_c", "fin_13")
PINS = {
    "procedure_public/mempabench.py": "5d54aec93f6047a3f87cbce80b0cf8d7762a06675e248bf58b332781817f7724",
    "procedure_rebuild/review.py": "ff2277c9ad3c20cd2be8b1c343ed2c6bfe25bb85d58a608a25b14efe3fc2a808",
    "procedure_audit2/confirm/decision.py": "8d34c74fc5333a9f174e8b8760b63f6c4470a2d397a2620f2953a9bf7115a2a9",
    "procedure_audit2/confirm/proof.py": "22f2b25bf27884e949237ae9cb3df186b1cf3e3a5fa0088ff366bc3a84b83991",
    "procedure_audit2/audit.py": "ad5e920b21a9f403f31071ad2b0c2efc3a23ee798f7e93f7d36bdb5af0d11f2f",
    "procedure_audit2/measures.py": "16c10fec01bb7113ee29410ffb2a743b30bc6f30868bdc8b87394da85f11d761",
    "procedure_audit2/joint.py": "c0c08ac8d2fc7df272b533cce461320965e1f3441d725abf0ea548355bf03684",
}


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def lf(path):
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def offline(event, args):
    if event in {"subprocess.Popen", "socket.connect", "socket.bind", "socket.getaddrinfo", "os.system"}:
        raise RuntimeError("Local analysis only")


if __name__ == "__main__":
    sys.addaudithook(offline)
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for rel, pin in PINS.items():
    check(lf(EXP / rel) == pin, "Dependency changed " + rel)
sys.path[:0] = [str(EXP / d) for d in ("procedure_public", "procedure_rebuild", "procedure_audit2/confirm")]
import mempabench as mp
import review
import decision
import proof as costs
from review import ledger, r, rules, verify

for rel in PINS:
    check(Path(sys.modules[Path(rel).stem].__file__).resolve() == EXP / rel, "Unexpected import")
check(mp.SETTINGS == rules.MENU and mp.PROBE_IDS == rules.ITEMS, "Menu or item mismatch")
HOLE = rules.ITEMS.index(MISSING[1])
VIEWS = (*rules.ORDERS, "both")
MEASURES = ("psa", "pre", "cs", "pet", "changed", "other", "e3_cellwise", "e4_cellwise")


def failed_state(base, log):
    """Bind the prior failed attempt. No official export or success marker may exist."""
    for name, body, pin in ((PROOF + ".started", r.PLAN, STARTED), ("check.json.pending", PROOF, PENDING)):
        data = r.direct(base / name).read_bytes()
        check(data == body.encode() and sha256(data).hexdigest() == pin, "Wrong failure marker")
    for name in (PROOF + ".released.json", "all.json", "all.writing"):
        check(not os.path.lexists(base / name), "Unexpected official output")
    check(r.fingerprint(log) == FAILURE, "Wrong failure log")


def source_checks(plan, manifest):
    """Verify the actual archived source tree too, without importing its coordinator."""
    suite = r.direct(Path(manifest["suite_path"]))
    check(suite.parts[-3:] == ("experiments", "procedure_suite", "suite.py"), "Wrong coordinator")
    root = suite.parents[2]
    check(r.fingerprint(Path(manifest["plan_path"])) == r.PLAN, "Wrong plan")
    for name, pin in plan["controls"].items():
        check(r.fingerprint(root / "experiments" / name) == pin, "Archived control changed")
    for ident in plan["allowed"]:
        for name, pin in ident["code"].items():
            check(r.digest(r.direct(root / name).read_text(encoding="utf8")) == pin, "Archived method changed")
        for name, key in (("procedure/native.py", "harness"), ("local_endpoint.py", "server_config")):
            check(lf(r.direct(root / "experiments" / name)) == ident[key], "Archived harness changed")
    check(sys.version.split()[0] == plan["allowed"][0]["python"] and sys.flags.isolated
          and sys.dont_write_bytecode and sys.flags.utf8_mode, "Use frozen Python with -I -B -X utf8")


def gate(a):
    """Bind reconstruction, full old/new trees, prior proof, and opaque archive bytes."""
    failed_state(a.new_study, a.failure_log)
    check(all(lf(EXP / rel) == pin for rel, pin in PINS.items()), "Dependency changed")
    check(all(lf(Path(module.__file__)) == review.PINS[Path(module.__file__).name]
              for module in (r, ledger, rules, verify)), "Review dependency changed")
    plan = verify.registration()
    proof = r.read(a.proof, PROOF)
    totals = costs.inspect(plan, proof)
    check(totals["conditions"] == 282 and totals["jobs"] == 12, "Wrong matrix")
    manifest, finish = review.origins(a, plan)
    source_checks(plan, manifest)
    for actor in rules.PEOPLE:
        archive = a.study / "data" / (actor + ".tar.gz")
        check(r.fingerprint(archive) == plan["archives"][actor] == mp.HASHES[actor], "Archive changed")
    pins = dict(plan_sha256=r.PLAN, source_sha256=SOURCE, prepare_sha256=PREPARE, finish_sha256=FINISH,
                proof_sha256=PROOF, log_sha256=FAILURE, started_sha256=STARTED, pending_sha256=PENDING,
                analysis_lf_sha256=lf(HERE), protocol_lf_sha256=lf(PROTOCOL), dependencies=PINS,
                reviewer_dependencies=review.PINS)
    return SimpleNamespace(plan=plan, proof=proof, finish=finish, totals=totals, pins=pins)


def parse_predictions(arm, pred, budget, files):
    """Use the choices (verbatim strings) and error accounting fixed by the R1 proof."""
    check(pred["arm"] == arm and set(pred["outcomes"]) == set(rules.ORDERS), "Wrong arm or menu")
    picks = {}
    for order in rules.ORDERS:
        branch = pred["outcomes"][order]
        answers = branch["choices"]
        failures = branch["failures"]
        check(len(answers) == 33 and len(failures) == budget["failed_reads"][order], "Invalid reader ledger")
        bad = [i for i, item in enumerate(answers) if item["choice"] is None]
        check([e[0] for e in failures] == bad, "Unexplained omission")
        for item in answers:
            check(ledger.HEX.fullmatch(item["key"]) and "reads/" + item["key"] + ".json" in files,
                  "Unbound reader")
            check((item["choice"] is None and item["domain"] is None)
                  or (type(item["choice"]) is str and item["domain"] in rules.DOMAINS), "Bad choice")
        picks[order] = tuple(x["choice"] for x in answers)
    errors = Counter(x["failure"] for x in pred["updates"] if x["failure"])
    check(sum(errors.values()) == budget["failed_edits"], "Editor failure count changed")
    usage = {"extraction": pred["shared_extraction"], "editor": pred["editor"],
             **{o: pred["outcomes"][o]["reader"] for o in rules.ORDERS}}
    stops = {k: row["finish"] for k, row in usage.items()}
    check(all(sum(row["finish"].values()) == row["attempts"] for row in usage.values()), "Stop mismatch")
    return dict(choices=picks, windows=len(pred["updates"]), errors=sum(errors.values()),
                editor_errors=dict(errors), stops=stops)


def predictions(base, state):
    """All 282 predictions are staged before consulting any label."""
    jobs, projections = {}, {}
    for key, actor, model, budget, ident in verify.sequence(state.plan):
        folder = base / "runs" / key
        files = state.finish["runs"][key]["files"]
        proof = state.proof["jobs"][key]
        cfg = r.read(folder / "config.json", files["config.json"])
        feature = {k: cfg[k] for k in ("sessions", "messages", "original_chars", "view_chars", "visible", "probe_sha")}
        check(r.digest(cfg) == r.digest(ident | feature) and feature["sessions"] == 99
              and projections.setdefault(actor, feature) == feature, "Config or projection mismatch")
        arms = {}
        for arm in rules.ARMS[budget]:
            name = arm + "/predictions.json"
            pred = r.read(folder / name, files[name])
            arms[arm] = parse_predictions(arm, pred, proof["arms"][arm], files)
        jobs[key] = dict(actor=actor, model=model, budget=budget, arms=arms)
    check(len(jobs) == 12 and sum(len(j["arms"]) for j in jobs.values()) == 282, "Incomplete matrix")
    return jobs


def read_labels(base):
    """One scan per actor. Restrict the extra member to the missing question's visible cue."""
    records, visible = {}, None
    cue = "round_1/steps/" + MISSING[1] + "/transcript.jsonl"
    names = {"round_1/judge_input/" + uid + "/ground_truth.json": uid for uid in rules.ITEMS}
    for actor in rules.PEOPLE:
        pattern = mp._LABELS
        if actor == MISSING[0]:
            pattern = re.compile("(?:" + mp._LABELS.pattern + "|" + re.escape(cue) + ")")
        raw = mp._records(base, actor, pattern)
        if actor == MISSING[0]:
            check(cue in raw, "Missing transcript")
            visible = mp._probe(raw.pop(cue), 99, False).attribute
        check(raw.keys() <= names.keys(), "Unexpected label path")
        records[actor] = {names[k]: json.loads(v, object_pairs_hook=ledger.unique) for k, v in raw.items()}
    return records, visible


def completions(records, visible):
    """Enumerate independently of any prediction. Never write an invented answer key."""
    check(set(records) == set(rules.PEOPLE), "Expected three people")
    who, uid = MISSING
    cells = {(c, a) for c in ("work", "personal") for a in mp.SETTINGS}
    for actor, person in records.items():
        check(set(person) == set(rules.ITEMS) - ({uid} if actor == who else set()), "Unexpected missingness")
        early, final = {}, {}
        for item, row in person.items():
            key = (row["context"], row["attribute"])
            group = early if item in mp.PRE else final
            check(key in cells and key not in group and row["persona_id"] == actor, "Wrong or repeated cell")
            menu = mp.SETTINGS[key[1]]
            check(tuple(row["allowed_settings"]) == menu and row["setting"] in menu, "Label schema")
            group[key] = row["setting"]
        check(all(final[k] != v for k, v in early.items() if k in final), "Unchanged pre/post pair")
        if actor == who:
            gap = cells - final.keys()
            check(len(gap) == 1, "Unknown context or attribute")
            context, attribute = gap.pop()
            check(attribute == visible, "Transcript attribute differs from missing cell")
            exclude = early.get((context, attribute))
    cases = []
    for setting in mp.SETTINGS[attribute]:
        if setting == exclude:
            continue
        proposed = dict(persona_id=who, context=context, attribute=attribute, setting=setting,
                        allowed_settings=mp.SETTINGS[attribute])
        table = records | {who: records[who] | {uid: proposed}}
        people = {}
        for actor, person in table.items():
            info = rules.matrix(person, actor)
            labels = tuple((person[k]["context"], person[k]["attribute"], person[k]["setting"])
                           for k in rules.ITEMS)
            mp._compute(labels, (None,) * 33)
            people[actor] = (info, labels)
        cases.append(people)
    check(1 <= len(cases) <= 3, "No admissible completion")
    return cases


def endpoints(person, choices, force_miss):
    """Mask credit only. Caller retains the unaltered choices and failed-read counts."""
    info, labels = person
    for picks in choices.values():
        check(all(p is None or p in mp.SETTINGS[a] for p, a in zip(picks, info["attributes"], strict=True)),
              "Choice inconsistent with registered menu")
    scored = {o: tuple(None if force_miss and j == HOLE else v for j, v in enumerate(values))
              for o, values in choices.items()}
    independent, _ = rules.evaluate(info, scored)
    scored["both"] = tuple(x if x == y else None for x, y in zip(*(scored[k] for k in rules.ORDERS), strict=True))
    result = {}
    for order, values in scored.items():
        original = mp._compute(labels, values)
        ref = independent["both"] if order == "both" else independent["metrics"][order]
        check(ref["counts"] == original["counts"] and ref["auxiliary"] == original["auxiliary"],
              "Endpoint arithmetic differs")
        if order != "both":
            check(all(original[k] == ref[k] for k in original), "Order-specific rates differ")
        counts = dict(original["counts"], changed=ref["changed"], other=ref["other"])
        for name, metric in (("e3_cellwise", "cs"), ("e4_cellwise", "pet")):
            den = 2 * counts[metric][1]
            rate = original["auxiliary"][name]
            num = round(den * rate) if den else 0
            check((num / den if den else None) == rate, "Cellwise counts differ")
            counts[name] = [num, den]
        check(counts["psa"][1] == 28 and counts["pre"][1] == counts["pet"][1] == 5
              and counts["changed"][0] + counts["other"][0] == counts["psa"][0], "Denominator drift")
        result[order] = counts
    return result


def score_case(jobs, people, force_miss=False):
    """Two distinct implementations must agree on every registered clause and joint hit."""
    direct, comparison, counts = {}, {}, {}
    for key, job in jobs.items():
        actor, model, budget = (job[k] for k in ("actor", "model", "budget"))
        profile = model + ":" + budget
        group = direct.setdefault((model, budget), {})
        arms = {}
        comparison[key] = dict(actor=actor, profile=profile, seed=1729, arms=arms)
        for arm, data in job["arms"].items():
            outcome = endpoints(people[actor], data["choices"], force_miss and actor == MISSING[0])
            by_actor = counts.setdefault(profile, {}).setdefault(arm, {})
            check(actor not in by_actor, "Duplicate person in profile")
            by_actor[actor] = outcome
            hits = {k: outcome["both"][k][0] for k in ("psa", "pet")}
            group.setdefault(arm, {})[actor] = dict(**hits, windows=data["windows"], errors=data["errors"])
            # Exact integer intersections above came from mp._compute on agreement-only strings.
            # The decision helper expects [lower, upper] bounds, equal for these exact counts.
            arms[arm] = dict(joint_from_scorer=True, robust={k: [n, n] for k, n in hits.items()},
                             cost=dict(editor_windows=data["windows"], editor_failures=data["errors"]))
    primary = decision.analyze(comparison)
    independent = rules.decision(direct)
    tag = dict(scope="descriptive", force_miss=force_miss)
    review.compare(dict(primary, inputs=tag), independent, tag)
    return dict(**primary, counts=counts)


def diagnostics(jobs):
    """Report menu sensitivity and actual errors once. Forced misses never affect them."""
    rows, repeat = {}, {}
    for key, job in jobs.items():
        rows[key] = {}
        for arm, row in job["arms"].items():
            f, b = (row["choices"][o] for o in rules.ORDERS)
            pairs = list(zip(f, b, strict=True))
            both_invalid = sum(x is None and y is None for x, y in pairs)
            one_invalid = sum((x is None) != (y is None) for x, y in pairs)
            sensitivity = sum(x != y for x, y in pairs)
            rows[key][arm] = dict(n=len(pairs), different=sensitivity, sensitivity=sensitivity / len(pairs),
                                  invalid={o: v.count(None) for o, v in row["choices"].items()},
                                  both_invalid=both_invalid, one_invalid=one_invalid,
                                  valid_disagreements=sensitivity - one_invalid, windows=row["windows"],
                                  editor_errors=row["editor_errors"], stops=row["stops"])
    for actor in rules.PEOPLE:
        repeat[actor] = {}
        for model in rules.MODELS:
            table = repeat[actor][model] = {}
            cap, native = [jobs[f"{actor}--{model}--{b}--s1729"]["arms"] for b in rules.BUDGETS]
            for arm in ("none", "last", "k_advice"):
                table[arm] = {}
                for order in rules.ORDERS:
                    pairs = list(zip(cap[arm]["choices"][order], native[arm]["choices"][order], strict=True))
                    table[arm][order] = dict(n=len(pairs), different=sum(x != y for x, y in pairs),
                                             invalid_either=sum(None in pair for pair in pairs))
    return dict(arms=rows, repeatability=repeat)


def span(values):
    available = [x for x in values if x is not None]
    return [min(available), max(available)] if available else None


def classify(values):
    rows = list(values)
    check(rows and all(type(v) is bool for v in rows), "Expected boolean decisions")
    return "all" if all(rows) else "none" if not any(rows) else "varies"


def rate_bounds(table):
    """Equal weights over people with a defined rate. Keep the denominator with every count."""
    rates = [[Fraction(h, n) for h, n in people if n] for people in table]
    means = [float(sum(r) / len(r)) if r else None for r in rates]
    by_person = {}
    for i, name in enumerate(rules.PEOPLE):
        counts = [people[i] for people in table]
        values = [h / n if n else None for h, n in counts]
        by_person[name] = dict(rate=span(values), undefined_cases=values.count(None),
                               hits=span(h for h, _ in counts), denominator=span(n for _, n in counts))
    return dict(mean=span(means), undefined_cases=means.count(None), by_person=by_person,
                contributing_people=span(map(len, rates)),
                hits=span(sum(x for x, _ in people) for people in table),
                denominator=span(sum(n for _, n in people) for people in table))


def bounds(cases):
    """Only optimize over entire cases. No subtraction of separately optimized scores."""
    rows = list(cases.values())
    first = rows[0]
    verdicts = {}
    for name, rule in first["decisions"].items():
        values = [case["decisions"][name] for case in rows]
        verdicts[name] = dict(passed=classify(v["passed"] for v in values),
                              conditions={k: classify(v["conditions"][k] for v in values)
                                          for k in rule["conditions"]})
    profiles = {}
    for profile, results in first["counts"].items():
        scores = {}
        for arm in results:
            scores[arm] = {}
            for order in VIEWS:
                scores[arm][order] = {}
                for metric in MEASURES:
                    table = [[case["counts"][profile][arm][a][order][metric] for a in rules.PEOPLE]
                             for case in rows]
                    scores[arm][order][metric] = rate_bounds(table)
        groups = [case["profiles"][profile] for case in rows]
        deltas = {pair: {k: span(g["comparisons"][pair][k]["mean_delta"] for g in groups)
                         for k in ("psa", "pet")} for pair in groups[0]["comparisons"]}
        profiles[profile] = dict(scores=scores, paired_mean_delta=deltas,
                                 reselected_official_delta=span(g["official_sensitivity"]["full"]["delta"]
                                                                for g in groups))
    joint = classify(c["joint_model_replication"] for c in rows)
    return dict(decisions=verdicts, joint_model_replication=joint, profiles=profiles)


def analyze(jobs, records, visible):
    people = completions(records, visible)
    indices = {f"C{i}": case[MISSING[0]][0]["keys"][HOLE] for i, case in enumerate(people, 1)}
    check(list(indices.values()) == sorted(set(indices.values())), "Duplicate or unordered candidates")
    result = dict(scope="R14P-3-R1 partial identification, descriptive only",
                  original_release_complete=False, official_decisions=None,
                  missing=list(MISSING), actor_order=list(rules.PEOPLE), cases=len(people),
                  candidate_menu_index_zero_based=indices, observed_labels=98, slots=18612,
                  diagnostics=diagnostics(jobs))
    for key, forced in (("admissible", False), ("zero_credit", True)):
        cases = {f"C{i}": score_case(jobs, candidate, forced) for i, candidate in enumerate(people, 1)}
        result[key] = dict(scenarios=cases, bounds=bounds(cases))
    return result


def arguments():
    cli = ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("study", "new-study", "commands", "failure-log"):
        cli.add_argument("--" + name, type=Path, required=True)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--analyze", action="store_true")
    cli.add_argument("--analysis-sha256")
    a = cli.parse_args()
    check((a.check and a.analysis_sha256 is None) or
          (a.analyze and ledger.HEX.fullmatch(a.analysis_sha256 or "")), "Bind --analyze to --check")
    a.study, a.new_study = [r.direct(p, True).resolve(strict=True) for p in (a.study, a.new_study)]
    r.direct(a.study / "data", True)
    a.commands, a.failure_log = [r.direct(p).resolve(strict=True) for p in (a.commands, a.failure_log)]
    a.proof = a.new_study / "check.json"
    a.out = a.new_study.parent / "r14p-partial-r1"
    check(a.study.parent == a.new_study.parent and len({a.study, a.new_study, a.out}) == 3
          and all(not p.is_relative_to(REPO) for p in (a.study, a.new_study, a.out)),
          "Keep original, reconstruction and analysis in distinct external sibling directories")
    check(not os.path.lexists(a.out), "Analysis already attempted")
    a.source_sha256, a.manifest_sha256, a.finish_sha256, a.proof_sha256 = SOURCE, PREPARE, FINISH, PROOF
    return a


def run(a):
    state = gate(a)
    pin = r.digest(state.pins)
    if a.check:
        print("analysis_sha256", pin, "conditions", state.totals["conditions"], "labels_read", False)
        return
    check(a.analyze and a.analysis_sha256 == pin, "Analysis changed since check")
    # Independent, fixed destination. Never enter suite.release or any post-release receipt API.
    a.out.mkdir()
    r.note(a.out / "attempt.json", purpose="R1 descriptive partial identification", pins=state.pins,
           analysis_sha256=pin, start=r.utc())
    jobs = predictions(a.new_study, state)
    failed_state(a.new_study, a.failure_log)
    result = analyze(jobs, *read_labels(a.study / "data"))
    check(r.digest(gate(a).pins) == pin, "Evidence changed during analysis")
    result.update(inputs=state.pins, analysis_sha256=pin, preflight=state.totals, costs=state.proof["jobs"])
    path = a.out / "partial.json"
    exported = r.write_new(path, r.encode(result) + b"\n")
    check(r.digest(r.read(path, exported)) == r.digest(result), "Unreadable result")
    print("partial_sha256", exported, "scenarios", result["cases"], "official_release_complete", False)


if __name__ == "__main__":
    run(arguments())
