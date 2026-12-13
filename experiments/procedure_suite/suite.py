"""R14P suite. Register, print replay commands, audit without labels, then score once."""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import redirect_stdout
from dataclasses import asdict
from hashlib import sha256
from io import StringIO
import json
import math
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
EXP = HERE.parent


def offline(event, args):
    if event in {"socket.connect", "socket.getaddrinfo", "socket.bind", "subprocess.Popen"}:
        raise RuntimeError("This coordinator runs offline. Execute replay commands separately.")


if __name__ == "__main__":
    sys.addaudithook(offline)
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
sys.path.insert(0, str(EXP / "procedure_replay"))
import replay as rp
import score as audit
import mempabench as mp
import interface as obs
from native import aggregate, digest, file_sha, write_once


def require(ok, why):
    if not ok:
        raise ValueError(why)


def distinct(seq, name):
    require(seq and len(seq) == len(set(seq)), "Missing or duplicate " + name)


def read(path, expected=None):
    def unique(items):
        require(len(items) == len(dict(items)), "Duplicate JSON key")
        return dict(items)
    raw = path.read_bytes()
    if expected is not None:
        require(sha256(raw).hexdigest() == expected, "Incorrect SHA-256 for " + path.name)
    return json.loads(raw, object_pairs_hook=unique)


def hash_ok(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def methods(pattern):
    selected = []
    for word in pattern.split(","):
        group = [a for a in obs.ARMS if (a.startswith(word[:-1]) if word.endswith("*") else a == word)]
        require(group, "No registered method matching " + word)
        selected.extend(group)
    distinct(selected, "method")
    return selected


def binaries(pairs, server):
    paths = {}
    for token in pairs:
        label, sep, file = token.partition("=")
        require(sep and re.fullmatch("[a-z][a-z0-9_]{0,31}", label) and label not in paths,
                "Expected unique lowercase model=path")
        paths[label] = Path(file).resolve(strict=True)
    require(all(p.is_file() and p.stat().st_size for p in [server, *paths.values()]),
            "Empty model or server")
    return paths, {k: file_sha(v) for k, v in paths.items()}, file_sha(server)


def protocol(actors, models, server, seeds, orders, output, profiles,
             observer="classic", reader="legacy", guide_limit=obs.MAX_GUIDE):
    """No archive access. Generate the original --freeze schema plus the exact study matrix."""
    for seq, name in ((actors, "actor"), (seeds, "seed"), (orders, "order"),
                      (list(models.values()), "model fingerprint")):
        distinct(seq, name)
    require(set(actors) <= set(mp.HASHES) and set(orders) <= set(obs.ORDERS), "Unknown actor/order")
    require(all(type(s) is int and 0 <= s < 2**31 for s in seeds), "Invalid seed")
    require(type(output) is int and 0 < output < 12288, "Invalid output limit")
    require(type(guide_limit) is int and guide_limit in obs.CAPACITIES, "Unregistered guide limit")
    require(hash_ok(server) and all(hash_ok(k) and re.fullmatch("[a-z][a-z0-9_]{0,31}", m)
                                    for m, k in models.items()), "Invalid model/server registration")
    distinct([(p["model"], p["budget"]) for p in profiles], "model/budget profile")
    require({p["model"] for p in profiles} == set(models), "Profile/model mismatch")
    # Replay computes the shared code and environment identity. Replace only the two
    # binary fingerprints, which are independently measured at freeze and command generation.
    common = rp.identity(SimpleNamespace(actor=actors[0], model=Path(__file__), server=Path(__file__),
                                         orders=orders, output=output, seed=seeds[0], budget="cap",
                                         observer=observer,reader=reader,guide_limit=guide_limit))
    common.pop("archive")
    allowed, union = [], []
    for p in profiles:
        require(set(p) == {"model", "budget", "arms"} and p["budget"] in ("cap", "native"),
                "Invalid profile")
        distinct(p["arms"], "arm")
        require(set(p["arms"]) <= set(obs.ARMS), "Unknown arm")
        union.extend(a for a in p["arms"] if a not in union)
        for seed in seeds:
            allowed.append(dict(common, server=server, model=models[p["model"]], cap=p["budget"], seed=seed))
    files = [Path(__file__), Path(audit.__file__), EXP/"procedure_replay/first_message.py",
             EXP/"procedure/verify_source.py", EXP/"procedure_b5/__init__.py"]
    return dict(format="R14P-3", guide_limit=guide_limit, observer=observer, reader=reader, actors=actors, archives={a: mp.HASHES[a] for a in actors},
                models=models, server=server, seeds=seeds, orders=orders, output=output,
                profiles=profiles, allowed=allowed, arms=union,
                controls={p.relative_to(EXP).as_posix(): file_sha(p) for p in files})


def verified_plan(path, sha):
    plan = read(path, sha)
    expected = protocol(*(plan[k] for k in ("actors", "models", "server", "seeds", "orders",
                                            "output", "profiles", "observer", "reader", "guide_limit")))
    require(digest(plan) == digest(expected), "Registered source, environment or plan mismatch")
    return plan


def jobs(plan):
    for actor in plan["actors"]:
        for profile in plan["profiles"]:
            model, budget = profile["model"], profile["budget"]
            for seed in plan["seeds"]:
                key = f"{actor}--{model}--{budget}--s{seed}"
                fixed = next(x for x in plan["allowed"] if x["seed"] == seed and x["cap"] == budget
                             and x["model"] == plan["models"][model])
                yield SimpleNamespace(key=key, actor=actor, model=model, arms=profile["arms"],
                                      ident=dict(fixed, archive=plan["archives"][actor]))


def powershell(words):
    def quote(word):
        text = str(word)
        require(not any(c in text for c in "\n\r\0‘’‚‛"), "Unsafe PowerShell argument")
        return "'" + text.replace("'", "''") + "'"
    return "& " + " ".join(map(quote, words)) + "\nif ($LASTEXITCODE -ne 0) { throw 'Replay failed' }"


def commands(plan, args):
    paths, models, server = binaries(args.model, args.server)
    require(models == plan["models"] and server == plan["server"], "Wrong binary hashes")
    all_jobs = list(jobs(plan))
    indices = args.jobs or list(range(1, len(all_jobs) + 1))
    distinct(indices, "job")
    lines = []
    for i in indices:
        require(1 <= i <= len(all_jobs), "Job number out of range")
        job = all_jobs[i - 1]
        arms = methods(args.select) if args.select else job.arms
        require(set(arms) <= set(job.arms), "Method outside this job's registered scope")
        cmd = [sys.executable, "-I", "-B", "-X", "utf8", Path(rp.__file__), "--freeze", args.plan.resolve(),
               "--root", args.root.resolve(), "--out", args.runs.resolve()/job.key, "--actor", job.actor,
               "--server", args.server.resolve(), "--model", paths[job.model], "--seed", job.ident["seed"],
               "--output", plan["output"], "--budget", job.ident["cap"], "--orders", *plan["orders"],
               "--observer", plan["observer"], "--reader", plan["reader"],
               "--guide-limit", str(plan["guide_limit"]), "--arms", *arms]
        if job.actor != "user_a":
            cmd.append("--release")
        if args.resume:
            cmd.append("--resume")
        lines.append(f"# {i} {job.key}\n" + powershell(cmd))
    return "\n".join(lines)


def inventory(folder):
    require(folder.is_dir() and not folder.is_symlink() and not folder.is_junction(), "Missing or linked run")
    files = {}
    for p in folder.rglob("*"):
        require(not (p.is_symlink() or p.is_junction()), "Linked checkpoint")
        if not p.is_dir():
            require(p.is_file() and p.suffix == ".json", "Unfinished or unaccounted file")
            files[p.relative_to(folder).as_posix()] = file_sha(p)
    return files


def feature_only(root, actor):
    original = mp._records

    def features(path, selected, pattern):
        require(selected == actor and pattern is mp._FEATURES, "Forbidden archive access")
        return original(path, selected, pattern)

    def blocked(*args, **kwargs):
        raise AssertionError("The label interface is disabled during preflight")

    with patch.object(mp, "_records", features), patch.object(mp, "_answer_index", blocked), \
            patch.object(mp, "score", blocked):
        raw, probes = mp.load(root, actor=actor)
    require(len(probes) == len(mp.PROBE_IDS) and len(raw) > 0, "Trajectory length mismatch")
    return raw, probes


def feature_identity(raw, probes):
    rendered = [obs.render(obs.compact(s)) for s in raw]
    return dict(visible=digest(rendered),
                probe_sha=digest([asdict(q) for q in probes]), sessions=len(raw),
                messages=sum(len(s.messages) for s in raw), original_chars=sum(len(obs.render(s)) for s in raw),
                view_chars=sum(map(len, rendered)))


def costs(calls):
    result = audit.totals(calls)
    return {k: result[k] for k in ("attempts", "http_200", "complete_usage", "prompt", "output")} | {
        "unknown_usage": len(calls) - result["complete_usage"],
        "milliseconds": round(sum(x.get("ms", 0) for x in calls), 3)}


def add(rows):
    rows = list(rows)
    return {k: round(sum(r[k] for r in rows), 9) for k in costs([])}


def account(folder, job, raw, probes, files):
    """Reconcile every physical checkpoint and every logical read, including failed calls."""
    paths, owners, ledgers = {}, defaultdict(set), {}
    used = {"config.json"}

    def data(name):
        require(name in files, "Missing checkpoint " + name)
        used.add(name)
        return read(folder/name, files[name])

    def charge(name, stage, arm):
        owners[name].add(arm)
        if name in paths:
            return paths[name]
        r = paths[name] = data(name)
        require(r["stage"] == stage and hash_ok(r["key"]), "Invalid stage or key")
        if r["error"] is not None:
            require(r["value"] is None and isinstance(r["error"], str) and r["error"], "Inconsistent failure")
        if stage != "edit":
            require(r["cap"] == 1 and len(r["http"]) <= 1, "Exceeded single-call allowance")
        limit = {"read": job.ident["read_limit"], "extract": 256, "edit": job.ident["output"]}[stage]
        for c in r["http"]:
            require(c["stage"] == stage and hash_ok(c["body"]) and hash_ok(c["prompt_digest"]),
                    "Transport identity mismatch")
            for k in ("input", "output"):
                require(c.get(k) is None or (type(c[k]) is int and c[k] >= 0), "Invalid token count")
            require(c.get("output_limit")==limit, "Transport limit differs from registration")
            require((c.get("output") or 0) <= limit, "Output token limit exceeded")
            require(math.isfinite(c.get("ms", 0)) and c.get("ms", 0) >= 0, "Invalid latency")
        return r

    def collect(rows, recorded):
        calls = [c for event in rows for c in event["http"]]
        require(digest(aggregate(calls)) == digest(recorded), "Reported usage differs from ledger")
        return costs(calls)

    for arm in job.arms:
        pred = data(arm + "/predictions.json")
        require(pred["arm"] == arm and set(pred["outcomes"]) == set(job.ident["orders"]), "Wrong arm/order")
        inputs, read_slots = [], []
        if obs.needs_readings(arm):
            inputs = [charge(f"signals/{i:03}.json", "extract", arm) for i in range(len(raw))]
            require(data("verified.json")["usage"] == pred["shared_extraction"], "Shared extraction drift")
        edits = [charge(f"{arm}/edits/{e['after']:03}.json", "edit", arm) for e in pred["updates"]]
        extraction = collect(inputs, pred["shared_extraction"])
        editor = collect(edits, pred["editor"])
        if job.ident["cap"] == "cap":
            require(editor["attempts"] <= len(raw), "Per-arm editing budget exceeded")
        reads, failed = {}, {}
        for order, trial in pred["outcomes"].items():
            traces, problems = [], []
            for i, (q, answer) in enumerate(zip(probes, trial["choices"], strict=True)):
                key = answer["key"]
                require(hash_ok(key), "Invalid read key")
                row = charge(f"reads/{key}.json", "read", arm)
                traces.append(row)
                read_slots.append(row)
                if row["error"]:
                    problems.append([i, row["error"]])
                    require(answer["choice"] is None and answer["domain"] is None, "Failed read supplied a choice")
                else:
                    obs.decode(json.dumps(row["value"]), obs.choose_schema(q))
            require(problems == trial["failures"], "Read failure ledger differs")
            reads[order], failed[order] = collect(traces, trial["reader"]), len(problems)
        ledgers[arm] = dict(extraction=extraction, editor=editor, readers=reads, failed_reads=failed,
                            slots_without_http=sum(not e["http"] for e in inputs + edits + read_slots),
                            editor_cap=len(raw) if job.ident["cap"] == "cap" else None,
                            failed_extractions=sum(bool(r["error"]) for r in inputs),
                            failed_edits=sum(bool(e["failure"]) for e in pred["updates"]),
                            logical=add([extraction, editor, *reads.values()]))
    require(used == set(files), "Orphaned or unregistered checkpoint")
    for arm, row in ledgers.items():
        # A physical call is split once across its distinct consuming methods.
        row["amortized"] = add({k: v / len(users) for k, v in costs(paths[name]["http"]).items()}
                               for name, users in owners.items() if arm in users)
    physical = costs([c for r in paths.values() for c in r["http"]])
    allocated = add(r["amortized"] for r in ledgers.values())
    require(all(math.isclose(v, allocated[k], abs_tol=1e-6) for k, v in physical.items()),
            "Amortized costs do not sum to physical costs")
    return dict(arms=ledgers, physical=physical, logical=add(r["logical"] for r in ledgers.values()),
                slots_per_order=len(probes), sessions=len(raw))


def same_runs(runs, snapshots):
    require({p.name for p in runs.iterdir()} == set(snapshots)
            and all(digest(inventory(runs/k)) == s for k, s in snapshots.items()),
            "Run changed during validation or scoring")


def preflight(plan, root, runs, plan_sha):
    sequence = list(jobs(plan))
    require({p.name for p in runs.iterdir()} == {j.key for j in sequence}, "Missing or additional job")
    # Validate every expected directory before opening even the first feature archive.
    snapshots, initial = {}, {}
    for j in sequence:
        files = inventory(runs/j.key)
        require({"config.json", *(a + "/predictions.json" for a in j.arms)} <= set(files),
                "Incomplete job " + j.key)
        initial[j.key] = files
        snapshots[j.key] = digest(files)
    ledger, cache, identities = {}, {}, {}
    for j in sequence:
        folder = runs/j.key
        if j.actor not in cache:
            cache[j.actor] = feature_only(root, j.actor)
            identities[j.actor] = feature_identity(*cache[j.actor])
        raw, probes = cache[j.actor]
        files = initial[j.key]
        expected = dict(j.ident, **identities[j.actor])
        require(digest(read(folder/"config.json", files["config.json"])) == digest(expected),
                "Wrong run configuration " + j.key)
        record = account(folder, j, raw, probes, files)
        # The original scorer replays all schedules and actual first wire messages.
        # Give it only preloaded features and a stub that cannot resolve any label.
        safe = SimpleNamespace(HASHES=mp.HASHES, REVISION=mp.REVISION, Probe=mp.Probe,
                               load=lambda path, actor: cache[actor], score=lambda *a, **k: None)
        with patch.object(audit, "mp", safe):
            report = audit.score(folder, root, j.actor, j.arms)
        actual = report["distinct_http_for_selected"]
        require(all(actual[k] == record["physical"][k] for k in ("attempts", "http_200", "complete_usage",
                                                                  "prompt", "output")),
                "Physical calls differ from the scorer")
        ledger[j.key] = dict(record, files_sha256=snapshots[j.key])
    same_runs(runs, snapshots)
    return dict(plan_sha256=plan_sha, jobs=ledger, physical=add(x["physical"] for x in ledger.values()),
                logical=add(x["logical"] for x in ledger.values()))


def validate_joint(row):
    trials = row["outcomes"]
    if set(trials) != {"forward", "reverse"}:
        require("both_orders" not in row, "Two orders required for intersection")
        return
    counts = row.get("both_orders", {})
    require(set(counts) == {"psa", "pre", "cs", "pet"}, "Missing paired endpoints")
    for key, (both, n) in counts.items():
        (left, nl), (right, nr) = [trials[o]["metrics"]["counts"][key] for o in ("forward", "reverse")]
        require(type(both) is int and type(n) is int and nl == nr == n and
                max(0, left + right - n) <= both <= min(left, right) <= n,
                "Invalid joint numerator or denominator")
    same = sum(a == b and a >= 0 for a, b in zip(
        trials["forward"]["choices"], trials["reverse"]["choices"], strict=True))
    require(counts["pre"][0] + counts["psa"][0] <= same, "Joint hits exceed valid agreements")


def release(args, plan):
    require(args.release, "Explicit --release is required")
    proof = read(args.proof, args.proof_sha256)
    current = preflight(plan, args.root, args.runs, args.sha256)
    require(digest(current) == digest(proof), "Checkpoints changed since the frozen audit")
    require(digest(verified_plan(args.plan, args.sha256)) == digest(plan)
            and file_sha(args.proof) == args.proof_sha256, "Registration changed during validation")
    require(not args.out.exists() and not args.out.with_suffix(".writing").exists(), "Use a new release file")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    marker = args.proof.with_name(args.proof.name + ".pending")
    claim = args.proof.with_name(args.proof_sha256 + ".started")
    receipt = args.proof.with_name(args.proof_sha256 + ".released.json")
    if receipt.exists() or marker.exists():
        raise FileExistsError("A scoring attempt exists for this proof")
    # One exclusive, durable attempt per proof digest in the registered
    # study directory. A change of output path must not rescore the matrix.
    with claim.open("x", encoding="utf8") as started:
        started.write(args.sha256)
    with marker.open("x", encoding="utf8") as started:
        started.write(args.proof_sha256)
    reports, context_pairs = {}, {}
    # Re-enter score.py's own CLI in this process. No subprocess, no partial stdout.
    with TemporaryDirectory(dir=args.out.parent, prefix=".suite-") as staging:
        for j in jobs(plan):
            out = Path(staging)/(j.key + ".json")
            cmd = [audit.__file__, "--root", str(args.root), "--actor", j.actor, "--release",
                   "--run", str(args.runs/j.key), "--out", str(out), "--arms", *j.arms]
            with patch.object(sys, "argv", cmd), redirect_stdout(StringIO()):
                audit.main()
            result = read(out)
            require(result["run"] == read(args.runs/j.key/"config.json") and
                    result["scorer_sha256"] == sha256(Path(audit.__file__).read_bytes().replace(
                        b"\r\n", b"\n")).hexdigest(), "Scorer version or reported run changed")
            require(set(result["algorithms"]) == set(j.arms), "Incomplete score export")
            for arm, row in result["algorithms"].items():
                require(set(row["outcomes"]) == set(plan["orders"]), "Missing score order")
                for order, trial in row["outcomes"].items():
                    m = trial["metrics"]
                    counts = m["counts"]
                    failed = proof["jobs"][j.key]["arms"][arm]["failed_reads"][order]
                    n = counts["cs"][1]
                    require(type(n) is int and 0 <= n <= len(mp.SETTINGS)
                            and context_pairs.setdefault(j.actor, n) == n, "Context pair count changed")
                    require(m["invalid"] == failed and counts["pre"][1] == len(mp.PRE)
                            and counts["pet"][1] == len(mp.PRE) and counts["psa"][1] == len(mp.FINAL),
                            "Failed reads or probe denominators changed")
                validate_joint(row)
            reports[j.key] = result
    same_runs(args.runs, {k:v["files_sha256"] for k, v in proof["jobs"].items()})
    write_once(args.out, dict(plan_sha256=args.sha256, proof_sha256=args.proof_sha256, reports=reports))
    write_once(receipt, dict(plan_sha256=args.sha256, proof_sha256=args.proof_sha256,
                             report_sha256=file_sha(args.out)))
    marker.unlink()


def arguments():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    for mode in ("freeze", "commands", "check", "release"):
        p = sub.add_parser(mode)
        p.add_argument("--plan", required=True, type=Path)
        if mode in ("freeze", "commands"):
            p.add_argument("--server", required=True, type=Path)
            p.add_argument("--model", required=True, action="append", metavar="ID=PATH")
        if mode == "freeze":
            p.add_argument("--actors", nargs="+", choices=tuple(mp.HASHES), required=True)
            p.add_argument("--profile", required=True, action="append", metavar="ID:BUDGET:ARMS")
            p.add_argument("--seeds", type=int, nargs="+", default=[1729])
            p.add_argument("--orders", nargs="+", choices=obs.ORDERS, default=list(obs.ORDERS))
            p.add_argument("--output", type=int, default=512)
            p.add_argument("--guide-limit", type=int, choices=obs.CAPACITIES,default=obs.MAX_GUIDE)
            p.add_argument("--observer", choices=rp.focused.OBSERVERS, default="classic")
            p.add_argument("--reader", choices=tuple(rp.focused.READERS), default="legacy")
            continue
        p.add_argument("--sha256", type=str.lower, required=True, help="Previously recorded SHA-256 of the plan file")
        p.add_argument("--runs", required=True, type=Path)
        p.add_argument("--root", required=True, type=Path)
        if mode != "release":
            p.add_argument("--allow-reserved", action="store_true")
        if mode == "commands":
            p.add_argument("--jobs", nargs="+", type=int)
            p.add_argument("--select", help="Comma-separated methods or prefixes ending in *")
            p.add_argument("--resume", action="store_true")
        else:
            p.add_argument("--proof", required=True, type=Path)
        if mode == "release":
            p.add_argument("--proof-sha256", type=str.lower, required=True)
            p.add_argument("--release", action="store_true", required=True)
            p.add_argument("--out", required=True, type=Path)
    return cli.parse_args()


def main():
    args = arguments()
    if args.action == "freeze":
        _, models, server = binaries(args.model, args.server)
        profiles = []
        for token in args.profile:
            label, budget, pattern = token.split(":", 2)
            profiles.append(dict(model=label, budget=budget, arms=methods(pattern)))
        plan = protocol(args.actors, models, server, args.seeds, args.orders, args.output, profiles,
                        args.observer, args.reader, args.guide_limit)
        write_once(args.plan, plan)
        print("plan", file_sha(args.plan), "jobs", sum(1 for _ in jobs(plan)))
        return
    plan = verified_plan(args.plan, args.sha256)
    if args.action != "release" and set(plan["actors"]) != {"user_a"}:
        require(args.allow_reserved, "Explicit --allow-reserved is required for reserved features")
    root, runs = args.root.resolve(), args.runs.resolve()
    require(not any(p.is_relative_to(obs.ROOT) for p in (root, runs)) and not root.is_relative_to(runs)
            and not runs.is_relative_to(root), "Use distinct external data and run directories")
    for name in ("plan", "proof", "out"):
        if hasattr(args, name):
            child = getattr(args, name).resolve()
            require(not child.is_relative_to(root) and not child.is_relative_to(runs),
                    "Keep coordinator files outside data and run directories")
    if args.action == "commands":
        print(commands(plan, args))
    elif args.action == "check":
        proof = preflight(plan, root, runs, args.sha256)
        write_once(args.proof, proof)
        print("proof", file_sha(args.proof), "physical", proof["physical"], "logical", proof["logical"])
    elif args.action == "release":
        release(args, plan)
        print("complete", file_sha(args.out))


if __name__ == "__main__":
    main()
