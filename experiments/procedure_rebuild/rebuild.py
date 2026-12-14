"""One prespecified R14P-3 reconstruction. This launcher has no scoring action.

Source runs and logs are read-only. Model subprocesses are reachable only via
--execute with a pinned manifest. The source data directory is never copied.
"""
from __future__ import annotations

from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace


HERE = Path(__file__).resolve()
REPO = HERE.parents[2]
PLAN = "301a60eaed5b28ca376ead892ec6645bfa2202c82a3c2bd6ec0b451c0736a655"
LAUNCHER = "1f101e283b98ca3bb0694d14b79efe107dd957773177110c41e4de5a212489f5"
PENDING = "gradient7/edits/042.pending"
PLAN_NOTE = REPO / "research/PRE_RELEASE_R14_REBUILD.md"
MANIFEST = "rebuild.prepare.json"
COMMANDS = "rebuild.commands.txt"
START = "rebuild.started"
FINISH = "rebuild.finished.json"
FORMAT = "R14P-3-rebuild-1"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def utc():
    return datetime.now(timezone.utc).isoformat()


def timepoint(value):
    point = datetime.fromisoformat(value)
    require(point.utcoffset() is not None, "Timestamp lacks timezone")
    return point


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf8")


def digest(obj):
    return sha256(encode(obj)).hexdigest()


def direct(path, directory=False):
    require(not path.is_symlink() and not path.is_junction(), "Linked path " + path.name)
    require(path.is_dir() if directory else path.is_file() and path.stat().st_nlink == 1,
            "Missing, non-regular or hard-linked path " + path.name)
    return path


def fingerprint(path):
    with direct(path).open("rb") as handle:
        return sha256_stream(handle)


def sha256_stream(handle):
    h = sha256()
    for block in iter(lambda: handle.read(1 << 20), b""):
        h.update(block)
    return h.hexdigest()


def read(path, pin=None):
    def unique(pairs):
        require(len(pairs) == len(dict(pairs)), "Duplicate JSON field")
        return dict(pairs)

    raw = direct(path).read_bytes()
    require(pin is None or sha256(raw).hexdigest() == pin, "Receipt hash mismatch " + path.name)
    return json.loads(raw, object_pairs_hook=unique)


def write_new(path, data):
    with path.open("xb") as out:
        out.write(data)
        out.flush()
        os.fsync(out.fileno())
    result = sha256(data).hexdigest()
    require(fingerprint(path) == result, "Written file differs")
    return result


def note(path, **fields):
    return write_new(path, encode(fields) + b"\n")


def inventory(root):
    """Hash opaque bytes and directory names, including empty directories."""
    dirs, files = [], {}

    def visit(folder):
        for item in direct(folder, True).iterdir():
            key = item.relative_to(root).as_posix()
            if item.is_dir():
                dirs.append(key)
                visit(item)
            else:
                files[key] = fingerprint(item)

    visit(root)
    return dict(directories=sorted(dirs), files=files, files_sha256=digest(files))


def job_inventory(root, job, interrupted=False):
    record = inventory(root)
    files = record["files"]
    required = job.arms[:31] if interrupted else job.arms
    expected = {a + "/predictions.json" for a in required}
    require("config.json" in files and {s for s in files if s.endswith("/predictions.json")} == expected,
            "Wrong prediction inventory " + job.key)
    unfinished = {s for s in files if not s.endswith(".json")}
    require(unfinished == ({PENDING} if interrupted else set()), "Unexpected unfinished file " + job.key)
    if interrupted:
        require(job.arms[31:] == ["gradient7", "metaprompt7", "metaprompt_one7", "metaprompt_two7"]
                and re.fullmatch(rb"[0-9a-f]{64}", direct(root / PENDING).read_bytes()),
                "Wrong interruption marker")
        for name in files:
            if name.startswith("gradient7/") and name != PENDING:
                match = re.fullmatch(r"gradient7/edits/(\d{3})\.json", name)
                require(match and int(match[1]) < 42, "Unreported gradient result")
            require(name.split("/")[0] not in job.arms[32:], "Later source arm exists")
    return record


def runs(root, jobs, interrupted=False):
    folder = direct(root / "runs", True)
    require({p.name for p in folder.iterdir()} == {j.key for j in jobs}, "Unexpected run set")
    return {job.key: job_inventory(folder / job.key, job, interrupted and i == 10)
            for i, job in enumerate(jobs)}


def source_inventory(base, jobs, command_sha):
    """No archive access. Parse just the launcher metadata, hash log and run bytes."""
    require(len(jobs) == 12 and jobs[10].key == "user_d--smp--cap--s1729"
            and jobs[11].key == "user_d--smp--native--s1729", "Wrong study layout")
    logs = direct(base / "logs", True)
    ledger = inventory(logs)
    files = ledger["files"]

    def event(name):
        require(name in files, "Missing launch record " + name)
        return read(logs / name, files[name])

    opened = event("matrix.started")
    require(opened["jobs"] == [j.key for j in jobs] and opened["plan"] == PLAN
            and opened["launcher"] == LAUNCHER and opened["commands"] == command_sha,
            "Source launcher or command mismatch")
    require("matrix.finished" not in files and not any(p.startswith(jobs[11].key + ".") for p in files),
            "Unexpected old completion or job 12")
    last = timepoint(opened["start"])
    timeline = []
    for i, job in enumerate(jobs[:11]):
        opened = event(job.key + ".started")
        begin = timepoint(opened["start"])
        require(opened["plan"] == PLAN and begin >= last, "Source order or plan mismatch")
        log = files.get(job.key + ".log")
        require(log is not None, "Missing original log")
        closed = None
        last = begin
        if i < 10 or job.key + ".exit" in files:
            closed = event(job.key + ".exit")
            last = timepoint(closed["end"])
            require(last >= begin and closed["log"] == log and type(closed["code"]) is int
                    and (closed["code"] == 0) == (i < 10), "Source exit, log or time mismatch")
        timeline.append(dict(job=job.key, start=opened["start"], exit=closed, log_sha256=log))
    return dict(logs=ledger, timeline=timeline, jobs=runs(base, jobs[:11], interrupted=True),
                original_complete=False, unresolved=dict(job=jobs[10].key, path=PENDING,
                http_attempts=None, prompt_tokens=None, generated_tokens=None, latency_ms=None))


def parse_matrix(text, jobs, numbers):
    """Read only canonical, quoted literal arguments emitted by the pinned suite."""
    lines = text.splitlines()
    require(len(lines) == 3 * len(numbers), "Wrong command count")
    commands = {}
    for i, n in enumerate(numbers):
        title, line, stop = lines[i * 3:i * 3 + 3]
        words = re.findall(r"'((?:''|[^'])*)'", line)
        require(title == f"# {n} {jobs[n-1].key}" and words
                and "& " + " ".join("'" + x + "'" for x in words) == line
                and stop == "if ($LASTEXITCODE -ne 0) { throw 'Replay failed' }", "Nonliteral command")
        commands[n] = [x.replace("''", "'") for x in words]
    return commands


def command_pair(suite, args, plan, jobs):
    original = SimpleNamespace(plan=args.plan, root=args.study / "data", runs=args.study / "runs",
                               server=args.server, model=args.model, jobs=None, select=None, resume=False)
    old = suite.commands(plan, original)
    archived = direct(args.commands).read_bytes()
    require(archived.decode("utf-8-sig").splitlines() == old.splitlines(), "Original command archive changed")
    fresh = SimpleNamespace(**vars(original))
    fresh.jobs, fresh.runs = [11, 12], args.new_study / "runs"
    new = suite.commands(plan, fresh)
    before = parse_matrix(old, jobs, range(1, 13))
    after = parse_matrix(new, jobs, [11, 12])
    for n, command in after.items():
        job = jobs[n-1]
        expected = list(before[n])
        require(expected[:6] == [sys.executable, "-I", "-B", "-X", "utf8", str(Path(suite.rp.__file__))]
                and expected.count("--out") == 1 and expected.count("--release") == 1
                and "--resume" not in expected and expected[expected.index("--arms")+1:-1] == job.arms,
                "Original replay mismatch")
        index = expected.index("--out") + 1
        require(expected[index] == str(original.runs / job.key), "Wrong original output")
        expected[index] = str(fresh.runs / job.key)
        require(command == expected, "Command change beyond --out")
    return SimpleNamespace(original_sha=sha256(old.encode()).hexdigest(),
                           archived_sha=sha256(archived).hexdigest(), new_text=(new + "\n").encode(),
                           commands=after)


def context(args, jobs, pair):
    source = source_inventory(args.study, jobs, pair.original_sha)
    source_sha = digest(source)
    require(args.source_sha256 is None or args.source_sha256 == source_sha, "Original snapshot changed")
    manifest = dict(format=FORMAT, plan=PLAN, launcher=fingerprint(HERE), registration=fingerprint(PLAN_NOTE),
                    source_path=str(args.study), new_path=str(args.new_study),
                    plan_path=str(args.plan), suite_path=str(args.suite), interpreter=sys.executable,
                    source_sha256=source_sha, source=source,
                    original_commands=pair.original_sha, archived_commands=pair.archived_sha,
                    new_commands=sha256(pair.new_text).hexdigest(),
                    copied=[j.key for j in jobs[:10]], fresh=[j.key for j in jobs[10:]])
    return SimpleNamespace(args=args, src=args.study, dst=args.new_study, jobs=jobs, pair=pair,
                           manifest=manifest, logs=args.new_study / "logs")


def copied(ctx, actual):
    for key in ctx.manifest["copied"]:
        require(actual[key] == ctx.manifest["source"]["jobs"][key], "Copied job changed " + key)


def recheck(ctx):
    require(source_inventory(ctx.src, ctx.jobs, ctx.pair.original_sha) == ctx.manifest["source"],
            "Original attempt changed")
    require(fingerprint(ctx.args.plan) == PLAN and fingerprint(HERE) == ctx.manifest["launcher"]
            and fingerprint(PLAN_NOTE) == ctx.manifest["registration"]
            and fingerprint(ctx.args.commands) == ctx.pair.archived_sha, "Pinned input changed")


def prepare(ctx):
    """Exclusive creation. An interrupted copy remains an unprepared directory."""
    ctx.dst.mkdir()
    (ctx.dst / "runs").mkdir()
    ctx.logs.mkdir()
    for key in ctx.manifest["copied"]:
        record = ctx.manifest["source"]["jobs"][key]
        old, new = ctx.src / "runs" / key, ctx.dst / "runs" / key
        new.mkdir()
        for folder in record["directories"]:
            (new / folder).mkdir()
        for name in record["files"]:
            with direct(old / name).open("rb") as source, (new / name).open("xb") as output:
                shutil.copyfileobj(source, output, length=1 << 20)
    copied(ctx, runs(ctx.dst, ctx.jobs[:10]))
    recheck(ctx)
    write_new(ctx.dst / COMMANDS, ctx.pair.new_text)
    return note(ctx.dst / MANIFEST, **ctx.manifest)


def verify_prepared(ctx, before):
    require(direct(ctx.dst, True).resolve() == ctx.dst and direct(ctx.logs, True).resolve() == ctx.logs
            and not os.path.lexists(ctx.dst / "data"), "Invalid destination or unexpected data copy")
    sha = ctx.args.manifest_sha256
    require(sha and read(ctx.dst / MANIFEST, sha) == ctx.manifest
            and fingerprint(ctx.dst / COMMANDS) == ctx.manifest["new_commands"], "Prepared state changed")
    if before:
        require(not any(ctx.logs.iterdir()), "Rebuild already started or unrecognized logs")
        copied(ctx, runs(ctx.dst, ctx.jobs[:10]))


def run_child(command, log):
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(
        ("OPENAI_", "LANGSMITH_", "LANGCHAIN_", "ANTHROPIC_", "AZURE_OPENAI_"))}
    env.update(LANGSMITH_TRACING="false", LANGCHAIN_TRACING_V2="false", NO_PROXY="localhost,127.0.0.1,::1")
    return subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, shell=False,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), check=False).returncode


def completion(ctx, end):
    """Check 10 copied and two fresh jobs and the new two-job timeline."""
    actual = runs(ctx.dst, ctx.jobs)
    copied(ctx, actual)
    ledger = inventory(ctx.logs)
    expected = {START} | {key + ext for key in ctx.manifest["fresh"] for ext in (".started", ".exit", ".log")}
    require(set(ledger["files"]) == expected and not ledger["directories"], "Incomplete or extra rebuild logs")
    start = read(ctx.logs / START, ledger["files"][START])
    last = timepoint(start["start"])
    old = ctx.manifest["source"]["timeline"][-1]
    old_end = old["exit"]["end"] if old["exit"] else old["start"]
    require(start["manifest"] == ctx.args.manifest_sha256 and start["fresh"] == ctx.manifest["fresh"]
            and timepoint(old_end) <= last, "Rebuild does not follow source records")
    for n in (11, 12):
        key = ctx.jobs[n-1].key
        begin = read(ctx.logs / (key + ".started"), ledger["files"][key + ".started"])
        close = read(ctx.logs / (key + ".exit"), ledger["files"][key + ".exit"])
        require(begin["job"] == close["job"] == key and begin["manifest"] == ctx.args.manifest_sha256
                and begin["argv_sha256"] == digest(ctx.pair.commands[n])
                and type(close["code"]) is int and close["code"] == 0
                and close["log"] == ledger["files"][key + ".log"]
                and last <= timepoint(begin["start"]) <= timepoint(close["end"]),
                "Invalid reconstruction timeline or receipt")
        last = timepoint(close["end"])
    require(last <= timepoint(end), "Early completion")
    return dict(format=FORMAT, plan=PLAN, end=end, manifest=ctx.args.manifest_sha256, logs=ledger,
                runs=actual, original_complete=False, fresh=ctx.manifest["fresh"])


def execute(ctx, runner=run_child):
    verify_prepared(ctx, before=True)
    require(not os.path.lexists(ctx.dst / FINISH), "Completion exists")
    note(ctx.logs / START, start=utc(), manifest=ctx.args.manifest_sha256, fresh=ctx.manifest["fresh"])
    for n in (11, 12):
        key, command = ctx.jobs[n-1].key, ctx.pair.commands[n]
        folder = ctx.dst / "runs" / key
        require(not os.path.lexists(folder) and fingerprint(ctx.args.plan) == PLAN, "Existing job or wrong plan")
        note(ctx.logs / (key + ".started"), job=key, start=utc(), manifest=ctx.args.manifest_sha256,
             argv_sha256=digest(command))
        logfile = ctx.logs / (key + ".log")
        print("starting", n, key, flush=True)
        with logfile.open("xb") as log:
            code = runner(command, log)
        note(ctx.logs / (key + ".exit"), job=key, end=utc(), code=code, log=fingerprint(logfile))
        require(code == 0, "Replay failed, retain entire reconstruction " + key)
        job_inventory(folder, ctx.jobs[n-1])
    recheck(ctx)
    verify_prepared(ctx, before=False)
    return note(ctx.dst / FINISH, **completion(ctx, utc()))


def verify(ctx):
    verify_prepared(ctx, before=False)
    result = read(ctx.dst / FINISH, ctx.args.finish_sha256)
    require(result == completion(ctx, result["end"]), "Completion receipt mismatch")
    if ctx.args.proof:
        proof = read(ctx.args.proof, ctx.args.proof_sha256)
        require(proof["plan_sha256"] == PLAN and set(proof["jobs"]) == set(result["runs"])
                and all(proof["jobs"][key]["files_sha256"] == item["files_sha256"]
                        for key, item in result["runs"].items()), "Proof does not bind these files")
    return result


def arguments():
    cli = ArgumentParser(description=__doc__, allow_abbrev=False)
    for option in ("suite", "plan", "server", "study", "new-study", "commands"):
        cli.add_argument("--" + option, type=Path, required=True)
    cli.add_argument("--sha256", required=True, type=str.lower)
    cli.add_argument("--model", action="append", required=True)
    cli.add_argument("--allow-reserved", required=True, action="store_true")
    mode = cli.add_mutually_exclusive_group(required=True)
    for name in ("inventory", "prepare", "execute", "verify"):
        mode.add_argument("--" + name, action="store_true")
    cli.add_argument("--source-sha256", type=str.lower)
    cli.add_argument("--manifest-sha256", type=str.lower)
    cli.add_argument("--finish-sha256", type=str.lower)
    cli.add_argument("--proof", type=Path)
    cli.add_argument("--proof-sha256", type=str.lower)
    args = cli.parse_args()
    require(args.sha256 == PLAN, "Wrong plan pin")
    require(bool(args.manifest_sha256) == (args.execute or args.verify)
            and bool(args.finish_sha256) == args.verify, "Wrong phase or missing registered pins")
    require(bool(args.proof) == bool(args.proof_sha256) and (args.verify or not args.proof),
            "Provide both proof and its prior digest only in verify mode")
    return args


def path_checks(args):
    for name in ("plan", "commands", "suite"):
        setattr(args, name, direct(getattr(args, name)).resolve(strict=True))
    args.study = direct(args.study, True).resolve(strict=True)
    direct(args.study / "data", True)
    require(not args.new_study.is_symlink() and not args.new_study.is_junction(), "Linked new study")
    args.new_study = args.new_study.resolve()
    old, new = args.study, args.new_study
    require(not (old.is_relative_to(new) or new.is_relative_to(old))
            and not any(p.is_relative_to(REPO) or p.is_relative_to(args.suite.parents[2])
                        for p in (old, new)), "Keep two independent external roots")
    require(not any(p.is_relative_to(base) for p in (args.plan, args.commands, args.suite)
                    for base in (old / "runs", old / "data", new)), "Invalid inputs inside runs or archives")
    require(args.suite.name == "suite.py" and args.suite.parent.name == "procedure_suite",
            "Use the archived coordinator")
    if args.proof:
        require(args.proof.resolve().parent == new, "Keep proof directly under the new study directory")


def coordinator(args):
    registered = read(args.plan, PLAN)
    require(sys.version.split()[0] == registered["allowed"][0]["python"]
            and sys.flags.isolated and sys.dont_write_bytecode, "Use pinned Python with -I -B")
    require(fingerprint(args.suite) == registered["controls"]["procedure_suite/suite.py"],
            "Use the original LF coordinator snapshot")
    sys.path.insert(0, str(args.suite.parent))
    import suite
    require(Path(suite.__file__).resolve() == args.suite
            and Path(suite.rp.__file__).resolve() == args.suite.parents[1] / "procedure_replay/replay.py",
            "Unexpected coordinator import")
    plan = suite.verified_plan(args.plan, PLAN)
    jobs = list(suite.jobs(plan))
    return jobs, command_pair(suite, args, plan, jobs)


def main():
    args = arguments()
    path_checks(args)
    jobs, pair = coordinator(args)
    ctx = context(args, jobs, pair)
    print("source_sha256", ctx.manifest["source_sha256"], "unresolved_windows", 1, flush=True)
    if args.prepare:
        print("manifest_sha256", prepare(ctx), "copied", 10, "fresh_jobs", 2)
    elif args.execute:
        print("finish_sha256", execute(ctx), "scored", False)
    elif args.verify:
        verify(ctx)
        print("verified", 12, "original_complete", False, "proof_bound", bool(args.proof))
    else:
        print("inventory_only", 11, "original_complete", False)


if __name__ == "__main__":
    main()
