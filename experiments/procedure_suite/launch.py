"""Execute an already verified R14P-3 command matrix serially without a shell.

This convenience wrapper does not open a corpus or score a prediction. The
registered suite, installed interpreter, model and server remain the authority.
It refuses to resume a partial job on its own. Keep the start/done logs.
"""
from __future__ import annotations
from argparse import ArgumentParser
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def argv(line):
    # Strict inverse of suite.powershell for the command line. No eval, shell,
    # expansions, redirections or copied command from a third party.
    tokens = re.findall(r"'((?:''|[^'])*)'", line)
    require(tokens and "& " + " ".join("'" + x + "'" for x in tokens) == line, "Nonliteral command")
    return [x.replace("''", "'") for x in tokens]


def matrix(text, plan, suite):
    sequence = list(suite.jobs(plan))
    lines = text.splitlines()
    require(len(lines) == 3 * len(sequence), "Wrong number of commands")
    for i, j in enumerate(sequence):
        title, line, end = lines[3*i:3*i+3]
        command = argv(line)
        require(title == f"# {i+1} {j.key}" and
                end == "if ($LASTEXITCODE -ne 0) { throw 'Replay failed' }", "Unexpected command order")
        require(Path(command[0]).resolve() == Path(sys.executable).resolve()
                and command[1:5] == ["-I", "-B", "-X", "utf8"]
                and Path(command[5]).resolve() == Path(suite.rp.__file__).resolve(),
                "Wrong registered interpreter or entry point")
        require(command[command.index("--actor")+1] == j.actor
                and command[command.index("--budget")+1] == j.ident["cap"]
                and ("--release" in command) == (j.actor != "user_a"), "Mismatched actor or budget")
        yield j, command


def stamp():
    return datetime.now(timezone.utc).isoformat()


def note(path, **event):
    with path.open("x", encoding="utf8", newline="\n") as h:
        h.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")
        h.flush()
        os.fsync(h.fileno())


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, default=Path(__file__).with_name("suite.py"))
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--model", action="append", required=True)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--study", type=Path, required=True, help="External data/, runs/ and logs/ parent")
    parser.add_argument("--commands", type=Path, required=True, help="Output of the registered suite commands")
    parser.add_argument("--execute", action="store_true", help="Without this flag, verifies commands only")
    parser.add_argument("--allow-reserved", action="store_true")
    args = parser.parse_args()
    code = args.suite.resolve(strict=True)
    require(code.name == "suite.py", "Use the trusted R14P suite")
    raw = args.plan.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == args.sha256, "Wrong plan")
    registered = json.loads(raw)
    require(registered["controls"]["procedure_suite/suite.py"] == hashlib.sha256(code.read_bytes()).hexdigest(),
            "Mismatch with registered orchestrator")
    sys.path.insert(0, str(code.parent))
    import suite
    require(Path(suite.__file__).resolve() == code, "Different coordinator imported")
    plan = suite.verified_plan(args.plan, args.sha256)
    require(args.allow_reserved or plan["actors"] == ["user_a"], "Use --allow-reserved only after registration")
    base = args.study.resolve(strict=True)
    require(not base.is_relative_to(Path(__file__).resolve().parents[2]), "Keep the study outside the repository")
    spec = SimpleNamespace(model=args.model, server=args.server, jobs=None, select=None, resume=False,
                           runs=base/"runs", root=base/"data", plan=args.plan)
    # Read archived commands solely to ensure equality with fresh generation.
    text = suite.commands(plan, spec)
    require(args.commands.read_text(encoding="utf-8-sig").splitlines() == text.splitlines(),
            "Command matrix is not the frozen one")
    jobs = list(matrix(text, plan, suite))
    print("verified", len(jobs), args.sha256, flush=True)
    if not args.execute:
        return
    logs = base/"logs"
    logs.mkdir(exist_ok=True)
    lock = logs/"matrix.started"
    note(lock, start=stamp(), plan=args.sha256, launcher=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         commands=hashlib.sha256(text.encode()).hexdigest(), jobs=[j.key for j, _ in jobs])
    env = {k:v for k,v in os.environ.items() if not k.upper().startswith(
        ("OPENAI_", "LANGSMITH_", "LANGCHAIN_", "ANTHROPIC_", "AZURE_OPENAI_"))}
    env.update(LANGSMITH_TRACING="false", LANGCHAIN_TRACING_V2="false", NO_PROXY="localhost,127.0.0.1,::1")
    for j, command in jobs:
        require(not (base/"runs"/j.key).exists(), "Inspect existing checkpoints before resuming")
        require(suite.file_sha(args.plan) == args.sha256, "Plan changed")
        print("starting", stamp(), j.key, flush=True)
        note(logs/(j.key+".started"), start=stamp(), plan=args.sha256)
        lp = logs/(j.key+".log")
        with lp.open("xb") as log:
            ret = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), check=False)
        note(logs/(j.key+".exit"), end=stamp(), code=ret.returncode, log=suite.file_sha(lp))
        if ret.returncode:
            raise RuntimeError("Inspect retained checkpoints for " + j.key)
    note(logs/"matrix.finished", end=stamp(), plan=args.sha256)
    print("finished without scoring", stamp(), flush=True)


if __name__ == "__main__":
    main()
