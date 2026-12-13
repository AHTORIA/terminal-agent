"""Run public R30 development comparisons, excluding private workers and all test resources."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
from importlib import metadata, util
import json
import os
from pathlib import Path
import sqlite3
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import archive_graph
import replay


def offline(event, args):
    if event in {"socket.connect", "socket.bind", "socket.getaddrinfo", "subprocess.Popen", "os.system"}:
        raise PermissionError("Local development only")


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def summary(api, module):
    """Only observe completed profiles, without sending evaluation information back."""
    calls = Counter()
    def factory():
        agent = module.factory()
        if module is archive_graph:
            close = agent.close
            def finish():
                calls.update(invocations=agent.invocations, approved=agent.delivered,
                             management_routes=agent.management_routes)
                close()
            agent.close = finish
        return agent

    smoke = api.smoke(module.factory)
    smoke.pop("errors", None)
    dev = api.evaluate(factory)
    if calls and calls["invocations"] + calls["management_routes"] != dev["turns"]["n"]:
        raise ValueError("Development graph call accounting mismatch")
    return dict(source=digest(Path(module.__file__)), smoke=smoke, dev=dev, dev_graph_calls=dict(calls))


def capabilities(rows):
    possible = Counter()
    turns = 0
    profiles = set()
    for row in rows:
        profile = tuple((t["text"], t["now"], t["new_session"]) for t in row["turns"])
        profiles.add(profile)
        permitted = [not t["expected"]["corrected"] and not t["expected"]["timed"] for t in row["turns"]]
        turns += sum(permitted)
        if all(permitted):
            possible[row["slot"]] += 1
    return dict(profiles=len(rows), unique_profiles=len(profiles), turns=sum(len(r["turns"]) for r in rows),
                without_correction_or_timing=dict(turns=turns, profiles=sum(possible.values()), by_slot=dict(possible)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-only", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    sys.addaudithook(offline)
    source = ROOT / "benchmarks/standing/api.py"
    spec = util.spec_from_file_location("standing_api", source)
    api = util.module_from_spec(spec)
    spec.loader.exec_module(api)
    result = dict(api_sha=digest(source), protocol_sha=digest(source.with_name("PROTOCOL.md")),
                  runtime=dict(python=sys.version.split()[0], sqlite=sqlite3.sqlite_version),
                  development_only=capabilities(api.dev()), replay=summary(api, replay))
    if not args.replay_only:
        archive_graph.verify(os.environ["R30_LEGACY_HOME"])
        result["core_sha"] = archive_graph.CORE_SHA
        result["runtime"]["libraries"] = {name: metadata.version(name) for name in
                                          ("langgraph", "langchain-core", "pydantic", "openai")}
        result["archive_graph"] = summary(api, archive_graph)
    rendered = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
    if args.out:
        with args.out.open("x", encoding="utf8", newline="\n") as f:
            f.write(rendered + "\n")
    else:
        print(rendered)


if __name__ == "__main__":
    main()
