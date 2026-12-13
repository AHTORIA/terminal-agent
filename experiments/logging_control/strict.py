"""Stricter action prediction after detecting compaction spillover, no ratings."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from logging_control import sensitivity as sn

ev, p = sn.ev, sn.model


def compute(root):
    ev.require(ev.mp.HASHES[ev.ACTOR] == ev.ARCHIVE, "Archive version changed")
    ev.require((root / "user_a.tar.gz").resolve() == root.resolve() / "user_a.tar.gz", "Unexpected archive alias")
    sessions, _ = ev.mp.load(root, actor=ev.ACTOR)
    groups, history, hits = defaultdict(list), [], Counter()
    seen = set()
    for session in sessions:
        opening = sn.strict_before(session)
        marks = ev.obs.actions(session)
        for attribute, y in marks:
            q = ev.mp.Probe(len(history), "dialogue", attribute, ev.mp.SETTINGS[attribute], opening)
            if attribute in seen:
                for key in p.ARMS:
                    hits[key] += int(p.decide(key, q, tuple(history)) == y)
            seen.add(attribute)
            groups[attribute].append((opening, opening, y))
        # Earlier views carry only pre-action context and the declared settings.
        history.append(ev.mp.Session((dict(role="user", content=opening),) + tuple(
            dict(role="assistant", content=f"[action: {k}={value}]") for k, value in marks)))
    null = sn.measure(groups)["order_null"]
    for key in p.ARMS:
        ev.require(hits[key] == null[key]["observed"], "Strict simulation disagrees with direct API")
    code = ev.sources()
    for name in ("SENSITIVITY.md", "sensitivity.py", "strict.py"):
        code[name] = sha256((HERE / name).read_text("utf-8").encode()).hexdigest()
    return {"code_sha256": code, "archive_sha256": ev.ARCHIVE, "strict_order_null": null}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ev.CACHE)
    cli.add_argument("--write-dev", action="store_true")
    args = cli.parse_args()
    obj = compute(args.root)
    raw = (json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()
    path = HERE / "strict.json"
    if args.write_dev:
        with path.open("xb") as stream:
            stream.write(raw)
    else:
        ev.require(json.loads(path.read_text("utf8")) == obj, "Strict prefix statistics changed")
    print("strict", sha256(raw).hexdigest())
    print(json.dumps(obj["strict_order_null"], sort_keys=True))
