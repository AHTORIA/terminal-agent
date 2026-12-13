"""Measure local storage costs with synthetic inputs. No model or user profile is opened."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import random
import sqlite3
import statistics
import sys
import tempfile
from contextlib import closing, nullcontext
from datetime import date
from importlib import import_module
from pathlib import Path
from time import perf_counter_ns
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from web_profiles import create_profile, restore_profile

CORE = "examples.emotional-companion.core."
memory = import_module(CORE + "memory")
management = import_module(CORE + "management")
schema = import_module(CORE + "schema")
DAY = date(2026, 6, 6)


def summarize(samples):
    return {"n": len(samples), "median_ms": statistics.median(samples),
            "p95_ms": sorted(samples)[math.ceil(.95 * len(samples)) - 1], "samples_ms": samples}


def measure(size, repetitions, seed):
    rng = random.Random(seed)
    with tempfile.TemporaryDirectory(prefix="echo-cost-") as scratch:
        root = Path(scratch)
        plain = root / "baseline.sqlite3"
        profile, code = create_profile(root / "disposable")
        keyed = profile.database
        uid = profile.user_id
        plan = schema.ResponsePlan(intent="询问", steps=["查询"], tone="简洁", personal_fact_query=True)
        # Identical synthetic writes without a generation model. Recency varies
        # but dates and source IDs are equal across storage backends.
        for i in range(size):
            text = f"《档案实验{i}》的地点是第{i}室"
            proposal = {"facts": [{"key": "venue", "value": text}], "lookup_terms": []}
            model = SimpleNamespace(with_structured_output=lambda cls: SimpleNamespace(invoke=lambda _: proposal))
            state = schema.AgentState(user_id=uid, turn_id=f"source{i}", user_input=text,
                                      plan=plan.model_copy(update={"personal_fact_query": False}))
            for handle in (plain, keyed):
                memory.process_memory_turn(state, model, handle, DAY)
        with closing(keyed.connect()) as db:
            version = db.execute("PRAGMA cipher_version").fetchone()[0]
        proposal = {"facts": [], "lookup_terms": ["venue"]}
        model = SimpleNamespace(with_structured_output=lambda cls: SimpleNamespace(invoke=lambda _: proposal))
        times = {"sqlite": [], "sqlcipher": [], "restore": []}
        for n in range(repetitions + 2):
            target = rng.randrange(size)
            text = f"《档案实验{target}》的地点是哪里？"
            state = schema.AgentState(user_id=uid, turn_id=f"query{n}", user_input=text, plan=plan)
            order = [("sqlite", plain), ("sqlcipher", keyed)]
            rng.shuffle(order)
            quotes = {}
            for name, handle in order:
                start = perf_counter_ns()
                with keyed.lease() if name == "sqlcipher" else nullcontext():
                    management.get_revision(handle, uid)
                    result = memory.process_memory_turn(state, model, handle, DAY)
                    memory.verify_snapshot(handle, state, result["retrieved_memories"])
                    management.get_revision(handle, uid)
                elapsed = round((perf_counter_ns() - start) / 1e6, 4)
                quotes[name] = [m.model_dump() for m in result["retrieved_memories"]]
                if n >= 2:
                    times[name].append(elapsed)
            if quotes["sqlite"] != quotes["sqlcipher"] or not quotes["sqlite"]:
                raise RuntimeError("Mismatched or empty evidence")
            start = perf_counter_ns()
            if restore_profile(profile.database.parent, code) != profile:
                raise RuntimeError("Cannot restore the disposable profile")
            if n >= 2:
                times["restore"].append(round((perf_counter_ns() - start) / 1e6, 4))
        return {"events": size, "seed": seed, "cipher": version, "identical_evidence": repetitions + 2,
                "main_file_bytes": {"sqlite": plain.stat().st_size, "sqlcipher": keyed.path.stat().st_size},
                "timing": {k: summarize(v) for k, v in times.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=[32, 256, 1024])
    parser.add_argument("--repetitions", type=int, default=30)
    parser.add_argument("--seed", type=int, default=419)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or min(*args.sizes, args.repetitions) < 1:
        parser.error("Provide positive sizes and repetitions, and a new output file")
    core = ROOT / "examples/emotional-companion/core"
    paths = [ROOT / "profile_vault.py", ROOT / "web_profiles.py", *sorted(core.glob("*.py")), Path(__file__)]
    digest = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_text(encoding="utf-8").encode()).hexdigest()
              for p in paths}
    result = {"python": platform.python_version(), "os": platform.system(), "sqlite": sqlite3.sqlite_version,
              "file_sha256_lf": digest,
              "runs": [measure(n, args.repetitions, args.seed) for n in args.sizes]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    for row in result["runs"]:
        print(row["events"], row["main_file_bytes"],
              {k: [v["median_ms"], v["p95_ms"]] for k,v in row["timing"].items()})


if __name__ == "__main__":
    main()
