"""Cross-check earlier public controls, no preference scoring or model calls."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import statistics
import sys
import time
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from logging_control import evaluate as ev
from logging_control import policy
import baselines


def compare(root):
    ev.require(ev.mp.HASHES[ev.ACTOR] == ev.ARCHIVE, "Archive version changed")
    ev.require((root / "user_a.tar.gz").resolve() == root.resolve() / "user_a.tar.gz", "Unexpected archive alias")
    with patch.object(ev.mp, "score", side_effect=AssertionError("Unexpected scoring")):
        sessions, probes = ev.mp.load(root, actor=ev.ACTOR)
        all_views = tuple(ev.obs.compact(s) for s in sessions)
        cases = [(q, all_views[:q.cutoff]) for q in probes]
        reference = [baselines.predict(v, q) for q, v in cases]
        keys = {"log_last": "last_action", "log_majority": "majority", "log_bm25": "nearest_action"}
        results = {}
        for key in policy.ARMS:
            guesses = [policy.decide(key, q, v) for q, v in cases]
            results[key] = guesses
            us = []
            for _ in range(10):
                for i, (q, v) in enumerate(cases):
                    start = time.perf_counter_ns()
                    chosen = policy.decide(key, q, v)
                    us.append((time.perf_counter_ns() - start) / 1000)
                    ev.require(chosen == guesses[i], "Output changed on repeated inference")
            print(key, "median_us", round(statistics.median(us), 2),
                  "p95_us", round(sorted(us)[math.ceil(.95 * len(us))-1], 2))
            if key in keys:
                n = sum(old[keys[key]] == got for old, got in zip(reference, guesses, strict=True))
                print(key, "agrees_with_earlier", n, "/", len(guesses))
        print("pa_equals_last", sum(a == b for a, b in zip(results["log_pa"], results["log_last"], strict=True)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ev.CACHE)
    compare(parser.parse_args().root)
