"""Secondary paired in-process control for host-load drift in the sequential R07 run."""
from __future__ import annotations

import argparse
from contextlib import closing
from copy import copy
from itertools import zip_longest
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import psutil

from engine import Engine, elapsed, require
from probe import TABLES, footprint
from run import HERE, PRODUCER, archive, now, offline, sha, write
from workload import PROTOCOL, sample

DESIGN = json.loads((HERE / "crossover.json").read_text(encoding="utf8"))


def logical_match(a, b):
    with closing(a.connect()) as adb, closing(b.connect()) as bdb:
        for table in TABLES:
            columns = len(adb.execute(f"SELECT * FROM {table} LIMIT 0").description)
            order = ",".join(map(str, range(1, columns + 1)))
            sql = f"SELECT * FROM {table} ORDER BY {order}"
            require(all(x == y for x, y in zip_longest(adb.execute(sql), bdb.execute(sql))),
                    "different logical rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New JSON file")
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--extra-repo", type=Path, action="append", default=[])
    args = parser.parse_args()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ.update(CUDA_VISIBLE_DEVICES="", LANGCHAIN_TRACING_V2="false", LANGSMITH_TRACING="false")
    require(not args.out.exists(), "output already exists")
    if args.scratch:
        args.scratch.mkdir(parents=True, exist_ok=True)
    start, begin = now(), perf_counter_ns()
    scripts = (*PRODUCER, "crossover.json", "crossover.py")
    frozen = {name: sha(HERE / name) for name in scripts}
    sys.addaudithook(offline)
    proc = psutil.Process()
    rows = []
    slot = DESIGN["profile"]
    with TemporaryDirectory(prefix="r07-pair-", dir=args.scratch) as tmp:
        root = Path(tmp).resolve()
        sources = archive([HERE.parents[1], *args.extra_repo], root)
        require(sources["path"] == sources["vault"], "control source differs")
        vault = Engine("vault", sources["vault"])
        path = copy(vault)  # Reuse the very same imported graph, without the web profile check.
        path.mode, path.profiles = "path", None
        v = vault.handle(root / "encrypted", slot, create=True)
        p = path.handle(root / "control", slot, create=True)
        p.uid = v.uid
        for i in range(1, DESIGN["turns"] + 1):
            # Independent proposals, even if one version mutates its proposal in validation.
            t, u = sample(slot, i), sample(slot, i)
            if (i - 1) % DESIGN["block"] < DESIGN["block"] // 2:
                first = "path"
                a = path.timed_turn(p, t)
                b = vault.timed_turn(v, u)
            else:
                first = "vault"
                b = vault.timed_turn(v, u)
                a = path.timed_turn(p, t)
            require(a[6:] == b[6:], "different observed content")
            rows.append([i, t.kind, first, a[3], b[3], a[5], b[5]])
            if i % 50 == 0:
                require(proc.memory_info().rss < PROTOCOL["peak_rss_bytes_limit"], "RSS budget")
        logical_match(p, v)
        sizes = dict(path=footprint(p), vault=footprint(v))
    rss = proc.memory_info()
    peak = getattr(rss, "peak_wset", rss.rss)
    if os.name == "posix":
        import resource
        peak = max(peak, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss *
                   (1 if sys.platform == "darwin" else 1024))
    require(peak < PROTOCOL["peak_rss_bytes_limit"], "high RSS")
    require(frozen == {name: sha(HERE / name) for name in scripts}, "producer changed")
    result = dict(id=DESIGN["id"], start_utc=start, end_utc=now(), wall_us=elapsed(begin),
                  source=PROTOCOL["sources"]["vault"], peak_rss=peak, scripts=frozen, rows=rows,
                  matched_tables=list(TABLES), footprint=sizes)
    print("R07 crossover", write(args.out, result))


if __name__ == "__main__":
    main()
