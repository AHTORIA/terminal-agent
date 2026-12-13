"""Independent boundary test for a retained pre-migration copy. Synthetic, disposable files only."""
from __future__ import annotations

import argparse
from contextlib import closing
import os
from pathlib import Path
from shutil import copyfile
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import psutil

from engine import Engine, elapsed, require
from run import HERE, PRODUCER, archive, now, offline, serial, sha, write
from workload import PROTOCOL, marker, turn_id

N = 100


def inventory(profile, canary):
    with closing(profile.database.connect()) as db:
        count = db.execute("SELECT count(*) FROM memory_events WHERE user_id=?", (profile.user_id,)).fetchone()[0]
        row = db.execute("SELECT value FROM memory_facts WHERE key='preferred_name' AND user_id=?",
                         (profile.user_id,)).fetchone()
        return dict(events=count, has_original=row == (canary,))


def check_copy(engine, root, slot, code):
    profiles = engine.profiles
    active = profiles.restore_profile(root, code, migrate_plaintext=True)
    require(active is not None and active.plaintext_remains, "migration did not retain legacy")
    current = marker(slot, N // 10)
    before = inventory(active, current)
    require(before == dict(events=N // 2, has_original=True), "bad synthetic input")
    source = active.legacy
    baseline = sha(source)
    single = slot == "a"
    with active.database.lease():
        removed = engine.manage.forget(active.database, active.user_id, turn_id(N - 9) if single else None)
    require(removed == (1 if single else N // 2), "wrong removal count")
    fresh = profiles.restore_profile(root, code)
    reopened = inventory(fresh, current)
    require(reopened == dict(events=N // 2 - 1 if single else 0, has_original=False), "live removal failed")
    again = profiles.restore_profile(root, code, migrate_plaintext=True)
    require(inventory(again, current) == reopened, "active vault was replaced")
    require(sha(source) == baseline, "legacy copy changed unexpectedly")

    # Recreate a backup-only installation in a new directory. Never remove a working vault.
    old_only = root / ("backup-" + slot)
    old_only.mkdir()
    copyfile(source, old_only / source.name)
    blocked = profiles.restore_profile(old_only, code) is None
    require(blocked, "stale backup opened without opt-in")
    restored = profiles.restore_profile(old_only, code, migrate_plaintext=True)
    resulting = inventory(restored, current) if restored is not None else None
    return dict(change="one" if single else "all", before=before, active_after=reopened,
                active_preferred=True, old_file_unchanged=True, backup_default_blocked=blocked,
                backup_explicit_import=resulting, backup_reintroduced=bool(resulting and resulting["has_original"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--extra-repo", type=Path, action="append", default=[])
    args = parser.parse_args()
    require(not args.out.exists(), "output already exists")
    if args.scratch:
        args.scratch.mkdir(parents=True, exist_ok=True)
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                      PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="",
                      LANGSMITH_TRACING="false", LANGCHAIN_TRACING_V2="false")
    start, begin = now(), perf_counter_ns()
    worker_stats = []
    scripts = {name: sha(HERE / name) for name in (*PRODUCER, "retention.py")}
    with TemporaryDirectory(prefix="r07-retention-", dir=args.scratch) as tmp:
        root = Path(tmp).resolve()
        sources = archive([HERE.parents[1], *args.extra_repo], root)
        base = root / "generated"
        _, codes = serial(worker_stats, "populate", "profile", sources["profile"], base, [N], None)
        sys.addaudithook(offline)
        engine = Engine("vault", sources["vault"])
        results = [check_copy(engine, base / str(N), p, codes[p]) for p in PROTOCOL["profiles"]]
        del codes
    mem = psutil.Process().memory_info()
    peak = getattr(mem, "peak_wset", mem.rss)
    if os.name == "posix":
        import resource
        peak = max(peak, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss *
                   (1 if sys.platform == "darwin" else 1024))
    require(peak < PROTOCOL["peak_rss_bytes_limit"], "RSS budget")
    report = dict(id="R07-retention-v1", start_utc=start, end_utc=now(), wall_us=elapsed(begin),
                  n=N, scripts=scripts, worker=worker_stats[0], driver_peak_rss=peak, checks=results)
    print("R07 retention", write(args.out, report))


if __name__ == "__main__":
    main()
