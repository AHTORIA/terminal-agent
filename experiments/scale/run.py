"""Run the frozen offline R07 benchmark. Never takes an existing profile or database path."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import io
import json
import multiprocessing as mp
import os
from pathlib import Path, PurePosixPath
import platform
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from time import perf_counter_ns, process_time_ns
import traceback

import psutil

from engine import Engine, elapsed, require
from probe import inspect, migrate
from workload import PROTOCOL, sample

HERE = Path(__file__).resolve().parent
PRODUCER = ("protocol.json", "workload.py", "engine.py", "probe.py", "run.py")


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def freeze_workload(n):
    digest = sha256()
    for slot in PROTOCOL["profiles"]:
        for i in range(1, n + 1):
            t = sample(slot, i)
            row = [slot, i, t.kind, t.day.isoformat(), t.text, t.proposal, t.target]
            digest.update((json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n").encode())
    return digest.hexdigest()


def archive(repos, root):
    sources = {}
    for mode, (revision, expected) in PROTOCOL["sources"].items():
        location = root / revision[:7]
        sources[mode] = location
        if location.exists():
            continue
        files = ["examples/emotional-companion/core", "app.py"]
        if mode != "session":
            files += ["web_profiles.py"]
        if mode in ("path", "vault"):
            files += ["profile_vault.py"]
        for repo in repos:
            proc = subprocess.run(["git", "-C", str(repo), "archive", "--format=tar",
                                   revision, "--", *files], capture_output=True)
            if proc.returncode == 0:
                break
        else:
            raise ValueError("Missing frozen source " + revision + ", use --extra-repo")
        with tarfile.open(mode="r:", fileobj=io.BytesIO(proc.stdout)) as arc:
            for item in arc:
                if not item.isfile() or not item.name.endswith(".py"):
                    continue
                rel = PurePosixPath(item.name)
                require(not rel.is_absolute() and ".." not in rel.parts
                        and ":" not in item.name and "\\" not in item.name, "archive path")
                file = location.joinpath(*rel.parts)
                file.parent.mkdir(exist_ok=True, parents=True)
                with file.open("xb") as f:
                    f.write(arc.extractfile(item).read())
        digest = sha256()
        for path in sorted(location.rglob("*.py"), key=lambda p: p.as_posix()):
            rel = path.relative_to(location).as_posix()
            digest.update(rel.encode() + b"\0" + sha256(path.read_bytes().replace(b"\r\n", b"\n")).digest())
        require(digest.hexdigest() == expected, "archived source mismatch")
    return sources


def offline(event, args):
    if event in {"socket.connect", "socket.sendto", "socket.getaddrinfo", "socket.gethostbyname"}:
        raise RuntimeError("network disabled")


def worker(sender, job, mode, source, base, arg, codes):
    try:
        sys.addaudithook(offline)
        cpu = process_time_ns()
        start = perf_counter_ns()
        engine = Engine(mode, source)
        init = elapsed(start)
        if job == "populate":
            result, codes = engine.populate(base, arg)
        elif job == "inspect":
            result = inspect(engine, base, arg, codes)
        elif job == "migrate":
            result = migrate(engine, base, arg, codes)
        else:
            raise ValueError(job)
        rss = psutil.Process().memory_info()
        peak = getattr(rss, "peak_wset", rss.rss)
        if os.name == "posix":
            import resource
            peak = max(peak, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss *
                       (1 if sys.platform == "darwin" else 1024))
        metrics = dict(task=job, mode=mode, n=arg, wall_us=elapsed(start),
                       import_us=init, cpu_us=(process_time_ns() - cpu) // 1000, peak_rss=peak)
        # No credentials or paths in reports or logs. Pipe data never goes to disk.
        sender.send((True, result, metrics, codes if job == "populate" else None))
    except Exception as exc:
        stack = [[Path(x.filename).name, x.name, x.lineno] for x in traceback.extract_tb(exc.__traceback__)]
        sender.send((False, type(exc).__name__, stack, None))
    finally:
        sender.close()


def serial(tasks, *args):
    context = mp.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    controller = psutil.Process()
    process = context.Process(target=worker, args=(sender, *args))
    process.start()
    sender.close()
    peak = 0
    try:
        child = psutil.Process(process.pid)
        while not receiver.poll(0.25):
            if not process.is_alive():
                raise RuntimeError("worker exited early")
            try:
                peak = max(peak, controller.memory_info().rss + child.memory_info().rss)
            except psutil.NoSuchProcess:
                continue
            require(peak < PROTOCOL["peak_rss_bytes_limit"], "RSS budget")
        ok, result, info, codes = receiver.recv()
        process.join()
        require(process.exitcode == 0 and ok, f"worker failed {result if not ok else ''} {info}")
        info["sampled_combined_rss"] = peak
        require(info["peak_rss"] < PROTOCOL["peak_rss_bytes_limit"], "worker RSS budget")
        tasks.append(info)
        return result, codes
    finally:
        if process.is_alive():
            process.terminate()
            process.join()
        receiver.close()
        process.close()


def write(path, obj):
    data = (json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()
    require(b"echo1_" not in data and b"echo2_" not in data and b".sqlite3" not in data, "sensitive output")
    with path.open("xb") as f:
        f.write(data)
    return sha(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New results directory")
    parser.add_argument("--scratch", type=Path, help="Parent for a new, disposable scratch directory")
    parser.add_argument("--extra-repo", type=Path, action="append", default=[],
                        help="Additional local Git repository holding one or more frozen commits")
    parser.add_argument("--smoke", action="store_true", help="100 turns only, excluded from primary analysis")
    args = parser.parse_args()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ.update(CUDA_VISIBLE_DEVICES="", PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1",
                      LANGCHAIN_TRACING_V2="false", LANGSMITH_TRACING="false")
    start, begin = now(), perf_counter_ns()
    args.out.mkdir(parents=True, exist_ok=False)
    if args.scratch:
        args.scratch.mkdir(parents=True, exist_ok=True)
    scales = PROTOCOL["scales"][:1] if args.smoke else PROTOCOL["scales"]
    producer = {file: sha(HERE / file) for file in PRODUCER}
    tasks, outputs = [], {}
    with TemporaryDirectory(prefix="r07-", dir=args.scratch) as scratch:
        root = Path(scratch).resolve()
        sources = archive([HERE.parents[1], *args.extra_repo], root)
        for mode, source in sources.items():
            print("R07", now(), mode, flush=True)
            base = root / mode
            report, codes = serial(tasks, "populate", mode, source, base, scales, None)
            for n in scales:
                block = report["checkpoints"][str(n)]
                if mode == "profile":
                    block["migration"], _ = serial(tasks, "migrate", "vault", sources["vault"], base, n, codes)
                block["checks"], _ = serial(tasks, "inspect", mode, source, base, n, codes)
                print("R07", now(), mode, n, "checked", flush=True)
            del codes
            file = f"raw-{mode}.json"
            outputs[file] = write(args.out / file, report)
    require(producer == {file: sha(HERE / file) for file in PRODUCER}, "producer changed during run")
    packages = {p: version(p) for p in ("langchain-core", "langgraph", "pydantic", "psutil", "sqlcipher3")}
    manifest = dict(protocol=PROTOCOL["id"], smoke=args.smoke, start_utc=start, end_utc=now(),
                    wall_us=elapsed(begin), scales=scales, python=platform.python_version(),
                    system=platform.system(), machine=platform.machine(), packages=packages,
                    script_sha256=producer, input_sha256=freeze_workload(max(scales)),
                    outputs=outputs, workers=tasks)
    print("R07 manifest", write(args.out / "manifest.json", manifest))


if __name__ == "__main__":
    main()
