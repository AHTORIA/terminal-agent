"""Run or replay AMEM-LOC-2-v1. Default --check performs no model generation."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import sys
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (BACKEND, BLOCKS, CONTRACT_SHA, ROOT, canonical, digest, guards, inputs,
                    limit_environment, read, require, save, sha, source_signature, stamp,
                    verify_encoder, verify_sources)
from requests_local import AbortRun, Ledger, TimeLimit, exclusive


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("sources", "data", "encoders", "work"):
        p.add_argument("--" + flag, required=True, type=Path)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_const", const="check", dest="mode",
                       help="Load audited definitions, verify inputs, no inference.")
    modes.add_argument("--live", action="store_const", const="live", dest="mode",
                       help="Start the pinned llama.cpp process. Requires the GPU schedule.")
    modes.add_argument("--replay", action="store_const", const="replay", dest="mode",
                       help="Strict offline replay using existing work/calls only.")
    p.set_defaults(mode="check")
    p.add_argument("--resume", action="store_true", help="Resume interrupted live run with matching signature.")
    p.add_argument("--server", type=Path, help="Pinned local llama-server.exe")
    p.add_argument("--model", type=Path, help="Pinned local Qwen GGUF")
    opt = p.parse_args()
    if opt.mode == "live" and not (opt.server and opt.model):
        p.error("--live requires --server and --model")
    if opt.mode == "replay" and (opt.resume or opt.server or opt.model):
        p.error("Offline replay cannot start, resume or receive a model")
    if opt.mode == "check" and opt.resume:
        p.error("--resume requires --live")
    for key, value in vars(opt).items():
        if isinstance(value, Path):
            setattr(opt, key, value.resolve())
    return opt


def rss_mib():
    import psutil
    info = psutil.Process().memory_info()
    return round(getattr(info, "peak_wset", info.rss) / 2 ** 20, 2)


def binary_check(args):
    for path, field in ((args.server, "server_sha256"), (args.model, "model_sha256")):
        if path is not None:
            require(path.is_file() and digest(path) == BACKEND[field], "Wrong local model or server")


def launch(args, ledger, resources):
    from local_endpoint import RequestMeter, serve
    require(args.mode == "live", "Live mode not selected")
    require(os.environ.get("CUDA_VISIBLE_DEVICES") not in {"", "-1"}, "CUDA explicitly disabled")
    endpoint, key, child = resources.enter_context(serve(
        args.server, args.model, seed=BACKEND["seed"], ctx=BACKEND["ctx"], threads=BACKEND["threads"]))
    require(child.poll() is None, "Server stopped during startup")
    meter = RequestMeter()
    http = resources.enter_context(meter.client())
    ledger.attach(endpoint, key, meter, http)


def validate_counts(ledger):
    ledger.finish_step()
    counts = ledger.costs()
    for kind in counts:
        key = "questions" if kind == "keywords" else "turns"
        require(counts[kind]["n"] == sum(b[key] for b in BLOCKS), "Unexpected call count")


def benchmark(args, blocks, ledger, signature):
    from bench import run_block
    from official_adapter import LocalEmbeddings
    from score import score

    encoder = LocalEmbeddings(args.encoders)
    results = []
    with ExitStack() as resources:
        if args.mode == "live":
            launch(args, ledger, resources)
        for spec, data in zip(BLOCKS, blocks, strict=True):
            def report(phase, done):
                total = spec["turns" if phase == "ingest" else "questions"]
                if done == 1 or done == total or done % 10 == 0:
                    if args.mode == "live":
                        status = dict(phase=phase, done=done, total=total, peak_mib=rss_mib(),
                                      **ledger.progress())
                        save(args.work / "progress.json", status)
                    print(f"{stamp()}  {spec['id']} {phase} {done}/{total} calls={len(ledger.rows)} "
                          f"cached={ledger.loaded} peak_mib={rss_mib()}", flush=True)
            result = run_block(args.sources, data, encoder, ledger, spec["n"], report)
            results.append(result)
            if args.mode == "live":
                save(args.work / f"block-{spec['n']}.json", result, compact=True)
    validate_counts(ledger)
    require(source_signature() == signature, "Code changed during the run")
    predictions = [r["rows"] for r in results]
    summary, outcomes = score(args.data, predictions)
    safe = {
        "scores.json": summary,
        "outcomes.json": outcomes,
        "predictions.json": predictions,
        "measurements.json": dict(contract=CONTRACT_SHA, notes=[r["notes"] for r in results],
                                  costs=ledger.costs(), parse=dict(ledger.stats),
                                  embeddings=encoder.statistics()),
        "meter.json": ledger.rows,
    }
    for name, obj in safe.items():
        if args.mode == "live":
            save(args.work / name, obj, compact=name != "scores.json")
        else:
            require(canonical(read(args.work / name)) == canonical(obj), f"Replay mismatch in {name}")
    return {
        "verified": True, "primary": summary["overall"]["paired"]["amem.keywords - dense.keywords"],
        "sha256": {name: digest(args.work / name) for name in safe},
    }


def main():
    args = cli()
    require(not args.work.is_relative_to(ROOT), "Use a separate local work directory outside the repository")
    args.work.mkdir(parents=True, exist_ok=True)
    with exclusive(args.work):
        start = time.monotonic()
        limit_environment(args.work / "home")
        os.chdir(args.work / "home")
        attempt = args.work / "attempts" / f"{time.time_ns()}-{args.mode}.json"
        record = dict(mode=args.mode, resume=args.resume, started=stamp(), status="starting", contract=CONTRACT_SHA)
        save(attempt, record)
        ledger = None
        code = 0
        try:
            binary_check(args)
            verify_sources(args.sources)
            verify_encoder(args.encoders)
            # Import the adapter only after setting thread and offline limits.
            from official_adapter import parser
            guards(args.server if args.mode == "live" else None)
            blocks = inputs(args.data, parser(args.sources))
            signature = source_signature()
            record["signature"] = sha(canonical(signature))
            preview = [dict(turns=len(x), sessions=len(set(y)), probes=len(z), unique_probes=len(set(z)))
                       for x, y, z in blocks]
            print(f"{args.mode} verified input shapes {preview}", flush=True)
            record["inputs"] = preview
            if args.mode == "check":
                record["status"] = "checked"
                save(args.work / "check.json", signature)
                return 0
            settings = args.work / "settings.json"
            if args.mode == "replay" or args.resume:
                require(read(settings) == signature, "Input or environment drift")
            else:
                require(not settings.exists() and not (args.work / "calls").exists(),
                        "Existing run requires --resume or --replay")
                save(settings, signature)
            if args.mode == "live":
                require(not (args.work / "complete.json").exists(), "Run already complete, use --replay")
            else:
                require((args.work / "complete.json").is_file(), "Replay requires a completed run")
            record.update(status="running")
            save(attempt, record)
            ledger = Ledger(args.work, record["signature"], replay=args.mode == "replay",
                            stop_at=start + 7200)
            report = benchmark(args, blocks, ledger, signature)
            record.update(status="completed" if args.mode == "live" else "replayed", **report)
            if args.mode == "live":
                save(args.work / "complete.json", record)
            else:
                require(ledger.loaded == len(ledger.rows), "Offline replay unexpectedly made new calls")
                require(read(args.work / "complete.json")["sha256"] == report["sha256"], "Report drift")
                save(args.work / "replay_verified.json", record)
            print(record["status"], report["primary"], flush=True)
        except BaseException as exc:
            code = 75 if isinstance(exc, TimeLimit) else 1
            record["status"] = "paused" if code == 75 else "failed"
            record["error"] = dict(type=type(exc).__name__, stack=[
                [Path(f.filename).name, f.lineno, f.name] for f in traceback.extract_tb(exc.__traceback__)])
            if isinstance(exc, AbortRun):
                record["error"]["detail"] = str(exc)
            print(f"{record['status']}: {type(exc).__name__}, see {attempt.name}", flush=True)
        finally:
            record.update(ended=stamp(), elapsed_seconds=round(time.monotonic() - start, 3),
                          peak_python_mib=rss_mib(), exit_status=code)
            if ledger:
                record["accounting"] = ledger.progress()
            save(attempt, record)
        return code


if __name__ == "__main__":
    raise SystemExit(main())
