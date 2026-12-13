"""Generate R04 matched logits. Rerank only within a single allowed public history."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import argparse
import json
import os
import sys
import time

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from encoders import Encoder, MINI
from local_endpoint import file_sha
from pair_rank import agenda, build_requests
from public_data import groups


def batches(args):
    if args.track == "locomo":
        for i, (history, probes, targets) in enumerate(groups("locomo", args.data)):
            path = args.scores / f"group-{i:04d}.json"
            shortlist = json.loads(path.read_text(encoding="utf8"))["rankings"]["rrf"]
            for q, target, top in zip(probes, targets, shortlist, strict=True):
                yield (target.key, q.text, history.texts, history.sessions, history.speakers, top)
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parent / "esmemeval"))
        from esm_data import iter_public
        raw = json.loads((args.scores / "scores.json").read_text(encoding="utf8"))
        seen = set()
        for qid, q, history, dates in iter_public(args.data, args.track[4:], unlock=args.release_holdout):
            seen.add(qid)
            values = raw[qid]["rrf"]
            if len(history) != len(values):
                raise ValueError("Score length mismatch")
            top = sorted(range(len(history)), key=lambda i: (-values[i], -i))
            yield qid, q, history, dates, ("seeker",) * len(dates), top
        if set(raw) != seen:
            raise ValueError("Extra ranks")


def save(path, obj):
    tmp = path.with_suffix(".writing")
    tmp.write_text(json.dumps(obj, separators=(",", ":")) + "\n", encoding="utf8")
    tmp.replace(path)


def signature(args):
    here = Path(__file__).resolve().parent
    upstream = [args.scores / "scores.json"] if args.track != "locomo" else [
        args.scores / f"group-{i:04d}.json" for i in range(10)]
    files = [here / f for f in ("pair_rank.py", "pair_panels.py", "encoders.py", "encoders.json", "public_data.py",
                               "../examples/emotional-companion/core/coalitions.py")]
    if args.track != "locomo":
        files += [here / "esmemeval/esm_data.py", args.data / args.track[4:] / "manifest.json"]
    return dict(track=args.track, threads=args.threads, batch=args.batch, name=MINI,
                implementation={f.name: file_sha(f) for f in files}, rankings=[file_sha(f) for f in upstream])


def work(args):
    if args.track == "esm-holdout" and not args.release_holdout:
        raise ValueError("Sealed until explicitly released")
    settings = signature(args)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if args.resume:
        if json.loads((out / "config.json").read_text()) != settings:
            raise ValueError("Incompatible resume")
    elif any(out.iterdir()):
        raise ValueError("Use an empty directory")
    else:
        save(out / "config.json", settings)
    network = Encoder(args.encoders, MINI, args.threads)
    start = time.perf_counter()
    total = Counter()
    previous = None
    pending = []

    def flush():
        count = len(pending)
        if not count:
            return
        dest = out / f"part-{total['queries']:05d}.json"
        if dest.is_file():
            chunk = json.loads(dest.read_text())
            if list(chunk["panels"]) != [k for k, *_ in pending]:
                raise ValueError("Changed chunk sequence")
        else:
            before = network.truncated
            then = time.perf_counter()
            payload, requested, error = {}, [], []
            for k, q, source, m, sizes in pending:
                req = build_requests(m, source)
                payload[k] = dict(m, n=len(req))
                requested.extend((q, text) for text in req)
                for i, a, b in m["swaps"]:
                    error.extend((abs(sizes[i] - sizes[a]), abs(sizes[i+1] - sizes[b])))
            # Length sorting reduces padding and is deterministic. Undo it before scoring.
            positions = sorted(range(len(requested)), key=lambda j: len(requested[j][0]) + len(requested[j][1]))
            outputs = network.scores([requested[i] for i in positions], batch=args.batch)
            values = [None] * len(requested)
            for j, value in zip(positions, outputs, strict=True):
                values[j] = float(value)
            begin = 0
            for pp in payload.values():
                pp["logits"] = values[begin:begin + pp["n"]]
                begin += pp["n"]
            if begin != len(values):
                raise ValueError("Missing logit")
            meta = dict(queries=count, inferences=len(requested), milliseconds=round((time.perf_counter() - then) * 1000),
                        clipped=network.truncated - before, edges=sum(len(x["edges"]) for x in payload.values()),
                        controls=len(error) // 2, replacement_absolute_error=sum(error),
                        exact_replacements=sum(e == 0 for e in error), replacements=len(error),
                        singletons=sum(len(x["unary"]) for x in payload.values()))
            chunk = dict(meta=meta, panels=payload)
            save(dest, chunk)
        total.update(chunk["meta"])
        pending.clear()
        print(total["queries"], total["inferences"], round(time.perf_counter() - start, 1), flush=True)

    for qid, query, texts, sessions, speakers, rankings in batches(args):
        if texts != previous:
            lengths = [len(network.tokenizer.encode(t).ids) for t in texts]
            previous = texts
        plan = agenda(rankings, sessions, speakers, lengths)
        pending.append((qid, query, texts, plan, lengths))
        if len(pending) == 12:
            flush()
    flush()
    save(out / "complete.json", dict(meta=total, settings=settings))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", choices=["locomo", "esm-dev", "esm-holdout"], required=True)
    for key in ("data", "scores", "encoders", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--release-holdout", action="store_true")
    parser.add_argument("--resume", action="store_true")
    work(parser.parse_args())
