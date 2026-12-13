"""HorizonBench source boundary. Every text shard is decoded in a fresh worker."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile
import time

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
HERE = Path(__file__).resolve().parent
DYNAMICS = HERE.parent / "dynamics"
sys.path.insert(0, str(DYNAMICS))
from fetch import PINS, verify
from upstream import reader, verified

PIN = PINS["horizon"]
SHARDS = sorted(k for k in PIN["files"] if k.startswith("benchmark/"))
SAMPLE = next(k for k in PIN["files"] if k.startswith("sample/"))
MEMBERSHIP = {
    "dev": ("a811d92eb54a2375e5e4beb851797d7cfa1eb082dc7466c81b5e612187d1d283", 86, 1061),
    "holdout": ("2f26fee6dfd53e809bbd00e639ae2a1047fb3087bc8822a97129c8f56aa382c1", 260, 3184),
}
LETTERS = "ABCDE"


def require(cond, note):
    if not cond:
        raise ValueError(note)


def gate(split, release):
    require(split in MEMBERSHIP and bool(release) == (split == "holdout"),
            "Use dev or explicitly release the entire held-out set")


def sha(data):
    return sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def encode(obj):
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
            + "\n").encode()


def load(path):
    return json.loads(Path(path).read_bytes())


def publish(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(path.read_bytes() == data, "Different output exists. Use an isolated location.")
        return
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def save(path, obj):
    publish(path, encode(obj))


def ensure_private(work):
    root = Path(work).resolve()
    require(not root.is_relative_to(HERE.parents[1]), "Keep item-level material outside Git")


def pinned(data, short):
    path = data / "horizon" / short
    require(verify(path, *PIN["files"][short]), "Damaged pinned HorizonBench input")
    return path


def parquet(path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    return pq.ParquetFile(path, pre_buffer=False, memory_map=False, buffer_size=65536)


def allocate(groups, split):
    seen, chosen = set(), []
    for generator, ids in sorted(groups.items()):
        require(ids.isdisjoint(seen), "Identity appears in multiple generator strata")
        seen.update(ids)
        ordered = sorted(ids, key=lambda x: sha("history/r11/v1/" + x))
        cut = len(ordered) // 4
        chosen.extend(ordered[:cut] if split == "dev" else ordered[cut:])
    return chosen


def index(data, split, release):
    """Only question IDs and split metadata are read across the whole file."""
    gate(split, release)
    groups, rows, question_ids = defaultdict(set), [], set()
    for ix, name in enumerate(SHARDS):
        meta = parquet(pinned(data, name)).read(columns=["id", "generator", "user_id"], use_threads=False)
        for i, row in enumerate(meta.to_pylist()):
            require(row["id"] not in question_ids, "Duplicate benchmark ID")
            question_ids.add(row["id"])
            groups[row["generator"]].add(row["user_id"])
            rows.append((ix, i, row["id"], row["user_id"]))
    sample = parquet(pinned(data, SAMPLE)).read(columns=["id"], use_threads=False)
    overlap = sum(v["id"] in question_ids for v in sample.to_pylist())
    require(len(rows) == 4245 and len(sample) == overlap == 10, "Dataset version changed")
    selected = allocate(groups, split)
    digest = sha("\n".join(selected) + "\n")
    kept = set(selected)
    parts = [[] for _ in SHARDS]
    for part, pos, item, person in rows:
        if person in kept:
            parts[part].append(dict(row=pos, key=sha("horizon/item/" + item)[:24],
                                    actor=sha("horizon/actor/" + person)[:24]))
    n = sum(map(len, parts))
    require((digest, len(kept), n) == MEMBERSHIP[split], "Membership or count changed")
    require(len({i["key"] for part in parts for i in part}) == n, "Key collision")
    return dict(split=split, membership=digest, n=n, people=len(kept), sample_overlap=overlap,
                parts=parts, revision=PIN["revision"], all_people=sum(map(len, groups.values())),
                metadata_counts={k: len(v) for k, v in groups.items()})


def visible_options(serialized):
    items = json.loads(serialized)
    require(2 <= len(items) <= 5 and "".join(x["letter"] for x in items) == LETTERS[:len(items)],
            "Official option order changed")
    out = [x["option"] for x in items]
    require(all(isinstance(x, str) and x.strip() for x in out), "Missing option")
    return out


def arrow_rows(pf, by_position):
    for i, batch in enumerate(pf.iter_batches(batch_size=1, columns=["conversation"], use_threads=False)):
        if i in by_position:
            yield i, batch.column(0)[0].as_buffer().to_pybytes()


def worker(data, folder, ix, split, release, low_memory):
    import psutil
    import pyarrow as pa
    gate(split, release)
    meta = load(folder / "index.json")
    require(meta["split"] == split and meta["membership"] == MEMBERSHIP[split][0] and 0 <= ix < len(SHARDS),
            "Wrong partition")
    # Reconstruct the whitelist from the physical metadata. A tampered index cannot
    # quietly convert a sealed row to a permitted one.
    require(meta == index(data, split, release), "Different allocation")
    by_position = {r["row"]: r["key"] for r in meta["parts"][ix]}
    path = data / "horizon" / SHARDS[ix]
    pf = parquet(path)
    proc = psutil.Process()
    events, selected = [], {}
    for i, b in enumerate(pf.iter_batches(batch_size=1, columns=["options"], use_threads=False)):
        if i in by_position:
            selected[i] = visible_options(b.column(0)[0].as_py())
    require(by_position.keys() == selected.keys(), "Missing options")
    # Python iter_batches still needs a whole parquet dictionary. Gate the process
    # on available RAM, not installed capacity; never attempt the full dataset.
    need = 330 if low_memory else (2250 if ix in (0, 1) else 1650)
    free = psutil.virtual_memory().available // 2**20
    if free < need:
        print("free MiB", free, "below shard minimum", need, flush=True)
        raise SystemExit(75)
    started = time.perf_counter()
    high = 0
    if low_memory:
        from small_pages import stream_rows
        selected_rows = stream_rows(path, pf, by_position, folder)
    else:
        selected_rows = arrow_rows(pf, by_position)
    for i, raw in selected_rows:
        high = max(high, pa.total_allocated_bytes())
        # No .as_py(), Python decoding, persistence or model access for excluded rows.
        key = by_position[i]
        item = folder / "documents" / (key + ".gz")
        if item.exists():
            require(gzip.decompress(item.read_bytes()) == raw, "Local input changed")
        else:
            publish(item, gzip.compress(raw, compresslevel=1, mtime=0))
        events.append(dict(key=key, content_sha=sha(raw), options=selected[i]))
    require(list(by_position.values()) == [x["key"] for x in events], "Missing rows")
    info = proc.memory_info()
    print("shard", ix, "selected", len(events), "free MiB", free, "Arrow MiB", round(high/2**20, 1),
          "peak WSet MiB", round(getattr(info, "peak_wset", info.rss)/2**20, 1),
          "elapsed", round(time.perf_counter()-started, 2), flush=True)
    save(folder / f"part-{ix}.json", events)


def corpus(work, split, release):
    gate(split, release)
    ensure_private(work)
    folder = work / split
    meta = load(folder / "index.json")
    digest, people, n = MEMBERSHIP[split]
    require((meta["membership"], meta["people"], meta["n"], meta["revision"], meta["split"]) ==
            (digest, people, n, PIN["revision"], split), "Invalid split metadata")
    batch = []
    for i, positions in enumerate(meta["parts"]):
        part = load(folder / f"part-{i}.json")
        for item, pos in zip(part, positions, strict=True):
            require(item["key"] == pos["key"] and set(item) == {"key", "content_sha", "options"}
                    and 2 <= len(item["options"]) <= 5, "Wrong projected fields")
            batch.append(item | {"actor": pos["actor"]})
    if (folder / "source.json").is_file():
        require(sha(encode(batch)) == load(folder / "source.json")["projection"], "Changed projection")
    require(len(batch) == n and len({x["actor"] for x in batch}) == people, "Incomplete split")
    return batch


def history(work, split, row):
    b = gzip.decompress((work / split / "documents" / (row["key"] + ".gz")).read_bytes())
    require(sha(b) == row["content_sha"], "Changed history")
    return b.decode()


def project(data, work, split, release, low_memory):
    ensure_private(work)
    gate(split, release)
    folder = work / split
    verified(data, "horizon/evaluate.py")
    meta = index(data, split, release)
    save(folder / "index.json", meta)
    for ix in range(len(SHARDS)):
        if (folder / f"part-{ix}.json").is_file():
            continue
        cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "--data", str(data),
               "--work", str(work), "--split", split, "--worker", str(ix)]
        if release:
            cmd.append("--release-holdout")
        if low_memory:
            cmd.append("--low-memory")
        code = subprocess.run(cmd).returncode
        require(not code, "Shard failed. Rerun this command after checking available RAM and input digests.")
    rows = corpus(work, split, release)
    info = dict(n=len(rows), projection=sha(encode(rows)), split=split, membership=meta["membership"],
                people=meta["people"], sample_overlap=meta["sample_overlap"],
                original_people=meta["metadata_counts"])
    save(folder / "source.json", info)
    print(info)


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--split", choices=sorted(MEMBERSHIP), default="dev")
    cli.add_argument("--release-holdout", action="store_true")
    return cli


if __name__ == "__main__":
    cli = parser()
    cli.add_argument("--low-memory", action="store_true")
    cli.add_argument("--worker", type=int, choices=range(6), help=argparse.SUPPRESS)
    args = cli.parse_args()
    ensure_private(args.work)
    if args.worker is None:
        project(args.data, args.work, args.split, args.release_holdout, args.low_memory)
    else:
        worker(args.data, args.work / args.split, args.worker, args.split, args.release_holdout, args.low_memory)
