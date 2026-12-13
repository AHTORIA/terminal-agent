"""Run pinned upstream Mem0 OSS over LoCoMo with local BGE, Qdrant and optional GGUF.

Run as a standalone process. The process-wide audit hook permits only the temporary
loopback model endpoint. No personal histories, external inference or telemetry.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
from importlib import metadata
import gc
import json
import logging
import os
from pathlib import Path
import sys
import tempfile
import time
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from local_endpoint import disable_external, file_sha, RequestMeter, serve
from mem0_cache import ready, REV

VERSION = {"mem0ai": "2.2.1", "qdrant-client": "1.20.1", "en-core-web-sm": "3.8.0",
           "spacy": "3.8.21", "fastembed": "0.9.1", "httpx": "0.29.0", "openai": "2.54.0",
           "onnxruntime": "1.32.0", "tokenizers": "0.23.3", "numpy": "2.5.5"}
FILES = {"memory/main.py": "f329ca4a17af1fbefb32ac10d4cc7ae7ddbdb7435a87eb74c30915cff98b8b7c",
         "vector_stores/qdrant.py": "da570579d5cad69e6f123fdfe32b725235a25604e70047666bec763ba6e2bf43",
         "llms/openai.py": "37e6d3c22b55df0731740f4e0868b95bd480ce44363227fe53461db328c5f67e"}


def check(test, msg):
    if not test:
        raise RuntimeError(msg)


def atomic(path, value):
    t = path.with_suffix(".writing")
    t.write_text(json.dumps(value, separators=(",", ":")) + "\n", encoding="utf8")
    t.replace(path)


def isolate(tmp, cache, endpoint):
    disable_external()
    for key in list(os.environ):
        if key.upper().startswith(("MEM0_", "OPENROUTER_", "POSTHOG_", "QDRANT_", "HF_")):
            os.environ.pop(key)
    os.environ.update(HOME=tmp, USERPROFILE=tmp, MEM0_DIR=tmp, MEM0_TELEMETRY="false",
                      HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", HF_HOME=tmp,
                      FASTEMBED_CACHE_PATH=str(cache.resolve()), TOKENIZERS_PARALLELISM="false",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    allowed = urlsplit(endpoint)
    check(allowed.hostname == "127.0.0.1" and allowed.scheme == "http" and allowed.port, "Invalid endpoint")
    denied = Counter()

    def restrict(name, args):
        if name == "socket.connect":
            address = args[1]
            if not isinstance(address, tuple) or address[:2] != ("127.0.0.1", allowed.port):
                denied["connection"] += 1
                raise PermissionError("Outbound connection disabled")
        if name == "socket.getaddrinfo" and args[0] not in ("127.0.0.1", "localhost", None):
            denied["dns"] += 1
            raise PermissionError("Nonlocal address lookup disabled")

    sys.addaudithook(restrict)
    return denied


class LogCounts(logging.Handler):
    def __init__(self):
        super().__init__()
        self.counts = Counter()

    def emit(self, record):
        # Do not log any raw message content.
        if record.name.startswith("mem0") and record.levelno >= logging.WARNING:
            self.counts[(record.name + "/" + record.levelname + "/" + str(record.lineno))] += 1


class LocalBGE:
    """One document per batch and a question prefix only on search."""
    def __init__(self, encoder):
        self.encoder = encoder
        self.memo = {}

    def embed(self, text, memory_action=None):
        key = (text, memory_action == "search")
        if key not in self.memo:
            self.memo[key] = self.encoder.encode([text], query=key[1], batch=1)[0].tolist()
        return self.memo[key]

    def embed_batch(self, texts, memory_action=None):
        return [self.embed(text, memory_action=memory_action) for text in texts]


def records(path):
    """Mirror WujiangXu/A-mem's speaker string, image caption rule and order."""
    from public_data import locomo
    edition = json.loads(path.read_text(encoding="utf8"))
    for raw, (_, questions, targets) in zip(edition, locomo(path), strict=True):
        transcript = raw["conversation"]
        texts, ids = [], []
        for n in sorted(int(k[8:]) for k in transcript if k.startswith("session_") and k[8:].isdigit()):
            for turn in transcript[f"session_{n}"]:
                text = turn.get("text", "")
                if "img_url" in turn and "blip_caption" in turn:
                    text = f"[Image: {turn['blip_caption']}]" + (" " + text if text else "")
                texts.append("Speaker " + turn["speaker"] + "says : " + text)
                ids.append(turn["dia_id"])
        check(tuple(ids) == targets[0].identifiers, "Misaligned turns")
        yield tuple(texts), tuple(q.text for q in questions), targets


def trial(tmp, texts, queries, args, url, key, encoder, logger, folder):
    from mem0 import Memory
    import numpy as np
    from ranking import bm25, rrf, order
    uid = "participant"
    meter = RequestMeter()
    embeddings = LocalBGE(encoder)
    config = dict(
        history_db_path=str(tmp / "history.db"),
        llm={"provider": "openai", "config": {
            "model": "lab-local", "openai_base_url": url, "api_key": key, "temperature": 0, "max_tokens": 1000}},
        embedder={"provider": "openai", "config": {
            "model": "local-bge", "openai_base_url": url, "api_key": key, "embedding_dims": 384}},
        vector_store={"provider": "qdrant", "config": {
            "path": str(tmp / "qdrant"), "collection_name": "local_notes", "embedding_model_dims": 384}},
    )
    memory = Memory.from_config(config)
    check(str(memory.llm.client.base_url).rstrip("/") == url, "Unexpected base URL")
    memory.embedding_model = embeddings
    client = meter.client()
    memory.llm.client = memory.llm.client.with_options(http_client=client, max_retries=0)
    tick = time.perf_counter()
    failures = Counter()
    writes, timings, query_stats, predictions = [], [], [], []
    old_counts = logger.counts.copy()
    try:
        for i, text in enumerate(texts):
            start = time.perf_counter()
            first = len(meter.rows)
            result = []
            try:
                result = memory.add([{"role": "user", "content": text}], user_id=uid,
                                    metadata={"offset": i}, infer=args.infer)["results"]
            except Exception as exc:
                # Keep schema and model failures in the denominator. No retries or label-dependent repair.
                if not args.infer or len(meter.rows) != first + 1 or meter.rows[-1]["http"] != 200:
                    raise RuntimeError(f"Unexpected write failure at {i}: {type(exc).__name__}") from None
                failures[type(exc).__name__] += 1
            dt = time.perf_counter() - start
            check(len(meter.rows) == first + int(args.infer), "Unexpected call count")
            check(all(r["event"] == "ADD" for r in result), "Unexpected upstream action")
            if not args.infer:
                check(len(result) == 1 and result[0]["memory"] == text, "Raw add mismatch")
            writes.append(len(result))
            timings.append(round(dt * 1000, 3))
            if i % 25 == 24 or i + 1 == len(texts):
                print("write", i + 1, "of", len(texts), "notes", sum(writes), "model_fail", sum(failures.values()),
                      round(time.perf_counter() - tick, 1), flush=True)
                atomic(folder / "progress.json", dict(turns=i + 1, notes=writes, failures=failures, http=meter.rows))
        check(bool(memory.vector_store._get_bm25_encoder()), "BM25 resource not loaded")
        from mem0.utils.spacy_models import get_nlp_full, get_nlp_lemma
        check(get_nlp_full() is not None and get_nlp_lemma() is not None, "Missing spaCy pipelines")
        # Independent raw retrieval controls share exactly the document representation and BGE calls.
        matrix = np.array([embeddings.embed(t, "add") for t in texts], dtype=np.float32)
        for query in queries:
            before = time.perf_counter()
            result = memory.search(query, top_k=10, filters={"user_id": uid}, threshold=0.1,
                                   explain=True)["results"]
            ms = (time.perf_counter() - before) * 1000
            ranked = []
            check(len(result) <= 10, "Exceeded raw budget")
            for item in result:
                check(item["user_id"] == uid, "Cross-identity result")
                ix = item["metadata"]["offset"]
                check(0 <= ix < len(texts), "Unknown source")
                if not args.infer:
                    check(texts[ix] == item["memory"], "Incorrect source")
                if ix not in ranked:
                    ranked.append(ix)
            query_stats.append(dict(notes=len(result), unique=len(ranked), ms=round(ms, 3)))
            dense = (matrix @ np.asarray(embeddings.embed(query, "search"), dtype=np.float32)).tolist()
            lex = bm25(query, list(texts))
            predictions.append({"mem0": ranked, "dense": order(dense)[:10], "bm25": order(lex)[:10],
                                "rrf": order(rrf(dense, lex))[:10]})
        check(len(meter.rows) == len(texts) * int(args.infer), "Unexpected reader activity")
        check(all(r["http"] == 200 for r in meter.rows), "Incomplete HTTP")
        return dict(writes=writes, write_ms=timings, warnings=logger.counts - old_counts,
                    write_failures=failures, requests=meter.rows, search=query_stats, predictions=predictions,
                    seconds=round(time.perf_counter() - tick, 3))
    finally:
        client.close()
        memory.vector_store.client.close()
        memory.db.close()


def report(complete, goals):
    from protocol_metrics import evaluate, summary
    data, counts = {}, Counter()
    for run, truth in zip(complete, goals, strict=True):
        counts.update(dict(turns=len(run["writes"]), writes=sum(run["writes"]),
                           stored=sum(x > 0 for x in run["writes"]), calls=len(run["requests"]),
                           input=sum(r["input"] for r in run["requests"]), output=sum(r["output"] for r in run["requests"]),
                           failures=sum(run["write_failures"].values())))
        for target, preds in zip(truth, run["predictions"], strict=True):
            for name, ranking in preds.items():
                data.setdefault(name, []).append(evaluate(target, ranking, locomo=True))
    return dict(counts=counts, results={name: dict(
        overall=summary(items), blocks={b: summary([r for r in items if r["block"] == b])
                                      for b in sorted({r["block"] for r in items})})
        for name, items in data.items()})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for opt in ("data", "encoders", "stopwords", "out"):
        cli.add_argument("--" + opt, required=True, type=Path)
    cli.add_argument("--blocks", choices=(2, 10), type=int, default=2)
    cli.add_argument("--server", type=Path)
    cli.add_argument("--model", type=Path)
    cli.add_argument("--infer", action="store_true")
    cli.add_argument("--smoke", action="store_true")
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    if args.infer != bool(args.model and args.server):
        cli.error("Use --infer together with --model and --server")
    if args.out.resolve().is_relative_to(HERE.parent):
        cli.error("Use a separate experiment cache")
    ready(args.stopwords)
    check(all(metadata.version(k) == v for k, v in VERSION.items()), "Environment version mismatch")
    signature = dict(packages=VERSION, upstream=FILES, bm25=REV, experiment=file_sha(__file__),
                     infer=args.infer, smoke=args.smoke, blocks=args.blocks, data=file_sha(args.data),
                     local={k: file_sha(HERE / k) for k in ("ranking.py", "encoders.py", "encoders.json",
                            "public_data.py", "protocol_metrics.py", "mem0_cache.py", "local_endpoint.py")})
    if args.infer:
        signature.update(server=file_sha(args.server), model=file_sha(args.model), seed=1729, temperature=0,
                         max_tokens=1000)
    args.out.mkdir(exist_ok=True, parents=True)
    ident = args.out / "settings.json"
    if args.resume:
        check(json.loads(ident.read_text()) == signature, "Invalid resume")
    else:
        check(not any(args.out.iterdir()), "Choose a new destination")
        atomic(ident, signature)
    logging.getLogger().handlers.clear()
    logger = LogCounts()
    logging.getLogger().addHandler(logger)
    trial_runs, truth = [], []
    endpoint = serve(args.server, args.model, threads=2) if args.infer else nullcontext(
        ("http://127.0.0.1:1/v1", "local-only", None))
    with tempfile.TemporaryDirectory(prefix="isolated-mem-") as scratch, endpoint as (url, key, _):
        denied = isolate(scratch, args.stopwords, url)
        import mem0
        from mem0.memory.telemetry import MEM0_TELEMETRY
        check(not MEM0_TELEMETRY, "Telemetry active")
        lib = Path(mem0.__file__).resolve().parent
        for name, sha in FILES.items():
            check(file_sha(lib / name) == sha, "Upstream file mismatch: " + name)
        from encoders import Encoder, BGE_EN
        encoder = Encoder(args.encoders, BGE_EN, 2)
        if args.smoke:
            dataset = [(("Lee plays the harp.", "Ravi prefers hiking.", "Lee has a performance on Monday."),
                        ("What instrument does Lee play?", "Who prefers hiking?"), [])]
        else:
            dataset = list(records(args.data))[:args.blocks]
        for i, (texts, questions, goals) in enumerate(dataset):
            path = args.out / f"block-{i:02d}.json"
            if not path.exists():
                with tempfile.TemporaryDirectory(dir=scratch) as home:
                    run = trial(Path(home), texts, questions, args, url, key, encoder, logger, args.out)
                    gc.collect()
                atomic(path, run)
            trial_runs.append(json.loads(path.read_text()))
            truth.append(goals)
        check(not denied, "Attempted nonlocal connection")
        if args.smoke:
            print("Synthetic check", trial_runs[0]["writes"], trial_runs[0]["predictions"][0], logger.counts)
        else:
            results = report(trial_runs, truth)
            results.update(settings=signature, blocked_connections=denied)
            atomic(args.out / "summary.json", results)
            print(results["counts"], {n: s["overall"]["all10"] for n, s in results["results"].items()})


if __name__ == "__main__":
    main()
