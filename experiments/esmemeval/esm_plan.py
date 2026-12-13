"""Compute public ESM1 query-only scores using the locked PersonaMem-v2 ranker."""
from __future__ import annotations

import argparse
import json
import platform
import sys
from collections import defaultdict
from pathlib import Path

from esm_data import (RELEASE, SOURCE_SHA, SPLITS, compact, gate, iter_public, require,
                      sha, write_once)

EXP = Path(__file__).resolve().parents[1]
PM = EXP / "personamem"
sys.path.insert(0, str(PM))
from pm2_plan import (BGE_EN, CUTOFF, METHODS, Encoder, check_result, np, ordering,
                      rank_block)


def settings(root, split, unlock):
    gate(split, unlock)
    source = json.loads((root / split / "manifest.json").read_text(encoding="utf8"))
    files = (Path(__file__).resolve(), Path(__file__).with_name("esm_data.py"),
             PM / "pm2_plan.py", EXP / "ranking.py", EXP / "encoders.py", EXP / "encoders.json")
    return {
        "split": split, "membership": SPLITS[split], "release": RELEASE, "data_sha256": SOURCE_SHA,
        "public_sha256": source["queries_sha256"], "encoder": BGE_EN, "batch": 1, "threads": 2,
        "max_tokens": 512, "bm25_k1": 1.2, "bm25_b": 0.75, "rrf_offset": 60, "cutoff": CUTOFF,
        "ties": "later occurrence first", "pool": "all generated seeker turns, no deduplication",
        "uses_dates": "chronological tie-break only",
        "source_sha256_lf": {f.name: sha(f.read_text(encoding="utf8")) for f in files},
        "python": platform.python_version(), "numpy": np.__version__,
    }


def build(root, split, unlock, encoders, out, verify):
    config = settings(root, split, unlock)
    config_hash = sha(compact(config))
    if verify:
        require((out / "config.json").exists(), "No plan to check")
    else:
        write_once(out / "config.json", config)
    require(json.loads((out / "config.json").read_text(encoding="utf8")) == config, "Changed settings")
    groups = defaultdict(list)
    for key, query, history, dates in iter_public(root, split, unlock=unlock):
        groups[history, dates].append((key, query))
    require(len(groups) == (6 if split == "dev" else 12), "Unexpected number of user histories")
    scores, top, totals = {}, {}, defaultdict(float)
    encoder = None
    for n, ((history, _), questions) in enumerate(groups.items(), 1):
        key = sha("\n".join(k for k, _ in questions))[:20]
        path = out / "parts" / (key + ".json")
        if path.exists():
            result = json.loads(path.read_text(encoding="utf8"))
        else:
            require(not verify, "Partial plan")
            if encoder is None:
                encoder = Encoder(encoders, BGE_EN, threads=2, max_tokens=512)
            result = rank_block(history, questions, encoder)
            result.update(config=config_hash, checksum=sha(compact(result["scores"])))
            check_result(result, history, questions, config_hash)
            write_once(path, result)
        check_result(result, history, questions, config_hash)
        for qid, row in result["scores"].items():
            require(qid not in scores, "Duplicated question")
            scores[qid] = row
            top[qid] = {method: ordering(row[method])[:CUTOFF] for method in METHODS}
        for k, v in result.items():
            if k not in ("config", "scores", "checksum"):
                totals[k] += v
        print("Checked", n, "of", len(groups), flush=True)
    digests = {}
    for filename, data in (("scores.json", scores), ("top5.json", top)):
        if not verify:
            write_once(out / filename, data)
        digests[filename] = sha((out / filename).read_bytes())
        require(digests[filename] == sha(compact(data) + "\n"), "Mismatched export")
    manifest = {"configuration": config, "people": len(groups), "export_sha256": digests,
                "totals": {k: round(v, 4) if k == "wall_seconds" else int(v) for k, v in totals.items()}}
    if not verify:
        write_once(out / "manifest.json", manifest)
    require(json.loads((out / "manifest.json").read_text(encoding="utf8")) == manifest, "Changed manifest")
    return manifest


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--split", choices=sorted(SPLITS), default="dev")
    cli.add_argument("--release-holdout", action="store_true")
    cli.add_argument("--encoders", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--verify-only", action="store_true")
    args = cli.parse_args()
    r = build(args.data, args.split, args.release_holdout, args.encoders, args.out, args.verify_only)
    print(r["totals"], r["export_sha256"])
