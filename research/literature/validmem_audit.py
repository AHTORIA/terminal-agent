"""Independent reconstruction of the archived ValidMem v1.1 main table, no model runs.

Fetches only the pinned public files by default. --local-root can point to a
read-only checkout of the matching MemFSM commit. No downloaded code runs unless
--check-author-script is explicitly selected. Raw examples never enter output.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import random
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


HERE = Path(__file__).resolve().parent
LOCK = HERE / "validmem_lock.json"
REPRO = "repro_v1_1_main_table"
BASE = "https://raw.githubusercontent.com/zhoushuo119-creator/MemFSM/"
REVIEWED_SCRIPT = "44a3b87f4166bb53f3e1b46251396d014bdae454"
BLOCKS = "ABC"
CONFIGS = "ABCDE"
SEED, DRAWS = 42, 10_000


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def blob(data):
    return hashlib.sha1(("blob %d\0" % len(data)).encode("ascii") + data).hexdigest()


def obtain(lock, root, local, check_script):
    manifest = {}
    for rel, expected in lock["git_blob_sha1"].items():
        path = (root / rel).resolve()
        check(path.is_relative_to(root) and "\\" not in rel, "Unsafe path in lock")
        if not check_script and rel.endswith(".py"):
            continue
        if local is not None:
            source = (local / rel).resolve()
            check(source.is_relative_to(local), "Unexpected local path")
            data = source.read_bytes()
        else:
            with urllib.request.urlopen(BASE + lock["commit"] + "/" + rel, timeout=45) as src:
                data = src.read(5_000_000)
        check(blob(data) == expected, f"Git object mismatch for {rel}")
        manifest[rel] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as target:
            target.write(data)
    return manifest


def verify_author(bundle):
    script = bundle / "code/v1_1_main_table.py"
    check(blob(script.read_bytes()) == REVIEWED_SCRIPT, "Unreviewed author script")
    subprocess.run(
        [sys.executable, "-B", "-I", "-S", "-X", "utf8", str(script)],
        check=True, timeout=45, cwd=bundle, stdout=subprocess.DEVNULL,
    )
    matches = {}
    for file in ("validmem_v1_1_main_table.json", "validmem_v1_1_main_table.md"):
        expected = (bundle / "expected_outputs" / file).read_text(encoding="utf8")
        observed = (bundle / "outputs" / file).read_text(encoding="utf8")
        matches[file] = expected == observed
    check(all(matches.values()), "Reconstructed author files differ")
    return matches


def by_id(rows):
    result = {row["id"]: row for row in rows}
    check(len(rows) == len(result), "Duplicate case ID")
    return result


def counts(hits, n):
    return {"hits": int(hits), "n": n, "percent": round(100.0 * hits / n, 2) if n else None}


def percentile(xs, p):
    h = p * (len(xs) - 1)
    i = math.floor(h)
    return xs[i] + (h - i) * (xs[math.ceil(h)] - xs[i])


def paired_ci(block_sums):
    """Percentile cluster bootstrap of the pooled case-weighted difference."""
    rng = random.Random(SEED)
    m = len(block_sums)
    values = []
    for _ in range(DRAWS):
        total = n = 0
        for i in rng.choices(range(m), k=m):
            delta, weight = block_sums[i]
            total += delta
            n += weight
        values.append(total / n)
    values.sort()
    return {
        "n_blocks": m,
        "percentile95_pp": [round(100 * percentile(values, p), 5) for p in (0.025, 0.975)],
    }


def clusters(meta):
    """Transitive closure of shared target, replaced or expired source IDs."""
    parent = {key: key for key in meta}

    def root(key):
        while key != parent[key]:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    owner = {}
    for key, row in meta.items():
        for field in ("ground_truth", "superseded_decoys", "expired_decoys"):
            for mid in row[field]:
                other = owner.setdefault(mid, key)
                parent[root(other)] = root(key)
    groups = defaultdict(list)
    for key in meta:
        groups[root(key)].append(key)
    return list(groups.values())


def paired_stats(scores, meta):
    ids = sorted(meta)
    delta = {key: int(scores["D"][key]) - int(scores["A"][key]) for key in ids}
    wins = sum(d > 0 for d in delta.values())
    losses = sum(d < 0 for d in delta.values())
    discord = wins + losses
    p_exact = min(1.0, 2 * sum(math.comb(discord, i) for i in range(min(wins, losses) + 1)) / 2**discord)
    groups = clusters(meta)
    return {
        "contrast": "D minus A archived correctness, not retrieval accuracy",
        "n": len(ids), "wins": wins, "losses": losses, "ties": len(ids) - discord,
        "delta_pp": round(100 * sum(delta.values()) / len(ids), 5),
        "mcnemar_exact_two_sided_unadjusted": p_exact, "seed": SEED, "bootstrap_replicates": DRAWS,
        "iid_cases": paired_ci([(d, 1) for d in delta.values()]),
        "shared_sources": paired_ci([(sum(delta[key] for key in g), len(g)) for g in groups]),
        "block_sizes": dict(sorted(Counter(map(len, groups)).items())),
    }


def evaluate(bundle):
    inputs = bundle / "inputs"
    data = read(inputs / "validmem_v1.1.json")
    expected = read(bundle / "expected_outputs/validmem_v1_1_main_table.json")
    metadata = by_id(data["cases"])
    original_e = by_id(read(inputs / "validmem_fsm.json")["per_case"])
    post = by_id(read(inputs / "validmem_eval_v1_1_per_case.json")["per_case"])
    replaced = {key for key in post if "E" in post[key]["configs"]}
    check(replaced == set(data["v1_1_changes"]["rewritten_ids"]), "Incorrect rewritten set")
    check(set(original_e) - set(post) == set(data["v1_1_changes"]["deleted_ids"]), "Incorrect QC diff")
    check(set(post) == set(metadata) and len(post) == 466, "Inconsistent row IDs")
    check(len(original_e) == 470 and set(post) <= set(original_e), "Incomplete E cache")
    valid_ids = {m["mem_id"] for m in data["memories"]}
    check(len(valid_ids) == 1393 == len(data["memories"]), "Inconsistent source IDs")

    scores, hits, author_e = defaultdict(dict), defaultdict(dict), {}
    for key, row in post.items():
        cfg = row["configs"]
        check(row["part"] == metadata[key]["part"] == original_e[key]["part"], "Part mismatch")
        for name in CONFIGS:
            if name == "E" and key not in replaced:
                check(row["E_ok"] == original_e[key]["E_ok"], "E correctness differs on unchanged case")
                ok = row["E_ok"]
                ranking = original_e[key]["retrieved"]
            else:
                ok = cfg[name]["correct"]
                ranking = cfg[name]["retrieved"]
            check(isinstance(ok, bool), "Expected Boolean outcome")
            check(set(ranking) <= valid_ids, "Unknown source ID in archived results")
            check(len(set(ranking)) == len(ranking), "Duplicate source in retrieval")
            scores[name][key] = ok
            hits[name][key] = set(ranking)
        # The authors substitute D's retrieved IDs on unchanged A and B.
        # The Part C metric has no retrieval component.
        author_e[key] = hits["E" if key in replaced else "D"][key]

    parts = {p: [k for k in metadata if metadata[k]["part"] == p] for p in BLOCKS}
    check(list(map(len, parts.values())) == [170, 196, 100], "Unexpected denominators")

    def clean(name, key, field, use_proxy):
        selected = author_e[key] if name == "E" and use_proxy else hits[name][key]
        return scores[name][key] and not selected.intersection(metadata[key][field])

    table = {}
    for name in CONFIGS:
        row = {f"Part_{p}": counts(sum(scores[name][k] for k in parts[p]), len(parts[p])) for p in BLOCKS}
        row["Overall"] = counts(sum(scores[name].values()), len(scores[name]))
        for p, label, source in (("A", "CRR_partA", "superseded_decoys"), ("B", "EAR_partB", "expired_decoys")):
            row[label] = counts(sum(clean(name, k, source, True) for k in parts[p]), len(parts[p]))
        exp = expected["table"][name]
        for metric, stat in row.items():
            lookup = metric.split("_part")[0]
            check(stat["percent"] == exp[metric], f"Percentage mismatch {name}/{metric}")
            check(stat["hits"] == exp["_counts"][lookup + "_correct"], f"Numerator mismatch {name}/{metric}")
            check(stat["n"] == exp["_counts"][lookup + "_n"], f"Denominator mismatch {name}/{metric}")
        table[name] = row

    e_sensitivity = {}
    for p in BLOCKS:
        keys = parts[p]
        unchanged = [k for k in keys if k not in replaced]
        e_stats = {
            "unchanged": len(unchanged), "rewritten": len(keys) - len(unchanged),
            "stored_intents_unchanged": dict(sorted(Counter(original_e[k]["q_type"] for k in unchanged).items())),
            "different_D_E_retrieved_set_unchanged": counts(
                sum(hits["D"][k] != hits["E"][k] for k in unchanged), len(unchanged)
            ),
        }
        if p in ("A", "B"):
            field = "superseded_decoys" if p == "A" else "expired_decoys"
            old = {k for k in keys if clean("E", k, field, True)}
            new = {k for k in keys if clean("E", k, field, False)}
            e_stats.update({
                "metric": "CRR" if p == "A" else "EAR", "with_D_proxy": counts(len(old), len(keys)),
                "with_E_cache": counts(len(new), len(keys)), "gained": len(new - old), "lost": len(old - new),
            })
        e_sensitivity[p] = e_stats

    # Descriptive source audit. Does not evaluate the generated language.
    correct = [k for k in metadata if metadata[k]["ground_truth"]]
    empty = [k for k in metadata if not metadata[k]["ground_truth"]]
    audit = {}
    for name in CONFIGS:
        recalled = {k for k in correct if hits[name][k].issuperset(metadata[k]["ground_truth"])}
        contaminated = {k for k in post if hits[name][k].intersection(
            metadata[k]["superseded_decoys"] + metadata[k]["expired_decoys"]
        )}
        audit[name] = {
            "all_gold_present": counts(len(recalled), len(correct)),
            "correct_answer_without_complete_gold": counts(
                sum(scores[name][k] for k in correct if k not in recalled), len(correct) - len(recalled)
            ),
            "wrong_answer_given_complete_gold": counts(sum(not scores[name][k] for k in recalled), len(recalled)),
            "superseded_or_expired_decoy": counts(len(contaminated), len(post)),
            "correct_answer_with_decoy": counts(sum(scores[name][k] for k in contaminated), len(contaminated)),
            "empty_gold_correct_answer": counts(sum(scores[name][k] for k in empty), len(empty)),
            "empty_gold_empty_retrieval": counts(sum(not hits[name][k] for k in empty), len(empty)),
            "retrieval_count_histogram": dict(sorted(Counter(len(s) for s in hits[name].values()).items())),
        }
    return {
        "status": "reproduced", "scope": "archived v1.1 correctness aggregation only",
        "comparison": "verified 30 percentages and 60 count fields against archived table",
        "official_aggregation": table, "paired": paired_stats(scores, metadata),
        "E_retrieval_sensitivity": e_sensitivity, "source_audit": audit,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-root", type=Path, help="Local upstream checkout for offline mode")
    parser.add_argument("--check-author-script", action="store_true",
                        help="Also run the exact reviewed public table script in a temporary folder")
    parser.add_argument("--out", type=Path, required=True, help="A new JSON file, not a directory")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose an unused output file")
    start = time.perf_counter()
    started = datetime.now(timezone.utc).isoformat()
    lock = read(LOCK)
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp).resolve()
        manifest = obtain(lock, root, args.local_root.resolve() if args.local_root else None, args.check_author_script)
        bundle = root / REPRO
        audit = evaluate(bundle)
        script_match = verify_author(bundle) if args.check_author_script else None
    log = {
        "upstream": lock["upstream"], "commit": lock["commit"], "python": platform.python_version(),
        "started_utc": started, "seconds": round(time.perf_counter() - start, 3),
        "local_inputs": args.local_root is not None, "author_files_match_normalized_newlines": script_match,
        "model_calls": 0, "input_fingerprints": manifest, "evaluation": audit,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as dest:
        json.dump(log, dest, indent=2, ensure_ascii=False)
        dest.write("\n")
    print(log["evaluation"]["comparison"])
    print(json.dumps(audit["paired"], indent=2))


if __name__ == "__main__":
    main()
