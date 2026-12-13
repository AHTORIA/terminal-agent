"""R18. Balanced display replay for the pinned synthetic developer roster only."""
import argparse
import json
import os
from pathlib import Path

# Keep local matrix products single-threaded.
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

from counterexample import single_case, witness
from dev_source import REV, load_dev

I, J = np.triu_indices(6, 1)
# Delete (0,1), (2,3), (4,5); randomize the arm names for every arrival.
EDGES = np.stack((I, J), axis=1)[I // 2 != J // 2]
SEEDS = range(100, 132)
DELTAS = (("own", "other"), ("own", "pool"), ("own", "same_type"), ("blend", "pool"))


def replay(source_prefix, seed):
    """Expose just one win/loss per question, under a non-adaptive random design."""
    n = len(source_prefix)
    if source_prefix.shape != (n, 12, 6, 6):
        raise ValueError("Replay expects only the first half of each visit")
    rng = np.random.Generator(np.random.PCG64(seed))
    arms = rng.permuted(np.tile(np.arange(6), (n, 1)), axis=1)
    order = rng.permuted(np.tile(np.arange(12), (n, 1)), axis=1)
    pairs = arms[np.arange(n)[:, None, None], EDGES[order]]
    pairs = rng.permuted(pairs, axis=2)
    rows = np.arange(n)[:, None]
    left, right = pairs[..., 0], pairs[..., 1]
    shown = source_prefix[rows, np.arange(12), left, right]
    choices = rng.random((n, 12)) < shown
    winners = np.where(choices, left, right)
    losers = np.where(choices, right, left)
    result = np.zeros((n, 6, 6), dtype=np.int64)
    result[rows, winners, losers] = 1
    return result


def predict(counts):
    """Pair forecasts from visible events only. No scoring table, identity, or template."""
    odds = (1 + counts.sum(axis=2)) / (1 + counts.sum(axis=1))
    own = odds[:, I] / (odds[:, I] + odds[:, J])
    other = counts.sum(axis=0) - counts
    pool = (1 + other[:, I, J]) / (2 + other[:, I, J] + other[:, J, I])
    return {"coin": np.full_like(own, .5), "own": own, "pool": pool, "blend": (own + pool) / 2}


def losses(predictions, target, types):
    """Compute expected Brier for repeated forecasts. Types enter only the audit."""
    if target.shape != (len(types), 12, 6, 6):
        raise ValueError("The scorer expects only the last twelve questions")
    # The forecast is constant over new questions. Brier expectation is affine in p.
    p = target[:, :, I, J].mean(axis=1)
    scores = {
        name: np.mean(p * (1 - q) ** 2 + (1 - p) * q ** 2, axis=1)
        for name, q in predictions.items()
    }
    q = predictions["own"]
    # B[i,j] gives arrival i's expected loss using arrival j's 12 observed outcomes.
    b = p.mean(axis=1)[:, None] + (q ** 2).mean(axis=1) - 2 * (p @ q.T) / len(I)
    exclude_self = ~np.eye(len(types), dtype=bool)
    matched = types[:, None] == types[None, :]
    for name, mask in (("other", exclude_self), ("same_type", exclude_self & matched),
                       ("other_type", ~matched)):
        if not mask.any(axis=1).all():
            raise ValueError("Missing donor comparison")
        scores[name] = (b * mask).sum(axis=1) / mask.sum(axis=1)
    return scores


def rounded(x):
    return round(float(x), 9)


def summarize(rollouts, types):
    tags = np.unique(types)
    scores = {k: np.stack([row[k] for row in rollouts]) for k in rollouts[0]}
    per_type = {k: np.stack([v[:, types == t].mean(axis=1) for t in tags], axis=1)
                for k, v in scores.items()}
    macro = {k: v.mean(axis=1) for k, v in per_type.items()}
    deltas = {}
    for first, second in DELTAS:
        delta = macro[first] - macro[second]
        diff = (per_type[first] - per_type[second]).mean(axis=0)
        deltas[f"{first}_minus_{second}"] = {
            "macro": rounded(delta.mean()),
            "seed_range": [rounded(delta.min()), rounded(delta.max())],
            "templates_lower": int((diff < 0).sum()),
        }
    return {
        "expected_brier_macro": {k: rounded(v.mean()) for k, v in macro.items()},
        "expected_brier_per_visit": {k: rounded(v.mean()) for k, v in scores.items()},
        "expected_brier_by_template": {
            f"T{t}": {k: rounded(v[:, index].mean()) for k, v in per_type.items()}
            for index, t in enumerate(tags)
        },
        "differences": deltas,
    }


def experiment(types, tables):
    runs = {"L": [], "J": []}
    for seed in SEEDS:
        predictions = predict(replay(tables["L"][:, :12], seed))
        for judge in runs:
            runs[judge].append(losses(predictions, tables[judge][:, 12:], types))
    return {
        "scope": "TutorDuel dev only, synthetic visits. No dates, absolute reactions or attribution labels.",
        "source_revision": REV,
        "seed_first_last": [SEEDS.start, SEEDS.stop - 1],
        "visits": len(types),
        "visits_by_template": {f"T{t}": int((types == t).sum()) for t in np.unique(types)},
        "unique_question_ids": int(tables["L"].shape[1] * len(types)),
        "sampled_choices_per_seed": len(types) * 12,
        "scoring_cells_per_judge": len(types) * 12 * len(I),
        "cross_judge": {f"L_to_{key}": summarize(rows, types) for key, rows in runs.items()},
        "unidentified_absolute_responses": {
            "proof_pair": single_case(),
            "whole_dev": {key: witness(table) for key, table in tables.items()},
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fetch", action="store_true", help="Download and check dev only, then exit")
    mode.add_argument("--check", type=Path, help="Check against a previous aggregate, offline")
    args = parser.parse_args()
    types, tables = load_dev(args.cache, fetch=args.fetch)
    if args.fetch:
        print("Verified the six pinned TutorDuel dev files.")
        return
    result = experiment(types, tables)
    if args.check:
        old = json.loads(args.check.read_text(encoding="utf-8"))
        if result != old:
            raise SystemExit("Aggregate differs. Rerun with no --check to inspect.")
        print("Reproduced the dev aggregate and exact witness.")
    else:
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
