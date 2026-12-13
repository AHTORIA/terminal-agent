"""Post-hoc matched-pool diagnostic. See SECONDARY.md before interpreting these numbers."""
import argparse
import json
from pathlib import Path

from tutorduel import I, J, SEEDS, predict, replay, rounded
from dev_source import REV, load_dev
import numpy as np


def compare(counts, targets, types, chunk=25):
    own = predict(counts)["own"]
    total = counts.sum(axis=0)
    n = len(types)
    direct, reverse = counts[:, I, J], counts[:, J, I]
    p = {judge: a[:, :, I, J].mean(axis=1) for judge, a in targets.items()}
    result = {judge: {} for judge in p}
    for lo in range(0, n, chunk):
        i = np.arange(lo, min(lo + chunk, n))
        wins = total[I, J] - direct[i, None] - direct[None, :]
        losses = total[J, I] - reverse[i, None] - reverse[None, :]
        # Exclude the diagonal from every reduction. Also avoid evaluating a fictitious
        # pool that subtracts the same visit twice on that diagonal.
        wins[np.arange(len(i)), i] = losses[np.arange(len(i)), i] = 0
        pool = (1 + wins) / (2 + wins + losses)
        same = types[i, None] == types[None, :]
        distinct = i[:, None] != np.arange(n)[None, :]
        groups = {"same_type": distinct & same, "other_type": ~same}
        if any(not mask.any(axis=1).all() for mask in groups.values()):
            raise ValueError("Each visit requires both same- and different-template donors")
        forecasts = {
            "pool": pool,
            "blend_own": (pool + own[i, None]) / 2,
            "blend_donor": (pool + own[None, :]) / 2,
            "blend_coin": (pool + .5) / 2,
        }
        for judge, target in p.items():
            for method, q in forecasts.items():
                errors = ((1 - 2 * q) * target[i, None] + q * q).mean(axis=2)
                for group, mask in groups.items():
                    values = (errors * mask).sum(axis=1) / mask.sum(axis=1)
                    key = group, method
                    if key not in result[judge]:
                        result[judge][key] = np.empty(n)
                    result[judge][key][i] = values
    return result


def diagnostic(types, tables):
    targets = {k: v[:, 12:] for k, v in tables.items()}
    runs = [compare(replay(tables["L"][:, :12], seed), targets, types) for seed in SEEDS]
    m = np.bincount(types)
    same = int(np.dot(m, m - 1))
    stats = {
        "scope": "Post-hoc TutorDuel dev only. Shared pool excludes both arrivals.",
        "revision": REV,
        "ordered_pairs_per_seed": {"same_type": same, "other_type": len(types) * (len(types) - 1) - same},
        "seed_first_last": [SEEDS.start, SEEDS.stop - 1],
    }
    for judge in targets:
        out = stats["L_to_" + judge] = {}
        for group in ("same_type", "other_type"):
            data = {}
            for method in ("pool", "blend_own", "blend_donor", "blend_coin"):
                visits = np.stack([r[judge][group, method] for r in runs])
                data[method] = np.stack([visits[:, types == t].mean(axis=1) for t in np.unique(types)])
            delta = data["blend_own"] - data["blend_donor"]
            out[group] = {
                "expected_brier_macro": {k: rounded(x.mean()) for k, x in data.items()},
                "own_minus_donor_macro": rounded(delta.mean()),
                "own_minus_donor_seed_range": [rounded(delta.mean(axis=0).min()),
                                               rounded(delta.mean(axis=0).max())],
                "own_minus_donor_by_template": [rounded(x) for x in delta.mean(axis=1)],
            }
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args()
    result = diagnostic(*load_dev(args.cache))
    if args.check:
        if json.loads(args.check.read_text(encoding="utf-8")) != result:
            raise SystemExit("Donor diagnostic differs.")
        print("Reproduced the matched-pool diagnostic.")
    else:
        print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
