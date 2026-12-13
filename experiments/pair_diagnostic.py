"""R04S. Reuse the frozen four scores per edge, never relabel a primary selection."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from pair_rank import K, predict, select, unpack, Factorial
from pair_score import read_run, check_locomo, check_esm


def analyze(plan, counts):
    frozen = predict(plan)
    _, unary, _, controls = unpack(plan, 1.)
    start = 1 + len(plan["unary"])
    slots = {i: j + start for j, i in enumerate(plan["edges"])}
    start += len(slots)
    bonuses = {k: {} for k in ("beat-double", "logit-gate", "joint-guard", "rotate")}
    for r, (i, a, b) in enumerate(plan["swaps"]):
        p = controls[i]
        z = plan["logits"]
        raw = Factorial(z[slots[i]], *z[start + 3*r:start + 3*r + 3])
        weight = p.bonus()
        guard = max(0., min(weight, p.observed - p.both_replaced))
        counts["matched"] += 1
        counts["interaction_positive"] += int(p.interaction > 0)
        counts["bonus_bounded"] += int(weight > 0.)
        counts["differs_from_positive_interaction"] += int(abs(weight - max(0., p.interaction)) > 1e-12)
        counts["bonus_without_positive_logit_interaction"] += int(weight > 0 and raw.interaction <= 0.)
        counts["bonus_without_beating_double"] += int(weight > 0 and p.observed <= p.both_replaced)
        bonuses["beat-double"][i] = guard
        bonuses["logit-gate"][i] = weight if raw.interaction > 0 else 0.
        bonuses["joint-guard"][i] = guard if raw.interaction > 0 else 0.
    if controls:
        keys = sorted(controls)
        bonuses["rotate"] = {i: controls[j].bonus() for i, j in zip(keys, keys[-1:] + keys[:-1], strict=True)}
    rank = lambda hits: sorted(hits, key=lambda i: (-unary[i], i))
    choices = {name: rank(select(unary, weights, K)) for name, weights in bonuses.items()}
    for k in ("bounded", "expanded", "interaction", "two-sided"):
        choices[k] = frozen[k]
    for name, hits in choices.items():
        counts["different_from_bounded/" + name] += int(set(hits) != set(choices["bounded"]))
    counts["queries"] += 1
    return choices


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("run", "data", "out"):
        cli.add_argument("--" + field, type=Path, required=True)
    cli.add_argument("--release-holdout", action="store_true")
    args = cli.parse_args()
    done, hashes, _ = read_run(args.run)
    track = done["settings"]["track"]
    choices = defaultdict(dict)
    counter = Counter()
    for file in hashes:
        panels = json.loads((args.run / file).read_text())["panels"]
        for qid, panel in panels.items():
            for name, hits in analyze(panel, counter).items():
                choices[name][qid] = hits
    if track == "locomo":
        sensitivity = check_locomo(args.data, choices)
    else:
        sensitivity = check_esm(args.data, choices, track[4:], args.release_holdout)
    obj = {"track": track, "counts": counter, **sensitivity}
    print(counter)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x", encoding="utf8", newline="\n") as f:
        json.dump(obj, f, allow_nan=False, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    main()
