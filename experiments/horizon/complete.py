"""Additive R11 holdout entry point for rows with no eligible history.

Keep all frozen sources, eligibility, raw predictions, denominators and the
original action score. A choice using options alone needs no past action.
"""
from pathlib import Path
from run import DEFAULT, launch, verify_sources, verify_aggregates
from source import corpus, encode, ensure_private, gate, load, parser, require, save, sha
import shortcut as lengths
from plan import collect


def reconcile(samples, keys, forecasts, baseline, scored):
    require(len(samples) == len(keys) == len(forecasts) == baseline["n"] == scored["n"],
            "Missing predictions")
    require(baseline["actors"] == scored["actors"], "People differ")
    gaps = []
    for i, (sample, key) in enumerate(zip(samples, keys)):
        row = forecasts[key]
        prediction = sample["selected"]["shortest"]
        if row["status"] == "ok":
            require(row["choices"]["shortest"] == lengths.LETTERS[prediction-1], "Different choice")
        else:
            require(row["status"] == "no_history" and not row["choices"], "Unexplained gap")
            gaps.append(dict(index=i, evolved=sample["evolved"], hit=sample["gold"] == prediction))
    for group in ("all", "evolved", "static"):
        a, b = baseline["by"][group], scored["by"][group]
        positions = {lengths.LETTERS[int(p)-1] if p != "0" else "!": n
                     for p, n in b["positions"].items()}
        require(a["n"] == b["n"] and a["gold_positions"] == positions, "Different labels")
        for method in ("bm25", "contrast", "recent", "current"):
            require(a["methods"][method]["correct"] == b["methods"]["action_"+method]["correct"],
                    "Different action score")
        subset = [row for row in gaps if group == "all" or row["evolved"] == (group == "evolved")]
        action = a["methods"]["shortest"]
        require(action["missing"] == len(subset), "Missing count differs")
        require(action["correct"] + sum(x["hit"] for x in subset) == b["methods"]["shortest"]["correct"],
                "Unexplained difference in shortest-option totals")
    return gaps


def main(args):
    gate(args.split, args.release_holdout)
    ensure_private(args.work)
    require(args.split == "holdout", "Use the frozen driver for development")
    verify_aggregates(DEFAULT, verify_sources())
    baseline = args.results / "holdout-actions.json"
    if not args.resume:
        launch(args, "source.py", "--low-memory")
        launch(args, "projection.py", "--out", args.results/"holdout-structure.json")
        launch(args, "plan.py")
        launch(args, "shift.py")
        launch(args, "score.py", "--out", baseline)
    params = args.data, args.work, args.split, args.release_holdout
    rows, predicted, digest = lengths.freeze_options(*params)
    samples, provenance = lengths.attach(*params, rows, predicted)
    forecasts = collect(args.work, corpus(*params[1:]), args.split)
    checked = load(baseline)
    require(checked["split"] == "holdout" and
            checked["provenance"]["forecasts"] == provenance["forecasts"] == sha(encode(forecasts)),
            "Forecast identity mismatch")
    result = lengths.summarize(samples)
    gaps = reconcile(samples, [row[-1] for row in rows], forecasts, checked, result)
    provenance.update(baseline=sha(encode(checked)), length_digest=digest, protocol=lengths.CONTRACT,
                      script=sha(Path(lengths.__file__).read_text(encoding="utf8")),
                      adapter=sha(Path(__file__).read_text(encoding="utf8")))
    save(args.results/"holdout-length.json", dict(**result, split="holdout", experiment="R11b-actions",
         prognosis="post-release reconciliation, option-only rule frozen", provenance=provenance,
         original_action_missing=gaps))
    print("All positions reconciled", gaps, result["length_test"], flush=True)
    launch(args, "shift.py", "--out", args.results/"holdout-shift.json")


if __name__ == "__main__":
    cli = parser()
    cli.add_argument("--results", type=Path, default=DEFAULT)
    cli.add_argument("--resume", action="store_true")
    main(cli.parse_args())
