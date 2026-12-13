"""R11 post-forecast metrics. This is the only module that reads HorizonBench labels."""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import time
import psutil

from source import HERE, LETTERS, SHARDS, corpus, encode, ensure_private, index, load, parquet, parser, require, save, sha
from plan import collect
from actions import READER
import numpy as np

SEED, B = 1729, 10000
TARGETS = ("correct_letter", "distractor_letter", "has_evolved", "generator")


def label_rows(data, work, split, release, rows, records):
    """Only whitelisted scalars enter Python. No preference values, domains or trajectories."""
    meta = index(data, split, release)
    require(meta == load(work / split / "index.json"), "Changed allocation")
    by_key = {r["key"]: r for r in rows}
    require(records.keys() <= by_key.keys(), "Different partition")
    result = []
    for name, part in zip(SHARDS, meta["parts"], strict=True):
        pf = parquet(data / "horizon" / name)
        table = pf.read(columns=list(TARGETS), use_threads=False)
        for pos in part:
            key = pos["key"]
            if key not in records:
                continue
            row = by_key[key]
            require(row["actor"] == pos["actor"], "Wrong actor")
            gold, old, evolved, g = [table.column(k)[pos["row"]].as_py() for k in TARGETS]
            require(isinstance(evolved, bool), "Nonbinary change label")
            options = row["options"]
            letters = tuple(LETTERS[:len(options)])
            offered = gold in letters
            duplicates = len(options) != len(set(options))
            copies = options.count(options[letters.index(gold)]) if offered else 0
            rec = records[key]
            result.append(dict(actor=row["actor"], gen=g, gold=gold if offered else "!", evolved=evolved,
                               old=old if old in letters else "?", present=old in letters, duplicate=duplicates,
                               m=len(options), copies=copies, future=rec["timeline"]["future"] > 0,
                               same=rec["timeline"]["same"] > 0, status=rec["status"], pred=rec["choices"]))
    require(len(result) == len(records), "Missing paired observations")
    return result


def number(x):
    return round(float(x), 8) if x is not None and np.isfinite(x) else None


def rate(x, denominator):
    return number(x / denominator) if denominator > 0 else None


def dist(values):
    if len(values) == 0:
        return dict(n=0)
    a = np.asarray(values, dtype=float)
    return dict(n=len(a), total=number(a.sum()), min=number(a.min()), mean=number(a.mean()),
                median=number(np.median(a)), p95=number(np.percentile(a, 95)), max=number(a.max()))


def counts(v):
    return {str(k): int(z) for k, z in sorted(Counter(v).items())}


def estimates(v):
    finite = v[np.isfinite(v)]
    return [number(q) for q in np.percentile(finite, (2.5, 97.5))] if len(finite) else [None, None]


class Cluster:
    """One common set of stratified person draws for numerator and denominator of every contrast."""
    def __init__(self, samples, n=B):
        gen = {}
        for r in samples:
            require(gen.setdefault(r["actor"], r["gen"]) == r["gen"], "Shared actor across generators")
        strata = defaultdict(list)
        for who, g in gen.items():
            strata[g].append(who)
        flat = [who for g in sorted(strata) for who in sorted(strata[g])]
        actors = {who: i for i, who in enumerate(flat)}
        self.id = np.array([actors[r["actor"]] for r in samples])
        self.k = len(flat)
        self.weight = np.zeros((n, len(flat)))
        rng = np.random.default_rng(SEED)
        offset = 0
        for g in sorted(strata):
            x = len(strata[g])
            self.weight[:, offset:offset+x] = rng.multinomial(x, np.full(x, 1/x), size=n)
            offset += x

    def grouped(self, values):
        return np.bincount(self.id, weights=values, minlength=self.k)

    def interval(self, values, mask):
        v = self.grouped(values*mask)
        d = self.grouped(mask)
        ok = d > 0
        denom = self.weight @ d
        numer = self.weight @ v
        nz = denom > 0
        left = d.sum()-d[ok]
        diff = v[ok] / d[ok]
        one_out = (v.sum()-v[ok])[left > 0] / left[left > 0]
        return dict(diff=rate(v.sum(), d.sum()), ci95=estimates(numer[nz]/denom[nz]), draws=int(nz.sum()),
                    macro=number(diff.mean()) if len(diff) else None,
                    person_win=int(np.sum(diff > 0)), person_tie=int(np.sum(diff == 0)),
                    person_loss=int(np.sum(diff < 0)),
                    leave_person_out=[number(one_out.min()), number(one_out.max())] if len(one_out) else None)


def diagnostic(got, outdated, answered, mask, has_old):
    n = int(mask.sum())
    right = int((got & mask).sum())
    errors = n-right
    chosen_old = int((outdated & mask).sum())
    eligible = mask & has_old
    eligible_n = int(eligible.sum())
    eligible_errors = int(((~got) & eligible).sum())
    return dict(correct=right, accuracy=rate(right, n), missing=int((mask & ~answered).sum()),
                old=chosen_old, old_per_item=rate(chosen_old, n), old_per_error=rate(chosen_old, errors),
                eligible_old_errors=eligible_errors, eligible_old_per_item=rate(chosen_old, eligible_n),
                eligible_old_per_error=rate(chosen_old, eligible_errors))


def evaluate(samples, reader_run=False, n_replicates=B):
    cluster = Cluster(samples, n_replicates)
    def col(name):
        return np.array([r[name] for r in samples])
    evolved, m, repeated = col("evolved"), col("m"), col("duplicate")
    old, gold = col("old"), col("gold")
    eligible = evolved & col("present") & (gold != old) & (gold != "!")
    future, same, source = col("future"), col("same"), col("gen")
    good = (m == 5) & ~repeated
    generator = sorted(set(source.tolist()))
    masks = {"all": np.ones(len(samples), dtype=bool), "evolved": evolved, "static": ~evolved,
             "eligible": eligible, "clean5": good, "no_future_in_raw": ~future, "raw_has_future": future,
             "strict": good & ~future & ~same, "clean5_evolved": evolved & good,
             "strict_evolved": evolved & good & ~future & ~same, "duplicates": repeated,
             "non5": (m != 5)}
    for g in generator:
        masks["gen/" + g] = source == g
        masks["evolved/" + g] = evolved & (source == g)
        masks["static/" + g] = ~evolved & (source == g)
    methods = sorted(set().union(*(r["pred"] for r in samples)))
    if reader_run:
        require(set(methods) == set(READER), "Missing trial conditions")
    for row in samples:
        require(set(row["pred"]) == set(methods) or row["status"] != "ok", "Incomplete forecaster")
        require(all(v in tuple(LETTERS[:row["m"]]) + ("",) for v in row["pred"].values()),
                "Invalid action")
    logits = {k: np.asarray([r["pred"].get(k, "") for r in samples]) for k in methods}
    for j, letter in enumerate(LETTERS):
        logits["fixed_" + letter] = np.where(m > j, letter, "")
    outcomes = {k: (v == gold, (v == old) & eligible, v != "") for k, v in logits.items()}
    report = {}
    for subset, mask in masks.items():
        n = int(mask.sum())
        em = eligible & mask
        chance = np.where(gold == "!", 0., 1/m)
        copied = col("copies")[mask]
        ideal = np.where(copied > 0, 1/np.maximum(copied, 1), 0)
        per_actor = cluster.grouped(mask)
        valid = per_actor > 0
        summary = dict(n=n, people=int(valid.sum()), by_m=counts(m[mask].tolist()),
                       eligible=int(em.sum()), gold_positions=counts(gold[mask].tolist()),
                       evolved_old_positions=counts(old[mask & evolved].tolist()),
                       chance=rate(chance[mask].sum(), n),
                       chance_old_eligible=rate((1/m[em]).sum(), em.sum()),
                       uniform_conditional=rate((1/m[em]).sum(), (1-1/m[em]).sum()),
                       uniform_per_error_mean=rate((1/(m[em]-1)).sum(), em.sum()),
                       duplicate_gold=int((copied > 1).sum()),
                       identical_text_expected_ceiling=rate(ideal.sum(), n), methods={})
        for name, (got, outdated, answered) in outcomes.items():
            info = diagnostic(got, outdated, answered, mask, eligible)
            by_actor = cluster.grouped(mask & got)
            info["actor_macro"] = number((by_actor[valid] / per_actor[valid]).mean()) if n else None
            summary["methods"][name] = info
        report[subset] = summary
    # Item-weighted accuracy differences, paired within the original test population.
    # Every status is included. Failing to reply is an error, not a successful abstention.
    pairs = {}
    a = outcomes["contrast"]
    for name, b in outcomes.items():
        if name == "contrast":
            continue
        by = {}
        groups = ("all", "evolved", "static", "eligible", "strict_evolved", "clean5_evolved")
        if name in ("bm25", "recent", "current"):
            groups += tuple(k for k in masks if k.startswith("evolved/"))
        for k in groups:
            mask = masks[k]
            delta = a[0].astype(int) - b[0].astype(int)
            win, lose = [int((mask & (delta == direction)).sum()) for direction in (1, -1)]
            by[k] = dict(**cluster.interval(delta, mask), win=win, loss=lose,
                         same_choice=int((mask & (logits["contrast"] == logits[name])).sum()))
        for k in ("eligible", "evolved"):
            by[k + "_old"] = cluster.interval(a[1].astype(int) - b[1].astype(int), masks[k])
        pairs[name] = by
    rules = {}
    if not reader_run:
        t = pairs["bm25"]
        def atleast(x, y):
            return x is not None and x >= y
        def positive(x):
            return x is not None and x > 0
        rules = dict(gain_at_least_3pp=atleast(t["evolved"]["diff"], .03),
                     lower_positive=positive(t["evolved"]["ci95"][0]),
                     static_loss_at_most_2pp=atleast(t["static"]["diff"], -.02),
                     old_unconditional_not_higher=t["evolved_old"]["diff"] is not None and
                                                    t["evolved_old"]["diff"] <= 0,
                     beats_no_age=positive(pairs["no_age"]["evolved"]["diff"]),
                     beats_no_spread=positive(pairs["no_spread"]["evolved"]["diff"]),
                     beats_recent=positive(pairs["recent"]["evolved"]["diff"]))
        rules["supported"] = all(rules.values())
    return dict(n=len(samples), actors=cluster.k, seed=SEED, bootstraps=n_replicates, by=report,
                contrast_minus=pairs, preregistered=rules, invalid_gold=int((gold == "!").sum()),
                evolved_unavailable_old=int((evolved & ~col("present")).sum()),
                evolved_old_same_as_gold=int((evolved & (old == gold)).sum()),
                static_with_visible_old=int((~evolved & col("present")).sum()),
                statuses=counts(col("status").tolist()))


def budget(records):
    selected = [r["stats"] for r in records.values() if r["stats"]]
    names = sorted(set().union(*(r["characters"] for r in selected)))
    return dict(history_characters={k: dist([s["characters"][k] for s in selected]) for k in names},
                counts={k: dist([s[k] for s in selected]) for k in
                        ("eligible", "dates", "selected", "positive", "negative", "missing_followup")},
                discarded={k: dist([s["timeline"][k] for s in records.values()])
                           for k in ("future", "same", "bad")})


def local(rows, data, work, split, release, path):
    from local_reader import trial, validate
    ensure_private(path)
    require(path.resolve().is_relative_to((work/split).resolve()), "Use private trial folder")
    spec, order, _ = trial(data, work, split, release)
    binary, predictions = validate(path, spec, order)
    require(len(predictions) == len(order), "Incomplete local trial")
    predictions_by_key = defaultdict(dict)
    for r in predictions:
        predictions_by_key[r["key"]][r["method"]] = r["pred"]
    require(predictions_by_key.keys() == rows.keys(), "Different trial")
    for k, pred in predictions_by_key.items():
        rows[k] = rows[k] | {"choices": pred}
    resources = {}
    for method in READER:
        chosen = [r for r in predictions if r["method"] == method]
        stats = [r["request"] for r in chosen]
        resources[method] = dict(usage={k: dist([s[k] for s in stats if s.get(k) is not None])
                                         for k in ("input", "output", "ms")},
                                 wall_ms=dist([r["elapsed_ms"] for r in chosen]),
                                 http=counts([str(s.get("http")) for s in stats]),
                                 nonconforming=sum(not r["single_letter"] for r in chosen),
                                 errors=sum(bool(r["error"]) for r in chosen),
                                 available_logprobs=counts([len(r["logprobs"]) for r in chosen]))
    return dict(config=spec, binary=binary, requests_sha256=sha(path.read_bytes()), resources=resources)


def score(data, work, split, release, local_path=None):
    rows = corpus(work, split, release)
    records = collect(work, rows, split, bool(local_path))
    # Seal the already produced outputs before importing gold. No policy updates are made here.
    provenance = dict(source=load(work/split/"source.json"), policy=load(work/split/"policy.json"),
                      forecasts=sha(encode(records)), scorer=sha(Path(__file__).read_text(encoding="utf8")))
    if local_path:
        provenance["local"] = local(records, data, work, split, release, local_path)
    samples = label_rows(data, work, split, release, rows, records)
    result = evaluate(samples, bool(local_path))
    return dict(split=split, experiment="R11-reader" if local_path else "R11-actions",
                provenance=provenance, budget=budget(records), **result)


if __name__ == "__main__":
    cli = parser()
    cli.add_argument("--reader", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    begin = time.perf_counter()
    results = score(args.data, args.work, args.split, args.release_holdout, args.reader)
    save(args.out, results)
    print(args.split, results["n"], results["actors"], results["preregistered"])
    print("contrast - bm25 (evolved)", results["contrast_minus"]["bm25"]["evolved"])
    print("aggregate digest", sha(encode(results)), "elapsed", round(time.perf_counter()-begin, 3),
          "peak bytes", getattr(psutil.Process().memory_info(), "peak_wset", None))
