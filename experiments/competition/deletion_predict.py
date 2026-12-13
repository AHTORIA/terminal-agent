"""R09D. Predict all leave-one-date-out variants before loading evaluation labels."""
from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

from predict import (BGE_EN, Encoder, combine, fingerprints, gate, load, np, prepare, psutil,
                     read_cache, require, sha, threadpool_limits, train_bits, write_once)
from scipy.special import expit
from local_support import History
from person_folds import FAMILIES, kernels, solve

HERE = Path(__file__).resolve().parent
CONTRACT = "cb83aa9688b82f1e358eccf1aa42645a67e0e27d55a88047497f8953c97a7988"
MODELS = ("Qtext", "QG", "G", "P", "QP")
RAW = ("bge", "mean", "profile", "coverage", "P_max", "daily", "lse5", "lse20", "lse80")


def check_contract():
    require(sha((HERE / "DELETION.md").read_text(encoding="utf8")) == CONTRACT, "Changed R09D contract")


class RetainedVectors(Encoder):
    """Keep only separately encoded turns for each history until this process exits."""
    def __init__(self, root):
        super().__init__(root, BGE_EN, threads=1, max_tokens=512)
        self.turns = []

    def encode(self, texts, *, query=False, batch=1):
        z = super().encode(texts, query=query, batch=batch)
        if not query:
            self.turns.append(z)
        return z


def parameters(train, target, labels, original):
    """Factor the trained model into its *query-only* logit and new-history terms.

    No history-dependent test summary or scaling factor is kept in the intercept.
    This is important even when subtraction would be algebraically equivalent.
    """
    require(train.keys() == labels.keys() and train.keys().isdisjoint(target), "Non-training labels")
    tr, te = sorted(train), sorted(target)
    a, b = [train[k] for k in tr], [target[k] for k in te]
    gram = kernels(a, b)
    y = np.array([labels[k] for k in tr], dtype=float)
    offsets, weights, drift = {}, {}, []
    for name in MODELS:
        recipe = FAMILIES[name]
        coeff, intercept = solve(sum(gram[m][0] for m in recipe), y)
        query = np.full(len(te), intercept)
        for m in recipe:
            if m in ("L", "Q"):
                query += gram[m][1] @ coeff
            else:
                require(m in ("P", "G"), "Unexpected history dependency")
                values = np.asarray([f.numeric[m] for f in a], dtype=float)
                center, sd = values.mean(axis=0), values.std(axis=0)
                z = np.divide(values - center, sd, out=np.zeros_like(values), where=sd > 1e-12)
                # There is a sqrt(d) on both sides of the linear kernel.
                weight = z.clip(-5., 5.).T @ coeff / values.shape[1]
                weights[name] = m, center, sd, weight
        offsets[name] = dict(zip(te, query, strict=True))
        old = expit(sum(gram[m][1] for m in recipe) @ coeff + intercept)
        drift.extend(abs(v - original["rows"][k]["scores"][name]) for v, k in zip(old, te, strict=True))
    for k in te:
        p = apply(k, target[k].numeric, offsets, weights)
        drift.extend(abs(p[m] - original["rows"][k]["scores"][m]) for m in MODELS)
    require(max(drift) < 1e-8, "R09D does not reconstruct frozen R09 models")
    return offsets, weights, max(drift)


def apply(key, summaries, offsets, weights):
    probabilities = {}
    for name in MODELS:
        logit = offsets[name][key]
        if name in weights:
            m, center, sd, w = weights[name]
            values = np.asarray(summaries[m])
            z = np.divide(values - center, sd, out=np.zeros_like(center), where=sd > 1e-12)
            logit += z.clip(-5, 5) @ w
        probabilities[name] = float(expit(logit))
    return probabilities


def masked(history, q, words):
    """Only unmasked seeker-turn vectors and the current question enter here."""
    # Every dot product has identical operation order irrespective of history length.
    s = np.einsum("ij,j->i", history.x, q, optimize=False)
    residual = history.evidence(q, s)["P"]
    present = len(words & history.lexicon) / max(1, len(words))
    g = [s.mean(), s.std(), q @ history.u, present]
    p = history.summaries(residual)
    summary = dict(G=g, P=p)
    stats = dict(bge=s.max(), mean=g[0], profile=g[2], coverage=g[3], P_max=p[0],
                 daily=np.mean([s[d].mean() for d in history.days]))
    for beta in (5, 20, 80):
        stats[f"lse{beta}"] = np.log(np.exp(beta * s).mean()) / beta
    return summary, {k: float(v) for k, v in stats.items()}


def leave_day(texts, dates, vectors):
    values = np.asarray(dates)
    for day in np.unique(values):
        keep = np.flatnonzero(values != day)
        yield History([texts[i] for i in keep], [dates[i] for i in keep], vectors[keep])


def run(args):
    check_contract()
    split = args.split
    gate(split, args.release_holdout)
    require(args.release_holdout == (split == "holdout"), "Unexpected release flag")
    original = load(args.predictions)
    require(original["versions"] == fingerprints() and original["split"] == split, "Need matching frozen R09 run")
    encoder = RetainedVectors(args.encoders)
    dev, _, baseline = prepare(args.data, "dev", False, args.plan, args.r04, encoder)
    require(baseline == original["upstream"]["dev"], "Development upstream mismatch")
    if split == "dev":
        target = dev
    else:
        require(args.test_plan and args.test_r04, "Need corresponding held-out scores")
        encoder.turns.clear()
        target, _, upstream = prepare(args.data, split, True, args.test_plan, args.test_r04, encoder)
        require(upstream == original["upstream"][split] and set(dev).isdisjoint(target), "Wrong test groups")
    del_vectors = encoder.turns
    del encoder
    variants, drift = {}, []
    queries = read_cache(args.data, split, "queries", unlock=args.release_holdout)
    # Entire person blocks are never mixed at feature time. In particular, the
    # question terms below are those of the row under evaluation, not a bank.
    frozen = None
    if split == "holdout":
        train = combine(dev.values())
        frozen = parameters(train, combine(target.values()), train_bits(args.data, train), original)
    for block, vectors in zip(queries, del_vectors, strict=True):
        group = sha("\n".join(sorted(block["queries"])))[:16]
        who = target[group]
        require(set(who) == set(block["queries"]) and set(who).isdisjoint(variants), "Wrong group")
        if split == "dev":
            train = combine(part for name, part in dev.items() if name != group)
            frozen = parameters(train, who, train_bits(args.data, train), original)
        offsets, weights, err = frozen
        drift.append(err)
        rows = {k: {m: [] for m in MODELS + RAW} for k in who}
        for h in leave_day(block["history"], block["dates"], vectors):
            for key, r in who.items():
                words = {t[0] for t in r.counts[0] if len(t) == 1}
                summary, raw = masked(h, r.question, words)
                for m, val in (raw | apply(key, summary, offsets, weights)).items():
                    rows[key][m].append(val)
        variants.update(rows)
    require(variants.keys() == original["rows"].keys(), "Incomplete prediction panel")
    return dict(protocol=CONTRACT, version=sha(Path(__file__).read_text(encoding="utf8")),
                parent=sha(args.predictions.read_bytes()), split=split,
                confirmation_max_abs_error=max(drift),
                cases=sum(len(row["Qtext"]) for row in variants.values()), scores=variants)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for n in ("data", "plan", "r04", "encoders", "predictions", "out"):
        cli.add_argument("--" + n, type=Path, required=True)
    for n in ("test-plan", "test-r04"):
        cli.add_argument("--" + n, type=Path)
    cli.add_argument("--split", choices=("dev", "holdout"), default="dev")
    cli.add_argument("--release-holdout", action="store_true")
    args = cli.parse_args()
    start = perf_counter()
    with threadpool_limits(limits=1):
        result = run(args)
    print("variants", result["cases"], "sha256", write_once(args.out, result),
          "max reconstruction error", result["confirmation_max_abs_error"])
    print("elapsed seconds", round(perf_counter() - start, 3), "peak working set on Windows",
          getattr(psutil.Process().memory_info(), "peak_wset", None), "bytes")
