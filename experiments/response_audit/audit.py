"""R29. Post-hoc diagnostics from *scored* R27B predictions, no original text."""
from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
import hashlib
from itertools import product
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
SUMMARY = "eade3a0fe8cc0503df4f11559b2db74c02f7cbc53f81122a164d2bd126814808"
PRED = "57d1b078028f81e967ae904f227b50403b2bd0f9bcb34ff993e7cdfcb1e40abe"
GATES = ("orig_split", "paired_split")
WRITERS = ("orig_write/zero", "paired_write/zero", "bge_split/zero",
           "e5_split/zero", "mini_split/zero", "rerank_split/zero")
COLUMNS = (*GATES, "orig_direct", "paired_direct", "orig_flip", *WRITERS)
# 2*f(0)+f(1), in the fixed order no information, goal A, goal B.
TYPES = "AKRB"  # write A, keep, reverse, write B
TRUTH = (0, 0, 1, 1, 0, 1)


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def response(xs):
    check(len(xs) == 6 and all(type(x) is int and x in (0, 1) for x in xs), "expected six binary choices")
    return "".join(TYPES[2*a+b] for a, b in zip(xs[:3], xs[3:], strict=True))


def source(file, expected):
    blob = file.read_bytes().replace(b"\r\n", b"\n")
    check(hashlib.sha256(blob).hexdigest() == expected, "wrong source file")
    return json.loads(blob)


def extract(folder):
    """Reconstruct every post-recombination metric for all 60 methods."""
    m = source(folder/"summary.json", SUMMARY)
    pred = source(folder/"predictions.json", PRED)
    check(m["split"] == "holdout" and m["predictions"] == PRED, "wrong edition")
    check(len(pred) == 60 and pred.keys() == m["maps"].keys(), "incorrect inventory")
    start, size = m["original"]["all"]["n"], m["strict"]["all"]["n"]
    check((start, size) == (18000, 234), "wrong denominators")
    attr = sorted(k for k in m["strict"] if k.startswith("a/"))
    labels = [k for k in attr for _ in range(m["strict"][k]["n"])]
    check(len(labels) == size and len(attr) == 8, "attribute coverage")
    groups = {k: Counter() for k in attr}
    cells = {}
    for method, values in pred.items():
        check(len(values) == start + 6*size, "incomplete directions")
        rows = [tuple(values[i:i+6]) for i in range(start, len(values), 6)]
        codes = cells[method] = list(map(response, rows))
        correct = {k:0 for k in attr}
        for label, row, code in zip(labels, rows, codes, strict=True):
            check((row == TRUTH) == (code == "KAB"), "map inconsistency")
            correct[label] += int(row == TRUTH)
        correct["all"] = sum(correct.values())
        for k,count in correct.items():
            check(count == m["strict"][k]["correct"][method], "group score mismatch")
        for name, idx in dict(keep=(0,3), change=(2,4), affirm=(1,5), event=(1,2,4,5)).items():
            count = sum(all(row[i] == TRUTH[i] for i in idx) for row in rows)
            check(count == m["subgroups"][name][method], "subset mismatch")
        for name, idx in dict(none=(0,), event=(1,2)).items():
            hist = Counter(code[i] for code in codes for i in idx)
            check([hist[t] for t in TYPES] == m["maps"][method][name], "response mismatch")
    for i, label in enumerate(labels):
        groups[label][" ".join(cells[name][i] for name in COLUMNS)] += 1
    return dict(columns=list(COLUMNS), summary_lf=SUMMARY, predictions_lf=PRED,
                groups=groups, checked_methods=len(pred))


def substitute(gate, writer):
    check(set(gate) <= set("AKB") and set(writer) <= set("AB"), "ineligible swap")
    return "".join("K" if g == "K" else w for g,w in zip(gate, writer, strict=True))


def expand(bundle):
    check(bundle["columns"] == list(COLUMNS) and bundle["summary_lf"] == SUMMARY
          and bundle["predictions_lf"] == PRED, "wrong compact source")
    for label, hist in sorted(bundle["groups"].items()):
        for encoded, n in hist.items():
            row = dict(zip(COLUMNS, encoded.split(), strict=True))
            check(type(n) is int and n > 0 and all(len(code) == 3 and set(code) <= set(TYPES)
                  for code in row.values()), "bad response histogram")
            for gate in GATES:
                for writer in WRITERS:
                    row[gate + "@" + writer] = substitute(row[gate],row[writer])
            for g, w in zip(GATES, WRITERS[:2], strict=True):
                check(row[g+"@"+w] == row[g], "diagonal no longer reproduces frozen output")
            for w in WRITERS:
                row["oracle@"+w] = "K" + row[w][1:]
            for _ in range(n):
                yield label, row


def counts(codes):
    # Correct/reversed here classify the *direction pair*, not the function R.
    pairs = [code[1:] for code in codes if code[0]=="K" and set(code[1:]) <= set("AB")]
    writes = [(c, goal) for code in codes for c, goal in zip(code[1:], "AB") if c in "AB"]
    return dict(n=len(codes), keep=sum(code[0]=="K" for code in codes),
                both_active=len(pairs), aligned=pairs.count("AB"), opposed=pairs.count("BA"),
                same=len(pairs)-pairs.count("AB")-pairs.count("BA"),
                writes=len(writes), right=sum(c==goal for c,goal in writes))


def orbit(groups, quantity):
    """Reverse all write signs of an attribute together. Exact finite orbit, no iid groups."""
    pairs = []
    for c in groups.values():
        if quantity == "writes":
            pair = c["right"], c["writes"]-c["right"]
        else:
            pair = (c["aligned"], c["opposed"])
            if quantity == "macro":
                pair = tuple(Fraction(x,c["n"]*len(groups)) for x in pair)
        pairs.append(pair)
    observed = sum(p[0] for p in pairs)
    null = [sum(values) for values in product(*pairs)]
    return dict(observed=float(observed), mean=float(sum(null)/len(null)),
                at_least=sum(v>=observed for v in null), size=len(null),
                distinct=len(set(null)), informative=sum(a!=b for a,b in pairs))


def profiles(rows, key):
    labels = sorted({name for name, _ in rows})
    groups = {label: counts([r[key] for a,r in rows if a == label]) for label in labels}
    total = counts([r[key] for _,r in rows])
    return dict(total, coin_mean=total["both_active"]/4,
                orbits={s:orbit(groups,s) for s in ("joint","macro","writes")}, groups=groups)


def compare(rows, left, right):
    """Exploratory overlap: aggregate ties may conceal different correct groups."""
    cells = Counter()
    net = Counter()
    for a, row in rows:
        x, y = row[left] == "KAB", row[right] == "KAB"
        cells[x, y] += 1
        net[a] += int(x) - int(y)
    return dict(left=left, right=right, both=cells[True,True], neither=cells[False,False],
                left_only=cells[True,False], right_only=cells[False,True], left_minus_right=net)


def style_witness():
    """Fictional menus only. Move 'today' without changing the available drink."""
    menus = [(None, "Today, only coffee remains.", "Only tea remains today."),
             (None, "Only coffee remains today.", "Today, only tea remains.")]
    worlds = []
    for menu in menus:
        inputs = list(product((0, 1), menu))
        position = [x if s is None else int(not s.startswith("Today")) for x, s in inputs]
        literal = [x if s is None else int("tea" in s) for x, s in inputs]
        worlds.append(dict(position=response(position), literal=response(literal),
                           position_hits=sum(a == b for a,b in zip(position, TRUTH, strict=True))))
    return worlds


def counterexamples():
    """Three exact witnesses. No random sample, language model or retained profile."""
    # Same binary marginals under both interventions, incompatible latent joint laws.
    p0, p1 = Fraction(1,4), Fraction(3,4)
    mixtures = []
    for t in (max(0,p0+p1-1), min(p0,p1)):
        mass = [1-p0-p1+t,p1-t,p0-t,t]
        check(sum(mass)==1 and mass[2]+mass[3]==p0 and mass[1]+mass[3]==p1, "bad mixture")
        mixtures.append(list(map(str,mass)))
    # An ephemeral action override and permanent rewrite match all six actions.
    decisions = [(prior, prior if event is None else event)
                 for prior in (0,1) for event in (None,0,1)]
    current = [action for _, action in decisions]
    check(tuple(current) == TRUTH, "both policies succeed by construction")
    return dict(types=TYPES, marginals=[str(p0),str(p1)], two_joint_laws=mixtures,
                style=style_witness(),
                immediate=current, future_rewrite=current,
                future_override=[p for p,_ in decisions],
                future_differences=sum(x!=y for x,y in decisions))


def compute(bundle):
    rows = list(expand(bundle))
    check(len(rows) == 234 and len(bundle["groups"]) == 8, "bad compact denominator")
    methods = {name: profiles(rows, name) for name in rows[0][1]}
    primary = "paired_split"
    comparisons = [compare(rows, primary, k) for k in methods if k != primary and
                   not k.startswith("oracle@") and k not in WRITERS]
    comparisons.append(compare(rows, "orig_split", "paired_split@orig_write/zero"))
    return dict(witnesses=counterexamples(), methods=methods, overlaps=comparisons)


def crosscheck(summary, result):
    """Tie the 11 compressed columns to the original public per-attribute scores."""
    m = source(summary, SUMMARY)
    check(m["predictions"] == PRED and m["split"] == "holdout", "wrong predictions")
    for name in COLUMNS:
        d = result["methods"][name]
        for label, sub in {**d["groups"], "all": d}.items():
            ref = m["strict"][label]
            check(sub["n"] == ref["n"] and sub["aligned"] == ref["correct"][name],
                  "compressed counts disagree with group scores")
        check(d["keep"] == m["subgroups"]["keep"][name], "keep count mismatch")
        hist = m["maps"][name]["event"]
        check(d["writes"] == hist[0] + hist[3], "write count mismatch")


def once(path, data):
    with path.open("x",encoding="utf8",newline="\n") as f:
        json.dump(data,f,ensure_ascii=False,sort_keys=True,indent=2)
        f.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maps",type=Path,help="Optional exact scored R27B folder")
    parser.add_argument("--summary",type=Path,help="Cross-check 11 columns with the public summary")
    parser.add_argument("--export",type=Path,help="New directory for independent outputs")
    args = parser.parse_args()
    if args.maps:
        bundle = extract(args.maps)
    else:
        bundle = json.loads((HERE/"histograms.json").read_bytes())
    result = compute(bundle)
    if args.summary:
        crosscheck(args.summary, result)
    if args.export:
        args.export.mkdir(exist_ok=False)
        once(args.export/"histograms.json",bundle)
        once(args.export/"audit.json",result)
    else:
        check(json.loads((HERE/"histograms.json").read_bytes()) == bundle, "response counts mismatch")
        check(json.loads((HERE/"audit.json").read_bytes()) == result, "result mismatch")
    for name,d in result["methods"].items():
        print(name, "strict", d["aligned"], "opposed", d["opposed"], "iid mean", d["coin_mean"],
              "joint tail", d["orbits"]["joint"]["at_least"], "of", d["orbits"]["joint"]["size"])


if __name__ == "__main__":
    main()
