"""No-label projection of the approved development run. CPU and local files only."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, replace
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
STAGE = REPO / "results/r14p/r14p-user_a-q4-v2-A.json"
STAGE_SHA = "fd5a759a1f750b1df3ded09c46328fcf7abff8c9a7251732fd9636c3ce1afe37"
RATING_SHA = ("e8453463081fa52b8bbcb95b5d238bf6d139ec6ab035c26f2bb73e1c3f3ded53",
              "a2cafb70b106df1564049535eff0019e8cd2ca53583e01a98e936723d83f20ee")
ARMS = ("facts", "fewshot", "ix_ievo_matrix", "ix_memrl_value", "ix_request",
        "k_advice", "k_advice_fast", "k_carry", "k_commit", "k_scope0", "last", "none", "point")
MODES = ("last", "k_advice_fast")
ORDERS = ("forward", "reverse")
KNOWN = ("professional", "personal")
SIGNS = ("accept", "reject")
ROUTES = ("primary", "same", "opposite", "pooled", "fill", "reported", *KNOWN)


def digest(x):
    return sha256(json.dumps(x, ensure_ascii=False, separators=(",", ":"),
                             sort_keys=True, allow_nan=False).encode()).hexdigest()


def fingerprint(path):
    return sha256(path.read_text(encoding="utf-8").encode()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def stage_projection(record):
    """Stage A's published container also has scores. Project the allowlist only."""
    require(sorted(record["algorithms"]) == list(ARMS), "Stage A arm allowlist mismatch")
    meta = record["run"]
    keep = ("code", "raw", "archive", "condition", "orders", "observer", "reader", "visible", "probe_sha")
    approved = {arm: {order: record["algorithms"][arm]["outcomes"][order]["digest"]
                      for order in ORDERS} for arm in ARMS}
    return {k: meta[k] for k in keep}, approved


def source(root):
    require(fingerprint(STAGE) == STAGE_SHA, "Unapproved stage A file")
    meta, approved = stage_projection(read(STAGE))
    require(meta["orders"] == list(ORDERS) and meta["observer"] == "anchored"
            and meta["reader"] == "menu" and len(meta["code"]) == 15, "Unexpected protocol")
    root = root.resolve()
    for key, expected in meta["code"].items():
        path = (root / key).resolve()
        require(root in path.parents and digest(path.read_text(encoding="utf-8")) == expected,
                "Use the exact frozen implementation matching stage A")
    sys.path.insert(0, str(root / "experiments/procedure_replay"))
    import interface as obs
    import focused
    import mempabench as mp
    for mod in (obs, focused, mp, obs.styles, sys.modules["core.credit_bounds"],
                sys.modules["core.disputed_style"]):
        require(root in Path(mod.__file__).resolve().parents, "Conflicting loaded implementation")
    require(mp.HASHES["user_a"] == meta["archive"] and mp.REVISION == meta["raw"]
            and mp.CONDITION == meta["condition"], "Wrong public archive")
    return obs, focused, mp, meta, approved


def ingest(root, run, api):
    obs, focused, mp, meta, approved = api
    require(run.name == "r14p-user_a-q4-v2", "Restricted to the named development run")
    sessions, probes = mp.load(root, actor="user_a")
    views = tuple(map(obs.compact, sessions))
    require(digest([obs.render(v) for v in views]) == meta["visible"] and
            digest([asdict(p) for p in probes]) == meta["probe_sha"], "Input projection drift")
    records = []
    for i, s in enumerate(views):
        row = read(run / "signals" / f"{i:03}.json")
        key, _, _, _ = focused.extract_call(s, meta["observer"])
        require(row["stage"] == "extract" and row["cap"] == 1 and row["key"] == digest(key),
                "Nonmatching extraction")
        records.append(focused.extract_reading(s, row["value"], meta["observer"]))
    require([asdict(r) for r in records] == read(run / "verified.json")["readings"],
            "Verified observation drift")
    actual = {}
    # The names are a fixed tuple. Never enumerate sibling run directories.
    for arm in ARMS:
        raw = read(run / arm / "predictions.json")
        require(raw["arm"] == arm and not raw["updates"] and
                set(raw["outcomes"]) == set(ORDERS), "Unexpected reader run")
        actual[arm] = {}
        for order in ORDERS:
            trial = raw["outcomes"][order]
            require(digest(trial) == approved[arm][order], "Published result digest mismatch")
            emitted = []
            for q, item in zip(probes, trial["choices"], strict=True):
                n = q.cutoff
                if arm == "none":
                    guide = obs.BASE
                elif arm in ("facts", "fewshot"):
                    facts = [r.fact for r in records[:n]] if arm == "facts" else None
                    guide = obs.retrieval(views[:n], q, facts=facts)
                else:
                    guide = obs.guide(obs.typed(records[:n], arm))
                p = q if order == "forward" else replace(q, options=q.options[::-1])
                key = focused.choose_call(p, guide, meta["reader"])[0]
                require(item["key"] == digest(key) and item["guide_sha"] == digest(guide)
                        and item["guide_chars"] == len(guide), "Guide or probe prefix drift")
                domain, choice = item["domain"], item["choice"]
                require(domain in (*obs.DOMAINS, None) and choice in (*p.options, None),
                        "Unrecognized reader output")
                emitted.append((domain, choice))
            actual[arm][order] = emitted
    # Recheck facts for provenance, then discard all fact text.
    return views, probes, tuple(replace(r, fact="") for r in records), actual


def copy_action(r):
    return replace(r, stance="accept") if r.usable and r.stance in SIGNS else r


def handoff(obs, views, records):
    """First marked action only. Missing or neutral proxy judgements stay missing."""
    raters = []
    keys = [(i, j) for i, view in enumerate(views) for j in range(len(obs.actions(view)))]
    for tag, expected in zip("ab", RATING_SHA):
        path = HERE.parent / "feedback_annotation" / f"rater_{tag}.json"
        require(fingerprint(path) == expected, "Unexpected review file")
        rows = read(path)
        require([(i, j) for i, j, *_ in rows] == keys and all(
            pol in ("+", "-", "?") and scope in obs.SCOPE and domain in obs.DOMAINS
            for _, _, pol, scope, domain in rows), "Incomplete feedback alignment")
        raters.append({(i, j): (pol, scope, d) for i, j, pol, scope, d in rows})

    channels = {k: [] for k in ("anchored", "common_original", "common_sign",
                                "common_domain", "common_both", "agreed_focus", "ungated_copy")}
    overlap, alignment = Counter(), Counter()
    for i, (v, r) in enumerate(zip(views, records, strict=True)):
        actions = obs.actions(v)
        channels["anchored"].append(r)
        masked = replace(r, reason="masked")
        for tag in channels:
            if tag != "anchored":
                channels[tag].append(masked)
        if not actions:
            require(not r.usable, "An explicit request needs separate handling")
            continue
        require((r.attribute, r.setting) == actions[0] and r.stance in SIGNS and
                r.scope != "temporary", "Unexpected observation type")
        channels["ungated_copy"][-1] = replace(r, reason="eligible", stance="accept")
        p, s, d = raters[0][i, 0]
        q, t, e = raters[1][i, 0]
        match = p == q and p in ("+", "-") and d == e and "temporary" not in (s, t)
        polarity = ({"-": "reject", "+": "accept", "?": "neutral"}[p]
                    if p == q else "disagree")
        overlap["focused"] += 1
        overlap["agree_polarity"] += p == q
        overlap["agree_known_polarity"] += p == q and p in ("+", "-")
        overlap["agree_domain"] += d == e
        if r.usable:
            alignment[r.stance, polarity] += 1
            overlap["eligible_same_reported_domain"] += d == e == r.domain
            overlap["eligible_agreed_domain"] += d == e
        if not match:
            continue
        sign = "accept" if p == "+" else "reject"
        channels["agreed_focus"][-1] = replace(r, reason="eligible", stance=sign, domain=d)
        if r.usable:
            channels["common_original"][-1] = r
            channels["common_sign"][-1] = replace(r, stance=sign)
            channels["common_domain"][-1] = replace(r, domain=d)
            channels["common_both"][-1] = replace(r, stance=sign, domain=d)
            overlap["common_same_sign"] += sign == r.stance
            overlap["common_same_domain"] += d == r.domain
    summary = dict(
        sessions=len(records), marked=len(keys), comparisons=dict(overlap),
        reasons=dict(Counter(r.reason for r in records)),
        binary_or_larger={label: dict(Counter(str(len(obs.SETTINGS[r.attribute]))
                              for r in records if r.usable and r.stance == label)) for label in SIGNS},
        polarity_against_proxy={a: {b: alignment[a, b] for b in (*SIGNS, "neutral", "disagree")}
                                for a in SIGNS},
        channels={key: dict(eligible=sum(v.usable for v in seq),
                            sign=dict(Counter(v.stance for v in seq if v.usable)),
                            domain=dict(Counter(v.domain for v in seq if v.usable)))
                  for key, seq in channels.items()})
    return channels, summary


def tables(obs, rows, probes, mode, pool=False):
    seq = [replace(r, domain="unclear") for r in rows] if pool else rows
    by_cutoff = {n: obs.typed(seq[:n], mode) for n in sorted({p.cutoff for p in probes})}
    return [{d: choice for (d, a), choice in by_cutoff[p.cutoff].items() if a == p.attribute}
            for p in probes]


def project(table, domain, route):
    if route == "same":
        return table.get(domain) if domain in KNOWN else None
    if route == "opposite":
        return table.get(KNOWN[1-KNOWN.index(domain)]) if domain in KNOWN else None
    if route in ("primary", "reported"):
        return project(table, domain, "same") or table.get("any")
    if route == "fill":
        return project(table, domain, "primary") or project(table, domain, "opposite")
    if route in KNOWN:
        return project(table, route, "primary")
    if route == "pooled":
        return table.get("any")
    raise ValueError("Unknown deterministic projection")


def direct(obs, probes, rows, mode, actual, *, main=False):
    """Store recommendations or None, never look at a reference answer."""
    table = tables(obs, rows, probes, mode)
    pooled = tables(obs, rows, probes, mode, pool=True) if main else []
    out = {"table": table}
    for order in ORDERS:
        out[order] = {}
        for route in ROUTES if main else ("primary", *KNOWN):
            use = pooled if route == "pooled" else table
            route_source = actual[mode if route == "reported" else "none"][order]
            out[order][route] = [project(t, d, route) for t, (d, _) in zip(use, route_source, strict=True)]
    return out


def cells(obs, probes, rows, actual):
    """Exact binary sign enumeration within separable domain/attribute keys.

    For every assignment, lock the complete vector of responses on that cell's
    probe prefixes. Cells that have no routed probe still consume rejection mass.
    """
    require(all(r.domain in KNOWN and r.stance in SIGNS for r in rows if r.usable),
            "Permutation factorization requires only two disjoint known domains")
    keys = sorted({(r.domain, r.attribute) for r in rows if r.usable})
    output = []
    for d, attr in keys:
        events = [(i, r) for i, r in enumerate(rows) if r.usable
                  and (r.domain, r.attribute) == (d, attr)]
        require(0 < len(events) <= 10, "Unexpected cell size")
        indices = {order: [j for j, (p, (domain, _)) in enumerate(zip(probes, actual["none"][order]))
                           if (domain, p.attribute) == (d, attr)] for order in ORDERS}
        requested = sorted({probes[j].cutoff for vec in indices.values() for j in vec})
        counts = Counter(r.setting for _, r in events if r.stance == "reject")
        sizes = Counter(r.setting for _, r in events)
        possibilities = []
        for signs in product(SIGNS, repeat=len(events)):
            altered = [(i, replace(r, stance=s)) for (i, r), s in zip(events, signs, strict=True)]
            rejected = Counter(r.setting for _, r in altered if r.stance == "reject")
            item = dict(reject=signs.count("reject"), same_action_counts=rejected == counts,
                        actual=all(r.stance == s for (_, r), s in zip(events, signs, strict=True)))
            for mode in MODES:
                values = {n: obs.typed([r for i, r in altered if i < n], mode).get((d, attr))
                          for n in requested}
                item[mode] = {order: [values[probes[j].cutoff] or actual["none"][order][j][1]
                                      for j in indices[order]] for order in ORDERS}
            possibilities.append(item)
        output.append(dict(domain=d, indices=indices, n=len(events), reject=sum(counts.values()),
                           strata=sorted([sizes[a], counts[a]] for a in sizes), variants=possibilities))
    return output


def confirm_cells(groups, actual, arms):
    for mode, order in product(MODES, ORDERS):
        direct = arms[mode]["anchored"]["observed"][order]["primary"]
        none = [choice for _, choice in actual["none"][order]]
        check = none[:]
        found = set()
        for group in groups:
            trial, = [trial for trial in group["variants"] if trial["actual"]]
            for j, value in zip(group["indices"][order], trial[mode][order], strict=True):
                require(j not in found, "Shared scoring cell")
                found.add(j)
                check[j] = value
        require(check == [a or b for a, b in zip(direct, none)], "Per-cell decomposition drift")


def freeze(root, run, snapshot):
    api = source(snapshot)
    obs, _, mp, meta, approved = api
    views, probes, rows, actual = ingest(root, run, api)
    variants, summary = handoff(obs, views, rows)
    arms, influences = {}, {}
    for mode in MODES:
        arms[mode], influences[mode] = {}, []
        for channel, seq in variants.items():
            observed = direct(obs, probes, seq, mode, actual, main=channel == "anchored")
            copies = direct(obs, probes, [copy_action(r) for r in seq], mode, actual,
                            main=channel == "anchored")
            arms[mode][channel] = {"observed": observed, "copy": copies}
        for i, r in enumerate(rows):
            if r.usable and r.stance == "reject":
                altered = list(rows)
                altered[i] = copy_action(r)
                impacts = direct(obs, probes, altered, mode, actual)
                influences[mode].append(impacts)
    groups = cells(obs, probes, rows, actual)
    confirm_cells(groups, actual, arms)
    summary["permutation"] = dict(cells=len(groups),
                                  local_sign_assignments=sum(len(c["variants"]) for c in groups))
    # Never write these internal payloads. Public output contains only aggregate
    # counts, checksums of complete collections and program versions.
    payload = dict(actual=actual, arms=arms, mutations=influences, cells=groups,
                   attributes=[p.attribute for p in probes], summary=summary)
    seal = dict(phase="development A", stage_sha256_lf=STAGE_SHA, archive=meta["archive"],
                code_digest=digest(meta["code"]), rating_sha256_lf=list(RATING_SHA),
                observer=meta["observer"], reader=meta["reader"],
                confirmed_reader_keys=len(ORDERS)*len(ARMS)*len(probes),
                controls_digest=digest(approved), payload_digest=digest(payload),
                primary_cases=len(mp.FINAL), earlier=len(mp.PRE),
                predictor_sha256_lf=fingerprint(Path(__file__)),
                protocol_sha256_lf=fingerprint(HERE / "PROTOCOL.md"),
                details_sha256_lf=fingerprint(HERE / "IMPLEMENTATION.md"))
    return payload, seal, mp


def cli():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--root", type=Path, required=True, help="approved public archive directory")
    args.add_argument("--run", type=Path, required=True, help="approved user_a V2 run directory")
    args.add_argument("--snapshot", type=Path, required=True, help="frozen implementation root")
    return args.parse_args()


if __name__ == "__main__":
    args = cli()
    _, seal, _ = freeze(args.root, args.run, args.snapshot)
    print(json.dumps(seal, sort_keys=True, indent=2))
