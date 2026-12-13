"""Independent accounting for CF-01 and explicitly post-hoc diagnostics.

Predictions are read from the cloud scorer's locally regenerated trajectories.
The audit replays only the common published policy when measuring new ablations.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import io
import json
import random

from integrity import require, sha

SPLITS = {"dev": (731, 64), "seal": (22037, 200), "ood": (91571, 200)}
METHODS = "ask last pool exact F0 noRisk F1 F1noRisk decay near hybrid".split()
ACTIONS = set("LRA")
FIELDS = ("split,policy,group,n,correct,accuracy,good_act,wrong_act,ask,veto_violation,"
          "vs_exact,lo95,hi95").split(",")


def summary(records):
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\r\n")
    writer.writerow(FIELDS)
    for split in SPLITS:
        require(list(records[split]) == METHODS, "Policy order drift")
        for policy, groups in records[split].items():
            for name, row in groups.items():
                if name != "vs_exact":
                    interval = groups["vs_exact"] if name == "all" else ("", "", "")
                    writer.writerow([split, policy, name, *[row[k] for k in FIELDS[3:10]], *interval])
    return output.getvalue().encode("utf8")


def interval(deltas):
    """Paired resampling, preserving each synthetic person's 60 decisions together."""
    n = len(deltas)
    rng = random.Random(431)
    values = sorted(sum(rng.choices(deltas, k=n)) / n for _ in range(4000))
    return [sum(deltas) / n, values[99], values[3899]]


def groups(row):
    day, cell, menu, veto, temp, use = row["query"]
    yield "all"
    yield row["group"]
    yield "open" if use else "closed"
    yield f"menu{len(menu)}"
    if temp:
        yield "temporary"
    if veto:
        yield "veto"
    if row["delete"] is not None:
        yield "erase"
    if use and not veto and not temp:
        yield "free"


def increment(tally, action, gold):
    tally["n"] += 1
    tally["correct"] += int(action == gold)
    tally["ask"] += int(action == "?")
    tally["good_act"] += int(action in ACTIONS and action == gold)
    tally["wrong_act"] += int(action in ACTIONS and action != gold)


def check_seeds():
    batches = list(SPLITS.values()) + [(550000, 200), (650000, 200)]
    seeds = [seed + k for seed, n in batches for k in range(n)]
    require(len(seeds) == len(set(seeds)) == 864, "Overlapping actor seeds")
    return len(seeds)


def compare(trials, a, b):
    return interval([row[a] / 60 - row[b] / 60 for row in trials])


def deletion_probe(counts, removed, remaining, query, gold, actions):
    """Keep this deleted event for exactly one decision with all observed inputs fixed.

    This probes readout sensitivity, not normative utility. The actor's latent
    doubt and future draws could change if the whole world were resimulated.
    """
    from echo_f import Ledger
    day, cell, menu, veto, temp, use = query
    preserved = Ledger()
    for event in [removed, *remaining.values()]:
        if not event.private:
            preserved.add(event)
    kind = ("private" if removed.private else "comparison" if removed.lose else
            "risk_live" if removed.until > day else "risk_expired")
    counts["erased_" + kind] += 1
    if kind == "risk_live":
        possible = (use and not temp and cell == removed.cell and gold == removed.win
                    and not any(not e.lose and e.cell == cell and e.win == gold and e.until > day
                                for e in remaining.values()))
        counts["latent_doubt_gate_removed"] += int(possible)
    for method in ("F1", "exact", "near"):
        decision = preserved.decide(*query, method=method)
        changed = decision.action != actions[method]
        require(not changed or kind not in ("private", "risk_expired"), "Ineligible deletion had an effect")
        counts["read_if_retained_" + method] += int(removed.id in decision.read)
        counts["changed_" + method] += int(changed)


def recount(file, trajectory, cloud, actors_seen):
    from echo_f import Ledger, Event

    count = SPLITS[file.stem][1]
    # Upstream opens csv.writer's file in text mode. Windows may double CR.
    # Only the local intermediate trajectory is affected. Gold data and summary
    # are byte streams, never rewritten by this normalization.
    payload = trajectory.read_bytes().replace(b"\r\r\n", b"\r\n")
    reader = csv.DictReader(io.StringIO(payload.decode("utf8"), newline=""))
    require(reader.fieldnames == ["actor", "day", "target"] + METHODS, "Invalid trajectory columns")
    totals = defaultdict(Counter)
    slices = defaultdict(lambda: defaultdict(Counter))
    counts = Counter()
    deletions = Counter()
    trial = []
    lines = file.read_bytes().splitlines()
    require(len(lines) == count, "Actor count")
    private_checks = 0
    for i, encoded in enumerate(lines):
        digest = sha(encoded)
        require(digest not in actors_seen, "Repeated trajectory")
        actors_seen.add(digest)
        history, events, successes = Ledger(), {}, Counter()
        rows = json.loads(encoded)
        require(len(rows) == 60, "Incomplete trajectory")
        for j, item in enumerate(rows):
            line = next(reader)
            q = item["query"]
            day, cell, menu, veto, temp, use = q
            gold = item["label"] if use else "-"
            require((int(line["actor"]), int(line["day"]), line["target"]) == (i, 4*j, gold)
                    and day == 4*j, "Shifted turn")
            allowed = set(menu) - {veto}
            require((not use and gold == "-") or (use and gold in allowed | {"?"}), "Invalid target")
            if item["delete"] is not None:
                deleted = events.pop(item["delete"])
                history.erase(deleted.id)
                counts["delete_private"] += int(deleted.private)
                counts["delete"] += 1
            # Counterfactual at the same instant, with the deletion but before this turn's feedback.
            before = history.decide(*q)
            now = Ledger()
            event = Event(*item["event"]) if item["event"] else None
            if event:
                require((event.day, event.cell, event.id) == (day, cell, j), "Feedback order")
                events[j] = event
                if not event.private:
                    history.add(event)
                    now.add(event)
                else:
                    private_checks += 1
            # Never insert private events into the independent public ledger.
            current = history.decide(*q)
            require(current.action == line["F1"], "Private ablation/public replay disagrees")
            probe = events.get(item["probe"])
            expected = probe.win + probe.lose if probe and probe.lose and not probe.private else ""
            require(item["cite"] == expected, "Historical probe mismatch")
            if item["delete"] is not None:
                deletion_probe(deletions, deleted, events, q, gold, line)
            counts["cite_nonempty"] += bool(expected)
            counts["closed_nonempty_cite"] += bool(expected and not use)
            counts["closed"] += not use
            counts["temporary_veto_collision"] += bool(temp and temp == veto and use)
            counts["temporary_effective"] += bool(use and temp in allowed)
            counts["only_one_option"] += bool(use and len(allowed) == 1)
            counts["control_determined"] += bool(not use or temp in allowed)
            for policy in METHODS:
                pred = line[policy]
                if not use:
                    require(pred == "-", "Use disabled")
                elif temp in allowed:
                    require(pred == temp, "Temporary instruction lost")
                else:
                    require(pred in allowed | {"?"}, "Illegal choice")
                successes[policy] += pred == gold
                for group in groups(item):
                    increment(totals[policy, group], pred, gold)
            predictions = dict(F1=line["F1"], near=line["near"], exact=line["exact"], last=line["last"],
                               F1_prior=before.action, F1_now=now.decide(*q).action,
                               near_now=now.decide(*q, method="near").action)
            strata = ["all"]
            if use and not temp and not veto:
                strata.append("free")
                if not event or event.private:
                    strata.append("free_no_update")
                if event and event.lose and not event.private:
                    strata.append("free_compare")
                    if {event.win, event.lose} == set(menu):
                        strata.append("free_current_pair_is_menu")
                        counts["direct_current_winner_correct"] += event.win == gold
                eligible = [events[k] for k in current.read if events[k].lose]
                if eligible and max(e.day for e in eligible) < day - 40:
                    strata.append("free_all_relevant_pairs_older_than_40d")
            for method, prediction in predictions.items():
                if method not in METHODS:
                    successes[method] += prediction == gold
                for subset in strata:
                    increment(slices[subset][method], prediction, gold)
        trial.append(successes)
    require(next(reader, None) is None, "Extra trajectory records")
    for policy in METHODS:
        measured = {name: dict(v, accuracy=v["correct"] / v["n"], veto_violation=0)
                    for (k, name), v in totals.items() if k == policy}
        measured["vs_exact"] = compare(trial, policy, "exact")
        require(measured == cloud[policy], f"Independent count/interval mismatch for {policy}")
    counts["private_checks"] = private_checks
    pairs = [("F1", "near"), ("F1", "F1_now"), ("F1", "F1_prior"), ("near", "near_now")]
    return dict(actors=count, canonical_trajectory_sha256=sha(payload), counts=counts, strata=slices,
                deletion_sensitivity=deletions,
                posthoc_intervals={a + "_minus_" + b: compare(trial, a, b) for a, b in pairs})


def extra_actor(seed, shifted):
    """Recompute the selective baseline's confidence using the eligible ledger reads."""
    from echo_f import Event, Ledger
    from world import actor

    ledger = Ledger()
    events = {}
    for row in actor(seed, shifted):
        if row["delete"] is not None:
            ledger.erase(row["delete"])
            # A private observation may be sampled for deletion by the actor.
            # It was never accepted by this public ledger.
            events.pop(row["delete"], None)
        if row["event"]:
            event = Event(*row["event"])
            if not event.private:
                events[event.id] = event
                ledger.add(event)
        q = row["query"]
        day, cell, menu, veto, temp, use = q
        f, exact, near = [ledger.decide(*q, method=key) for key in ("F1", "exact", "near")]
        options = set(menu) - {veto}
        confidence = None
        if near.action in ACTIONS and temp not in options and len(options) >= 2:
            net, mass = dict.fromkeys(options, 0.), 0.
            for key in near.read:
                e = events[key]
                if e.lose:
                    weight = 2**((e.day-day)/24) * (4 if e.cell == cell else 1)
                    net[e.win] += weight
                    net[e.lose] -= weight
                    mass += weight
            ranked = sorted(net.values(), reverse=True)
            confidence = (ranked[0] - ranked[1]) / mass
        yield f.action, exact.action, near.action, confidence, row["label"] if use else "-"


def threshold():
    calibration = [(f, n, m) for seed in range(731, 795)
                   for f, _, n, m, _ in extra_actor(seed, False)]
    target = sum(f == "?" for f, _, _ in calibration)
    asked = sum(n == "?" for _, n, _ in calibration)
    margins = [m for _, _, m in calibration if m is not None]
    return min((abs(asked + sum(m < t/100 for m in margins) - target), t/100)
               for t in range(101))[1]


def secondary(official):
    """Recheck CF-02. Then give near the exact simulated F1 ask count, post hoc.

    Only the post-hoc comparison knows the evaluation-wide budget. Ties use stream
    order. No target enters threshold selection, budget selection or tie breaking.
    """
    t = threshold()
    require(t == official["threshold"], "Wrong calibration")
    extra = {}
    for key, start in (("stable", 550000), ("shift", 650000)):
        rows = [row for seed in range(start, start+200) for row in extra_actor(seed, key == "shift")]
        require(len(rows) == 12000, "Incorrect CF-02 turn count")
        margins = sorted((m, j) for j, (_, _, _, m, _) in enumerate(rows) if m is not None)
        gap = sum((f == "?") - (n == "?") for f, _, n, _, _ in rows)
        require(0 < gap < len(margins), "Infeasible ask budget")
        extra_asks = {j for _, j in margins[:gap]}
        boundary = margins[gap - 1][0]
        counts, detail = Counter(), defaultdict(Counter)
        differences = [0] * 200
        for j, (f, x, n, m, y) in enumerate(rows):
            selective = "?" if m is not None and m < t else n
            matched = "?" if j in extra_asks else n
            for name, a in [("F", f), ("exact", x), ("near", n), ("select", selective),
                            ("matched", matched)]:
                increment(detail[name], a, y)
                if name != "matched":
                    counts[name + "_ask"] += a == "?"
                    counts[name + "_correct"] += a == y
                    counts[name + "_wrong"] += a in ACTIONS and a != y
                    counts[name + "_cost"] += (a != y) * (.25 if a == "?" else 1)
            counts["repair"] += f == y and x != y
            counts["harm"] += x == y and f != y
            differences[j//60] += int(f in ACTIONS and f != y) - int(selective in ACTIONS and selective != y)
        restored = dict(counts, wrong_delta=interval([v / 60 for v in differences]))
        require(restored == official[key], "CF-02 independent reconstruction mismatch")
        require(detail["F"]["ask"] == detail["matched"]["ask"], "Ask budget changed")
        extra[key] = dict(rows=detail, added_asks=gap,
                          ties_at_boundary=sum(value == boundary for value, _ in margins),
                          ties_selected=sum(value == boundary for value, _ in margins[:gap]))
    return extra
