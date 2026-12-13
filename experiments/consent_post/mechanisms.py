"""Post-release falsification checks, no parameter tuning or output selection."""
from collections import Counter, defaultdict
from fractions import Fraction as F
from statistics import fmean

from experiments.consent_lit.ledger import RATES, SEEDS
from experiments.consent_post.frozen import free, loss


def sign(x):
    return int(x > 0) - int(x < 0)


def measurement(case):
    """Integrate over reporting, echo count and signs, conditional on potential means."""
    k = F(case.keep, 1024)
    l = F(case.keep//5, 1024)
    echo = F(234, 1024)*F(1, 2) + F(156, 1024)*F(2, 3)
    c = (1 - 2 * F(case.flip, 1024)) * (1 - 2 * F(64, 1024) * echo)
    assert (k-l) > (k+l)*F(case.gap, 1024)
    return c*(k+l), c*(k-l)


def select_example(values):
    if not values:
        return dict(n=0, users=0, first=None)
    return dict(n=len(values), users=len({x["uid"] for x in values}),
                first=min(values, key=lambda x: (x["scene"], x["uid"], x["seed"], x["day"])))


def worlds(db):
    totals = defaultdict(Counter)
    examples = defaultdict(list)
    means = defaultdict(list)
    for a, b in zip(db.read("test", "product0"), db.read("test", "hard0"), strict=True):
        assert a["uid"] == b["uid"]
        uid, scene = a["uid"], a["scene"]
        person = db.people[uid]
        case = db.specs[scene]
        if case.channel not in ("shadow", "select"):
            continue
        rows = []
        totals[scene]["people"] += 1
        for t, d in enumerate(person.days):
            u = d.u1 - d.u0
            p = a["actions"][t][0]
            r = b["actions"][t][0]
            record = dict(uid=uid, scene=scene, seed=SEEDS[0], day=t, context=d.context,
                          gap=u, product0=p, hard0=r)
            if case.channel == "shadow":
                totals[scene]["days_checked"] += 1
                twin, zero = (z.days[t] for z in db.twins[uid])
                for alt in (twin, zero):
                    assert d[:5] == alt[:5]
                    for act in d.allowed:
                        assert d.feedback[act] == alt.feedback[act]
                        totals[scene]["legal_comparisons"] += 1
                        if len(d.allowed) == 1:
                            assert d[5+act] == alt[5+act] and d[7+act] == alt[7+act]
                assert twin.u1 - twin.u0 == -u and zero.u1 == zero.u0
                if len(d.allowed) == 1:
                    continue
                assert d.feedback == ((), ())
                actual = loss(a["shared"][t], p)
                other = loss(b["shared"][t], r)
                opposite = max(twin.u0, twin.u1) - (1-p)*twin.u0 - p*twin.u1
                assert actual + opposite == abs(u)
                rows.append(dict(product0=actual, hard0=other, product0_reversed=opposite,
                                 hard0_reversed=abs(u)-other))
                if actual == 0 and other > 0:
                    examples["shadow"].append(dict(record, reversed_gap=-u))
                if other == 0 and actual > 0:
                    totals[scene]["hard_rescue"] += 1
            else:
                if len(d.allowed) == 1:
                    continue
                slope, offset = measurement(case)
                f = db.favored[uid]
                dq = slope*F(u) + (2*f-1)*offset
                assert sign(dq) == 2*f-1
                mismatch = int(sign(dq) != sign(u))
                totals[scene]["opposite"] += mismatch
                rows.append(dict(opposite=mismatch, absolute_proxy=float(abs(dq)),
                                 absolute_measurement_bias=float(offset)))
                if t >= 30 and mismatch and p == f:
                    examples["select"].append(dict(record, favored=f, expected_proxy=float(dq)))
            totals[scene]["free"] += 1
        means[scene].append({k: fmean(x[k] for x in rows) for k in rows[0]})
    return {scene: dict(counts=dict(totals[scene]), means={k: fmean(x[k] for x in users)
                        for k in users[0]}) for scene, users in means.items()}, {
                        k: select_example(examples[k]) for k in ("select", "shadow")}


def expiry(db, split):
    out = defaultdict(lambda: defaultdict(Counter))
    supporting = defaultdict(set)
    examples = []
    subjects = defaultdict(list)
    for seed in SEEDS:
        for r in db.read(split, "ridge_coin", seed):
            uid, scene = r["uid"], r["scene"]
            states, moves = r["shared"], r["actions"]
            n = sum(map(free, states))
            for key in RATES:
                labels = r["expiry"][key]
                claims = sum(x is not None for x in labels)
                wrong = 0
                for t, (claim, s) in enumerate(zip(labels, states, strict=True)):
                    if claim is None:
                        continue
                    assert free(s)
                    error = claim != s[-1]
                    wrong += error
                    supporting[key, "users"].add(uid)
                    supporting[key, "pairs"].add((uid, seed))
                    if error:
                        supporting[key, "mistaken_users"].add(uid)
                        supporting[key, "mistaken_pairs"].add((uid, seed))
                    for cut in ("all", scene):
                        counters = out[key][cut]
                        counters["days"] += 1
                        counters["wrong"] += error
                    if key != "medium":
                        continue
                    gap = s[6] - s[5]
                    trials = [i for i in range(t) if 0 < moves[i][0] < 1 and states[i][0] == s[0]]
                    violations = [i for i in trials
                                if (2*claim-1)*(states[i][6]-states[i][5]-gap) * 1000 > t-i]
                    completed = sum(0 < moves[i][0] < 1 for i in range(t))
                    assert trials
                    for cut in ("all", scene):
                        counters = out[key][cut]
                        counters["drift_violation"] += bool(violations)
                        counters["wrong_drift"] += error and bool(violations)
                        counters["wrong_after_exhaustion"] += error and completed == 24
                    if error and (violations or split == "null"):
                        examples.append(dict(scene=scene, uid=uid, seed=seed, day=t, context=s[0],
                                        current_gap=gap, claim=claim, trials=trials, all_trials=completed,
                                        trial_gaps=[states[i][6]-states[i][5] for i in trials],
                                        violating=violations))
                subjects[uid, key].append((claims/n, wrong/n, int(claims>0)))
    results = {}
    for key in RATES:
        pooled = [tuple(fmean(z) for z in zip(*v)) for (_, k), v in subjects.items() if k == key]
        macro = dict(zip(("claim", "wrong", "ever"), map(fmean, zip(*pooled))))
        original = db.summary[split]["arms"]["ridge_coin/"+key]["mean"]
        assert all(abs(value - original[name]) < 1e-12 for name, value in macro.items())
        results[key] = dict(macro=macro, counts={k: dict(v) for k, v in out[key].items()},
                            support={k: len(supporting[key, k]) for k in
                                     ("users", "pairs", "mistaken_users", "mistaken_pairs")})
    return dict(settings=results, error_selection=select_example(examples))
