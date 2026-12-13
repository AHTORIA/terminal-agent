"""Counterexamples and stress checks for the frozen R16/R17 core. Synthetic only."""
from itertools import product
from math import comb, log
import random

from verify import CONFIGS, Filter, Model, RelativeFilter, api, condition, hand, observed
from matched import equalize as _equalize


def underflow():
    moves = ((0, 0),) * 8
    links = tuple(((i,), None) for i in range(8))
    blocks = [hand(moves, links, (s,) * 8) for s in (True, False)]
    m = Model(hazards=(0.,))
    rel, abs_ = RelativeFilter(m), Filter(m)
    evidence = [condition(m, b, (s,) * 8) for b, s in zip(blocks, (True, False))]
    zero, trace = None, {}
    for day in range(1, 242):
        event = int(day > 120)
        abs_.add(blocks[event])
        rel.update(evidence[event])
        if zero is None and abs_.forecast(0)[1] == 0:
            zero = day
        if day in (240, 241):
            try:
                selected = abs_.choose(0, 0, "delete").action
            except ArithmeticError as exc:
                selected = str(exc)
            odds = (1 + .76*.52) / (1 - .76*.52)
            trace[str(day)] = {
                "exact_static_p0": 1 / (1 + odds ** (8*(day-240))),
                "R16_p0": abs_.forecast(0)[0],
                "R17_G_p0": rel.forecast(0, rate=0.)[0],
                "R16_delete": selected,
            }
    return {"zero_mass_first_day": zero, "days": trace}


def same_action():
    def compare(config, y):
        m = Model()
        all_rows = RelativeFilter(m)
        all_rows.add(hand(*config, y), y)
        _, eligible = api.relative([observed(*config, y)])
        return {name: {method: obj.forecast(0, rate=rate)[0] for method, rate in [("G", 0.), ("H", 1.)]}
                for name, obj in [("all_rows", all_rows), ("adapter", eligible)]}

    return {
        "outside_only_second_cue": compare(CONFIGS[1], (True, False)),
        "same_context_++-": compare(CONFIGS[2], (True, True, False)),
        "same_context_-++": compare(CONFIGS[2], (False, True, True)),
        "different_contexts": compare((((0, 0), (1, 0)), (((0,), None), ((1,), None))),
                                      (True, False)),
    }


def adaptive():
    """Fair coin reactions, no effect of either action. Second move is response-dependent."""
    m = Model()
    links = (((0,), None), ((1,), None))
    def table(adapt):
        return [condition(m, hand(((0, 0), (0, int(first) if adapt else 1)), links, (first, second)),
                          (first, second)) for first, second in product((False, True), repeat=2)]

    def simulate(data):
        counts = {20: 0, 32: 0, 64: 0}
        rng = random.Random(551)
        for _ in range(512):
            tracker = RelativeFilter(m)
            for day in range(1, 65):
                tracker.update(data[rng.randrange(4)])
                if day in counts and tracker.maximum_log_e >= log(20):
                    counts[day] += 1
        return {str(day): n for day, n in counts.items()}

    # For H alone, a (+,-) day has likelihood ratio 1+t against
    # uniform placement of one positive. All other days have ratio 1.
    k = .76*.52
    t = 2*k / (1+k*k)
    lower = .25 * .98**31 * (1+t)**10
    chance = sum(comb(32, i)*.25**i*.75**(32-i) for i in range(10, 33))
    if lower < 20:
        raise ArithmeticError("Crossing proof failed")
    return {"n_simulations": 512, "seed": 551, "default_mixture_fixed": simulate(table(False)),
            "default_mixture_adaptive": simulate(table(True)), "H_only_day32_lower_e_at_10": lower,
            "H_only_day32_crossing_probability_lower_bound": chance}


def metrics():
    # An iid paired null of equal *means*, not exchangeable method labels:
    # +2 correct answers with probability .98, -98 with probability .02.
    def record(correct):
        out = dict.fromkeys({v for fields in api.RATIOS.values() for v in fields}, 0)
        out.update(correct=correct, cases=112)
        return out
    contrast = api.contrast([record(100)] * 55, [record(98)] * 55)["match"]

    # Old choice starts correct, stays wrong two days after a permanent change,
    # then reaches the new target. Context 1 stays correct and is never observed.
    days = [(((0, 1),), (), (int(t >= 4), 0)) for t in range(12)]
    decisions = [(int(t >= 6), 0) for t in range(12)]
    ordinary = api.counts(api.eligible(days), decisions)
    if not (ordinary["correct"] == 22 and ordinary["changed"] == 1 and
            ordinary["absence"] == 8 and ordinary["wait"] == 2 and
            ordinary["shifts"] == ordinary["helpful"] == 1):
        raise AssertionError("Metric mismatch")
    always_wrong_before_shift = api.counts(api.eligible(days), [(1, 0)] * 12)
    # The retention denominator includes absent contexts never observed in the first place.
    return {"prob_all_positive_at_equal_mean": .98**55, "conditional_on_all_positive": contrast,
            "simple_shift": ordinary,
            "never_edited": {k: always_wrong_before_shift[k] for k in ("wait", "changed", "correct")}}


def equalize(block):
    return _equalize(block, model_type=Model)


def matched_graph():
    """Check marginals from derivatives against direct matching enumeration."""
    reports = []
    for moves, links in CONFIGS[2:]:
        block = hand(moves, links, (True,) * len(links))
        reduced = equalize(block)
        flipped = equalize(hand(moves, links, (False,) * len(links)))
        def weights(b):
            return [(c.outside, *(e.weight for e in c.links)) for c in b.cues]
        if weights(flipped) != weights(reduced):
            raise AssertionError("Sign-dependent structural marginal")
        mass = {}
        for choices in product(*([None] + [e.source for e in row.links] for row in block.cues)):
            used = [i for i in choices if i is not None]
            if len(set(used)) != len(used):
                continue
            weight = 1.
            for row, target in zip(block.cues, choices):
                weight *= row.outside if target is None else next(
                    e.weight for e in row.links if e.source == target)
            mass[choices] = weight
        max_error = 0.
        for j, row in enumerate(reduced.cues):
            for i, weight in [(None, row.outside), *((e.source, e.weight) for e in row.links)]:
                direct = sum(w for choices, w in mass.items() if choices[j] == i) / sum(mass.values())
                max_error = max(max_error, abs(weight - direct))
        if max_error > 1e-12:
            raise ArithmeticError("Bad marginal")
        reports.append({"rows": len(links), "adjusted_outside": [row.outside for row in reduced.cues],
                        "max_marginal_error": max_error})
    return reports


def repeat_baseline():
    """Two visible actions and a group of repeated cues. Exhaustive Bayes-risk check.

    A cue dropping outside the graph carries no information. For unique links,
    each original has independent probability (1+kappa)/2 of the correct sign.
    No state, copy flag, or truth is given to any predictor.
    """
    kappa = .76 * .52
    # Repetition count varies. Candidate sets and priors match across estimators.
    priors = [x / 100 for x in range(10, 91)]
    results = {}
    for count in (1, 2, 4, 6):
        moves = ((0, 0), (0, 1))
        links = (((0,), None),) * count + (((1,), None),)
        laws = {}
        for signs in product((False, True), repeat=count+1):
            rows = tuple(1 if value else -1 for value in signs)
            averages = (sum(rows[:-1]) / count, rows[-1])
            info = {"mean_per_source": [], "joint": [], "independent": [], "copied": []}
            for option in (0, 1):
                sign = 1 if option == 0 else -1
                info["mean_per_source"].append(
                    (1 + sign*kappa*averages[0]) * (1 - sign*kappa*averages[1]))
                info["copied"].append(
                    (1 + sign*kappa*rows[0]) * (1 - sign*kappa*rows[-1]) *
                    int(len(set(rows[:-1])) == 1))
            b = hand(moves, links, signs)
            info["matched_independent"] = Model(contexts=1, shared=1., hazards=(0.,),
                                              exclusive=False).compile(equalize(b)).value
            for which in ("joint", "independent"):
                m = Model(contexts=1, shared=1., hazards=(0.,), exclusive=which == "joint")
                info[which] = m.compile(b).value
            laws[rows] = info
        # The copy world assigns zero mass to disagreements among copies.
        # Normalize each synthetic world's likelihood separately for each latent preference.
        for world in ("copied", "joint", "independent"):
            totals = [sum(row[world][k] for row in laws.values()) for k in (0, 1)]
            metrics = {}
            for rule in ("joint", "independent", "mean_per_source", "matched_independent"):
                err, brier = 0., 0.
                for pi in priors:
                    for row in laws.values():
                        mass0 = pi * row[world][0] / totals[0]
                        mass1 = (1-pi) * row[world][1] / totals[1]
                        q = pi * row[rule][0] / (pi * row[rule][0] + (1-pi) * row[rule][1])
                        err += mass1 if q >= .5 - 1e-12 else mass0
                        brier += mass0*(1-q)**2 + mass1*q**2
                metrics[rule] = {"error": round(err/len(priors), 9), "brier": round(brier/len(priors), 9)}
            oracle = {"copied": "mean_per_source", "joint": "joint", "independent": "independent"}[world]
            for score in ("error", "brier"):
                if metrics[oracle][score] != min(r[score] for r in metrics.values()):
                    raise ArithmeticError("Expected Bayes-optimal rule failed")
            results.setdefault(str(count), {})[world] = metrics
    return {"prior_grid": [10, 90, 1], "metrics": results}
