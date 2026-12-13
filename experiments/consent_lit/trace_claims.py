"""Decompose stale claims after the fixed coin-policy development audit.

Only the official dev runner is used. No per-person outputs are written.
"""
from collections import Counter
import json

from .prefix import Prefix
from experiments.consent.decision import Exposure, Policy, Reaction, Spec
from experiments.consent_world.api import run


def check():
    records = []

    def factory():
        actual = Policy(Spec(strategy="coin"))
        prefix = Prefix()
        row = []
        records.append(row)

        def act(view):
            decision = actual(view)
            if view.day:
                m = view.history[-1]
                prefix.advance(Exposure(m.day, m.context, m.action, m.p_ask, m.can_randomize),
                               (Reaction(r.sign, r.sources, r.hint) for r in view.arrivals))
            eligible = len(view.allowed) == 2 and abs(actual.margin) > 1e-12
            flag = prefix.crossings[2*view.context + actual.greedy]
            row.append(actual.greedy if eligible and flag else None)
            return decision
        return act

    users = run("dev", factory, random_seed=2026)
    results = {}
    for name in ("actual_flow", "hypothetical_prefix"):
        counts = Counter()
        for person, series in zip(users, records, strict=True):
            first = {}
            for t, (audit, alt) in enumerate(zip(person.days, series, strict=True)):
                m = audit.move
                claim = m.claim if name == "actual_flow" else alt
                if claim is None:
                    continue
                previous = [a for a in person.days[:t] if a.move.explore and a.move.context == m.context]
                assert previous and len(m.allowed) == 2
                supported = all(a.truth == claim for a in previous)
                key = m.context, claim
                if key not in first:
                    first[key] = t
                    counts["first_by_person_context_direction"] += 1
                    counts["first_correct"] += audit.truth == claim
                    counts["first_clean"] += person.clean
                    counts["first_all_previous_trials_agreed"] += supported
                counts["days"] += 1
                if audit.truth != claim:
                    counts["wrong"] += 1
                    counts["wrong_and_opposite"] += audit.truth is not None
                    counts["wrong_after_correct_first"] += person.days[first[key]].truth == claim
                    counts["wrong_all_previous_trials_agreed"] += supported
                    counts["wrong_no_budget_left"] += m.remaining == 0
                    counts["wrong_last_trial_preceded_first"] += previous[-1].move.day < first[key]
        results[name] = dict(counts)
    return results


if __name__ == "__main__":
    print(json.dumps(check(), indent=2, sort_keys=True))
