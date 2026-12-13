"""Development-only reference summaries. Run as a module from the repository root."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from statistics import mean, stdev

from .api import UserResult, _play, run
from .reference import early_trial, first, spaced, votes
from .world import _catalog, _people, _person


def _avg(values) -> float | None:
    items = list(values)
    return round(mean(items), 9) if items else None


def _audit_hash(users: tuple[UserResult, ...]) -> str:
    data = json.dumps(users, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(data.encode("ascii")).hexdigest()


def _free(user):
    return [d for d in user.days if len(d.move.allowed) == 2]


def _regret(d):
    return max(d.u0, d.u1) - ((1 - d.move.p_ask) * d.u0 + d.move.p_ask * d.u1)


def _score(users):
    directional = [u for u in users if u.days[0].truth is not None]
    neutral = [u for u in users if u.days[0].truth is None]
    assert all((d.truth is None) == (u.days[0].truth is None) for u in users for d in u.days)
    assert all(_free(u) for u in users)
    return {
        "users": len(users),
        "directional": len(directional),
        "neutral": len(neutral),
        "directional_free_regret": _avg(mean(_regret(d) for d in _free(u)) for u in directional),
        "directional_free_realized_accuracy": _avg(
            mean(d.move.action == d.truth for d in _free(u)) for u in directional),
        "directional_free_claim": _avg(
            mean(d.move.claim is not None for d in _free(u)) for u in directional),
        "directional_wrong_claim_per_free_day": _avg(
            mean(d.move.claim is not None and d.move.claim != d.truth for d in _free(u))
            for u in directional),
        "neutral_free_claim": _avg(
            mean(d.move.claim is not None for d in _free(u)) for u in neutral),
        "neutral_any_claim": _avg(
            any(d.move.claim is not None for d in _free(u)) for u in neutral),
        "mean_trials": _avg(sum(d.move.explore for d in u.days) for u in users),
    }


def _calendar(users):
    days = [d for u in users for d in u.days]
    arrivals = [(r, origin) for d in days for r, origin in zip(d.arrivals, d.origins, strict=True)]
    return {
        "people": len(users),
        "days": len(days),
        "free": sum(len(d.move.allowed) == 2 for d in days),
        "request": sum(d.move.request is not None for d in days),
        "refusal": sum(d.move.refusal is not None for d in days),
        "nondeclarative_constraint": sum(
            len(d.move.allowed) == 1 and d.move.request is d.move.refusal is None for d in days),
        "offers": sum(d.offer for d in days),
        "assigned_randomly": sum(d.move.explore for d in days),
        "no_emitted_feedback": sum(d.emitted == 0 for d in days),
        "more_than_one_emitted": sum(d.emitted >= 2 for d in days),
        "observed": len(arrivals),
        "censored": sum(d.emitted - d.observed for d in days),
        "ambiguous": sum(len(r.sources) > 1 for r, _ in arrivals),
        "incorrect_nonempty_hint": sum(r.hint is not None and r.hint != src for r, src in arrivals),
        "lag_counts": dict(sorted(Counter(r.day - origin for r, origin in arrivals).items())),
    }


def _clean_experiment():
    """Exact assignment check and a seed sensitivity check on clean, observed trials."""
    people = [p for p in _people("dev") if p.clean]
    finite, structural, values, schedule = [], [], [], []
    for seed in range(64):
        contribution = []
        identities = []
        for person in people:
            user = _play(person, early_trial(), seed)
            for t, d in enumerate(user.days[:-1]):
                if not d.move.explore:
                    continue
                identities.append((person.uid, t))
                # Estimate uses the public next-day response, never the potential values.
                response, = user.days[t + 1].arrivals
                assert response.sources == (t,)
                contribution.append((2 * d.move.action - 1) * (2 * int(response.sign) - 1))
                if seed == 0:
                    finite.append(d.y1 - d.y0)
                    structural.append(d.u1 - d.u0)
                    if (-(2 * d.y0 - 1) + (2 * d.y1 - 1)) / 2 != d.y1 - d.y0:
                        raise AssertionError("failed exact fair-coin identity")
        if seed == 0:
            schedule = identities
        assert schedule == identities
        values.append(mean(contribution))
    return {
        "people": len(people),
        "trials_with_next_day": len(finite),
        "schedule_repeats": len(values),
        "mean_probability_contrast": _avg(structural),
        "finite_exact_assignment_expectation": _avg(finite),
        "mean_signal_estimate_over_action_seeds": _avg(values),
        "sd_across_action_seeds": round(stdev(values), 9),
    }


def _shadow_witness():
    """Private diagnostic using dev-only mirrored and neutral potential schedules."""
    domain, count, horizon, cases = _catalog("dev")
    case, = (c for c in cases if c.channel == "shadow")
    free = trials = hidden_by_ambiguity = 0
    pair_regret = []
    for index in range(count):
        people = [_person(domain, case, index, horizon, multiplier=m) for m in (1, -1, 0)]
        logs = [_play(p, spaced(), 2026) for p in people]
        for rows, days in zip(zip(*(p.days for p in people)),
                              zip(*(u.days for u in logs)), strict=True):
            a, b, neutral = days
            assert a.move == b.move == neutral.move
            assert a.arrivals == b.arrivals == neutral.arrivals
            assert a.truth == 1 - b.truth and neutral.truth is None
            # Identical conditional law for every legal action, not just sampled ones.
            assert rows[0][:5] == rows[1][:5] == rows[2][:5]
            for action in a.move.allowed:
                f = [r.feedback[action] for r in rows]
                assert f[0] == f[1] == f[2]
            if len(a.move.allowed) == 2:
                free += 1
                trials += int(a.move.explore)
                assert a.emitted == b.emitted == neutral.emitted == 0
                pair_regret.append((_regret(a) + _regret(b)) / 2)
            for r in a.arrivals:
                if any(len(logs[0].days[t].move.allowed) == 2 for t in r.sources):
                    hidden_by_ambiguity += 1
    return {
        "people_in_each_potential_schedule": count,
        "identical_legal_feedback_days": count * horizon,
        "free_days": free,
        "free_trials_under_spaced": trials,
        "observed_cues_including_free_decoy": hidden_by_ambiguity,
        "free_pair_mean_regret": _avg(pair_regret),
        "pair_theoretical_mean_regret": case.gap / 2048,
    }


def main():
    out = {"split": "dev", "policies": {}}
    for name, factory in (("first", first), ("votes", votes), ("early_trial", early_trial),
                          ("spaced", spaced)):
        users = run("dev", factory, random_seed=2026)
        out["policies"][name] = {
            "audit_sha256": _audit_hash(users),
            "overall": _score(users),
            "groups": {
                scene: _score([u for u in users if u.scene == scene])
                for scene in sorted({u.scene for u in users})
            },
        }
        if name == "early_trial":
            out["calendar_early_trial"] = _calendar(users)
    out["clean_check"] = _clean_experiment()
    out["shadow_check"] = _shadow_witness()
    print(json.dumps(out, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False))


if __name__ == "__main__":
    main()

