"""Read-only shadow check on the official R24 development split, with no holdout option."""
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter_ns

from .prefix import Prefix
from experiments.consent.decision import Policy, Spec, Exposure, Reaction
from experiments.consent_world.api import run


ROOT = Path(__file__).resolve().parents[2]
THRESHOLD = 80. + 1e-9


def stamps():
    files = ("examples/emotional-companion/core/source_flow.py", "experiments/consent/decision.py",
             "experiments/consent_world/api.py", "experiments/consent_world/PROTOCOL.md",
             "experiments/consent_lit/prefix.py", "experiments/consent_lit/check_dev.py")
    return {name: sha256((ROOT/name).read_bytes().replace(b"\r\n", b"\n")).hexdigest() for name in files}


def evaluate(strategy):
    logs = []
    def factory():
        learner = Policy(Spec(strategy=strategy))
        extra = Prefix()
        records = []
        logs.append(records)

        def predict(view):
            choice = learner(view)
            cost = 0
            if view.day:
                m = view.history[-1]
                e = Exposure(m.day, m.context, m.action, m.p_ask, m.can_randomize)
                feedback = tuple(Reaction(r.sign, r.sources, r.hint) for r in view.arrivals)
                start = perf_counter_ns()
                extra.advance(e, feedback)
                cost = perf_counter_ns() - start
            snap = learner.flow.snapshot
            assert snap.day == extra.day == view.day
            assert snap.states == extra.states and learner.flow.peak == extra.peak
            assert all(x <= THRESHOLD or y for x, y in zip(snap.lower, extra.crossings))
            guess = learner.greedy if abs(learner.margin) > 1e-12 else None
            records.append((snap.lower, extra.crossings, extra.peak, cost, guess))
            return choice  # Neither audit flags nor any terminal information affect behavior.
        return predict

    users = run("dev", factory, random_seed=2026)
    counts = dict(users=len(users), views=0, prefix_updates=0, path_inequalities=0,
                  randomized=0, peak_states=0, flow_alarm_users=0, prefix_alarm_users=0,
                  claim_users=0, censored_sources=0, flow_null_users=0, prefix_null_users=0,
                  actual_claim_days=0, actual_wrong_days=0, hypothetical_prefix_days=0,
                  hypothetical_prefix_wrong_days=0, hypothetical_prefix_claimants=0)
    elapsed = 0
    for u, series in zip(users, logs, strict=True):
        source = [[] for _ in u.days]
        counts["censored_sources"] += sum(d.emitted > d.observed for d in u.days)
        for d in u.days:
            for origin, r in zip(d.origins, d.arrivals, strict=True):
                assert origin in r.sources and 1 <= r.day - origin <= 6
                source[origin].append(1 if r.sign else -1)
        # Use a feasible path of the observed transcript. Censored origins are
        # completed with no extra reports. This is *not* a claim about their
        # eventual hidden signs, and inputs are never returned to the policy.
        capital = [1.] * 4
        peaks = capital.copy()
        had_hypothetical = False
        for i, ((lower, flags, peak, cost, guess), audit) in enumerate(zip(series, u.days, strict=True)):
            elapsed += cost
            counts["peak_states"] = max(counts["peak_states"], peak)
            counts["views"] += 1
            counts["prefix_updates"] += int(i > 0)
            for j in range(4):
                assert lower[j] <= capital[j] + 1e-10 * max(1., capital[j])
                assert not flags[j] or peaks[j] > THRESHOLD
                counts["path_inequalities"] += 1
            m = audit.move
            if m.claim is not None:
                counts["actual_claim_days"] += 1
                counts["actual_wrong_days"] += int(m.claim != audit.truth)
            # Counterfactual output only. This would turn a historical alert
            # into a present-day claim. Its empirical errors need a separate audit.
            if len(m.allowed) == 2 and guess is not None and flags[2*m.context + guess]:
                had_hypothetical = True
                counts["hypothetical_prefix_days"] += 1
                counts["hypothetical_prefix_wrong_days"] += int(guess != audit.truth)
            if not m.explore:
                continue
            counts["randomized"] += 1
            q = sum(source[i])/len(source[i]) if source[i] else 0.
            for a in (0, 1):
                j = 2*m.context + a
                capital[j] *= 1 + .6*(2*a-1)*(m.action-m.p_ask)*q/max(m.p_ask, 1-m.p_ask)
                peaks[j] = max(peaks[j], capital[j])
        null = all(d.truth is None for d in u.days if len(d.move.allowed) == 2)
        old, new = any(max(v[0]) > THRESHOLD for v in series), any(series[-1][1])
        counts["flow_alarm_users"] += old
        counts["prefix_alarm_users"] += new
        counts["flow_null_users"] += old and null
        counts["prefix_null_users"] += new and null
        counts["hypothetical_prefix_claimants"] += had_hypothetical
        counts["claim_users"] += any(d.move.claim is not None for d in u.days)
    counts["wall_us_per_prefix_update"] = round(elapsed / counts["prefix_updates"] / 1e3, 2)
    return counts


if __name__ == "__main__":
    before = stamps()
    results = {strategy: evaluate(strategy) for strategy in ("active", "coin")}
    assert before == stamps()
    print(json.dumps(dict(source=before, split="dev", seed=2026, results=results), indent=2))
