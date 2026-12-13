"""R14P offline controls for verified action feedback.

MemRL runs the upstream value update and selector. The IEvoAgent arm is an
independent binary specialization of its dynamic matrix. Neither is a full
run of the corresponding language agent. See research/R14_COMPETITOR.md.
"""
from types import SimpleNamespace

from .upstream.value_driven import QValueUpdater, RLConfig, ValueAwareSelector

if __package__ == "implicit_control":
    from procedure_public.mempabench import SETTINGS
else:
    from ..procedure_public.mempabench import SETTINGS

ARMS = ("ix_memrl_value", "ix_ievo_matrix")
TOL = 1e-12


class _TextStore:
    """In-memory subset of MemOS get/update for exact finite-menu candidates."""
    def __init__(self, options):
        self.items = {k: SimpleNamespace(memory=k, metadata={}) for k in options}

    def get(self, memory_id):
        return self.items[memory_id]

    def update(self, memory_id, item):
        if item["id"] != memory_id or item["memory"] != memory_id:
            raise ValueError("Memory key changed during feedback")
        self.items[memory_id].metadata = item["metadata"]


class _Value:
    """One memory per menu option, one independent bank per domain and attribute."""
    def __init__(self, options):
        self.store = _TextStore(options)
        mos = SimpleNamespace(mem_cubes={"menu": SimpleNamespace(text_mem=self.store)})
        # Paper v2 hyperparameter table. Use deterministic exploit-only top-1.
        self.cfg = RLConfig(alpha=.3, gamma=0., epsilon=0., topk=1)
        self.updater = QValueUpdater(mos, "local", self.cfg, default_cube_id="menu")
        self.selector = ValueAwareSelector(self.cfg)

    def observe(self, setting, accepted):
        reward = self.cfg.success_reward if accepted else self.cfg.failure_reward
        self.updater.update(setting, reward)
        candidates = [{"memory_id": k, "similarity": 1., "metadata": entry.metadata}
                      for k, entry in self.store.items.items()]
        result = self.selector.select(candidates, top_k=self.cfg.topk)
        # Keep the upstream ranking. The shared wrapper handles exact ties,
        # rather than disclosing one by the arbitrary order of the menu.
        return [(entry["memory_id"], entry["q_estimate"]) for entry in result["candidates"]]


class _Matrix:
    """IEvoAgent equations 4-5 with a neutral prior and two observed responses."""
    def __init__(self, options, omega=.01):
        if not 0 < omega < 1:
            raise ValueError("This adaptation requires a positive prior and update weight")
        self.omega = omega
        self.history = {k: [0, 0] for k in options}

    def distribution(self, setting):
        counts = self.history[setting]  # reject, accept
        total = sum(counts)
        local = [n/total if total else 0. for n in counts]
        mixed = [self.omega*q + (1-self.omega)*.5 for q in local]
        mass = sum(mixed)
        return tuple(p/mass for p in mixed)

    def observe(self, setting, accepted):
        self.history[setting][int(accepted)] += 1
        ranking = []
        for name in self.history:
            negative, positive = self.distribution(name)
            ranking.append((name, positive-negative))
        return sorted(ranking, key=lambda item: item[1], reverse=True)


def _decision(ranking, previous):
    """No arbitrary tie, no winner if all accumulated scores are negative."""
    high = ranking[0][1]
    if high < -TOL:
        return None
    best = [name for name, score in ranking if high-score <= TOL]
    if len(best) == 1:
        return best[0]
    return previous if previous in best else None


def _compile(readings, estimator):
    active, table = {}, {}
    for r in readings:
        if not r.usable or r.scope == "temporary":
            continue
        if (r.domain not in ("professional", "personal", "unclear")
                or r.scope not in ("unspecified", "standing")
                or r.setting not in SETTINGS.get(r.attribute, ())
                or r.stance not in ("request", "accept", "reject")):
            raise ValueError("Not a verified R14P observation")
        key = ("any" if r.domain == "unclear" else r.domain, r.attribute)
        if r.stance == "request":
            # A direct revision is not feedback on a past action. Invalidate
            # older evidence on this key, without changing any other key.
            active.pop(key, None)
            table[key] = r.setting
            continue
        if estimator is None:
            continue
        if key not in active:
            active[key] = estimator(SETTINGS[r.attribute])
        scores = active[key].observe(r.setting, r.stance == "accept")
        selected = _decision(scores, table.get(key))
        if selected is None:
            table.pop(key, None)
        else:
            table[key] = selected
    return table


def requests_only(readings):
    """Diagnostic for the shared wrapper, excluded from the scored arm list."""
    return _compile(readings, None)


def typed(readings, arm):
    """Consume a supplied history prefix once. No probes, raw text or persistent state."""
    if arm not in ARMS:
        raise ValueError(f"Unknown implicit control {arm!r}")
    return _compile(readings, _Value if arm == "ix_memrl_value" else _Matrix)
