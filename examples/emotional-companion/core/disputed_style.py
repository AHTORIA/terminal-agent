"""Actionable preferences from attributed reactions, with one disputed occasion.

Pairwise comparisons allow a rejection in a menu of three to leave two
unobserved choices tied. 'advise' recommends a reversible action by minimax
regret. 'commit' requires strict agreement under every permitted withdrawal.
These are experimental projections. Neither grants storage or contact consent.
"""
from dataclasses import dataclass
from itertools import combinations

from .credit_bounds import CreditBounds, Observation


@dataclass(frozen=True)
class Style:
    advise: str | None
    commit: str | None
    incumbent: str | None
    worst_regret: float


class StyleLedger:
    """Per-context, per-attribute ledger. No text or identifier storage."""
    def __init__(self, options, *, budget=1, hazard=1/24, gain=.8):
        self.options=tuple(sorted(options))
        if not (2<=len(self.options)<=16 and len(set(self.options))==len(self.options) and
                all(isinstance(x,str) and x for x in self.options)):
            raise ValueError("Expected 2 to 16 distinct options")
        self.params=dict(budget=budget,hazard=hazard,gain=gain)
        self.reset()

    def reset(self, request=None):
        if request is not None and request not in self.options:
            raise ValueError("Unknown setting")
        self.edges={pair:CreditBounds(**self.params) for pair in combinations(self.options,2)}
        self.current=request
        self.stated=request
        self.count=0

    def observe(self, setting, accepted):
        if setting not in self.options or type(accepted) is not bool:
            raise ValueError("Expected a rating of the setting actually offered")
        for (left,right),edge in self.edges.items():
            if setting in (left,right):
                sign=1. if (setting==right)==accepted else -1.
                # One occasion may be a request-specific exception. It can
                # be neutralised, not changed into evidence for its opposite.
                edge.update(Observation(sign,min(0.,sign),max(0.,sign)))
        self.count+=1
        result=self.recommend()
        if result.commit is not None:
            self.current=result.commit
        return self.recommend()

    def recommend(self):
        # An explicit direction remains authoritative until edited/revoked.
        if self.stated is not None:
            return Style(self.stated,self.stated,self.stated,0.)
        if not self.count:
            return Style(None,None,None,0.)
        risk={name:[] for name in self.options}
        for (left,right),edge in self.edges.items():
            lo,hi=edge.bounds()
            risk[left].append(hi)
            risk[right].append(-lo)
        worst={a:max(costs) for a,costs in risk.items()}
        committed=next((a for a,w in worst.items() if w < -1e-12),None)
        regret={a:max(0.,w) for a,w in worst.items()}
        low=min(regret.values())
        best=[a for a,z in regret.items() if z<=low+1e-12]
        # A tie leaves the immediate policy unspecified. No ordering shortcut.
        advice=best[0] if len(best)==1 else None
        return Style(advice,committed,self.current,low)
