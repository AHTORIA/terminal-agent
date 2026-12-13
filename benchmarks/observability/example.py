"""Public, hand-written R31 illustration. No data generation or private imports."""
from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmarks.observability.api import normalize, score


def example():
    """Six decisions only, so methods can be checked by hand.

    Day zero's five-day window has closed. Day five can still receive
    feedback. Action and verification consent are separate. The late report
    that lists days 1, 2, 3 and 5 need not come from an audited source.
    """
    days = []
    for t, (p, action, allowed, audit) in enumerate((
            (.5, 0, True, 1), (.25, 0, False, None), (.75, 1, True, None),
            (.5, 1, True, 0), (.75, 0, False, None), (.25, 1, True, None))):
        days.append(dict(day=t, p=p, action=action, authorized=True, can_verify=allowed,
                         q=.375 if allowed else 0., verified=audit))
    return dict(query=6, max_delay=5, drift=0., r_min=.125, r_max=.75,
                days=days, reports=[
                    dict(day=1, y=1, sources=[0], hint=0),
                    dict(day=5, y=0, sources=[0, 1, 2, 3, 4], hint=0),
                    dict(day=6, y=1, sources=[1, 2, 3, 5], hint=None)])


if __name__ == "__main__":
    fixture = example()
    assert len(fixture["days"]) == fixture["query"] == 6
    assert score(normalize(dict(lo=0., hi=.4, estimate=.2)), .5)["direction"] == 0
    assert score(normalize(dict(lo=-.5, hi=-.1, estimate=-.2)), .5)["wrong"] == 1
    assert score(normalize(dict(lo=.8, hi=.4, estimate=.6)), .5)["failed"] == 1
    print("Hand-written observation and metric checks passed.")
