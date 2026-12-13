"""R31 fixed comparators. All decisions inspect only the current person's observation."""
from functools import partial
from experiments.observability_controls.methods import METHODS as CONTROLS
from . import frontier, envelope


def agnostic(o):
    return dict(lo=-1.,hi=1.,estimate=0.)


def main(o):
    return envelope.combine(o,share=.05)


def switch(o):
    # Simple adversary for the intersection. When the full reporting law
    # is complete or there is no audit, give all error to the mixed score.
    if o["r_min"] == 1. or not any(d["verified"] is not None for d in o["days"]):
        return frontier.positive(o)
    return CONTROLS["vexact"](o)


METHODS = {
    "agnostic": agnostic, **CONTROLS,
    "audit_equal": frontier.audit,
    "positive": frontier.positive,
    "signed": frontier.signed,
    "design": frontier.estimate,
    "adaptive": envelope.guarded,
    "capacity": main,
    "switch": switch,
    "relaxed": partial(envelope.combine, share=.05, matching="relaxed"),
    "no_sign": partial(envelope.combine,share=.05,matching="blind"),
    "hint": partial(envelope.combine, share=.05, matching="hint"),
    "stationary": partial(envelope.combine, share=.05, drift=False),
}
