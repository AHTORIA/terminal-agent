"""R33 methods. Calls always start from a single observation without cross-row caches."""
from functools import partial
from experiments.partial_feedback.methods import METHODS as PREVIOUS
from experiments.horizon_controls.methods import gapmix, raw
from experiments.observability_controls.methods import _summarize, _posterior
from . import robust,spectral


def tuned(obs):
    return _summarize(_posterior(obs,shape=8.),inflation=1.4)


def candidate(obs, *, eps=.02, inertia=8., source="paired", factor=1.4):
    return robust.act(obs,shape=8.,eps=eps,source=source,factor=factor,inertia=inertia)


def direct(obs):
    """Interpretable alternative, posterior center and quantiles with the same shrinkage."""
    mass=_posterior(obs,shape=8.)
    base=_summarize(mass,inflation=1.4)
    B=robust.packet(obs)["paired"]
    x=base["estimate"]
    z=x/(1+8*B*B)
    return dict(lo=max(-1.,base["lo"]+z-x),hi=min(1.,base["hi"]+z-x),estimate=z)


METHODS = {
    "candidate":candidate,
    "bayes_tuned":tuned,
    "linkbayes":PREVIOUS["linkbayes"],
    "gapmix":gapmix,
    "gap_raw":raw,
    "direct":direct,
    "no_pull":partial(candidate,inertia=0.),
    "no_contamination":partial(candidate,eps=0.),
    "retuned_pull":partial(candidate,eps=0.,inertia=4.),
    "no_pair":partial(candidate,source="separate"),
    "random_design":partial(candidate,source="random"),
    "capacity":PREVIOUS["capacity"],
    "switch":PREVIOUS["switch"],
    "vexact":PREVIOUS["vexact"],
    "weighted":spectral.interval,
    "saturated":partial(spectral.interval,cap=True),
    "nonnegative":partial(spectral.interval,signed=False),
    "weighted_relaxed":partial(spectral.interval,capacity=False),
    "audit":partial(spectral.interval,mode="audit"),
    "agnostic":PREVIOUS["agnostic"],
}
