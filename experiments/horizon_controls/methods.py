"""R33 gapmix. One private observation goes in, one interval comes out."""
from __future__ import annotations

from .design import features

# Design floor, posterior floor, audit weight, attenuation threshold,
# pre-calibration radius ceiling and optional rescaling of the posterior mean.
PARAMS = (.75, 1.64, .25, .5, .45, 1.)


def location_scale(x, params=PARAMS):
    k, z, pool, atten, cap, boost = params
    fraction = pool * min(x["proxy"] / x["audit"], 1.)**2
    location = ((1-fraction)*boost*x["mean"] + fraction*x["contrast"])
    location /= 1. + (x["proxy"]/atten)**4
    radius = min(cap, max(z*x["sd"], k*x["proxy"], x["gap"]))
    return location, radius


def interval(center, radius, factor):
    return dict(lo=max(-1.,center-radius*factor),
                hi=min(1.,center+radius*factor), estimate=center)


def raw(obs):
    c, r = location_scale(features(obs))
    return dict(**interval(c,r,1.), meta={"radius":r})


def gapmix(obs):
    from .scale import MULTIPLIER
    c, r = location_scale(features(obs))
    return interval(c,r,MULTIPLIER)


METHODS = {"gapmix":gapmix}
