"""Two-action evidence with a budget of disputed *days*.

No dialogue, clock or identity is read. A day is an immutable measurement
from a frozen ledger, including its structural score limits. This certificate
concerns the sign of a forecast, not the correctness of the user's preference.
It does not protect against edits that change later measurements.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import atanh, copysign, exp, expm1, isfinite, log, log1p, tanh


@dataclass(frozen=True)
class Observation:
    """Nominal contrast, extrema over allowed source assignments, sensitivity.

    Bounds include the nominal source allocation. Bias is an upper bound on
    the absolute *conditional mean* allowed under a directional null. It
    affects statistical evidence, not the deterministic sign certificate.
    """
    value: float
    low: float
    high: float
    bias: float = 0.

    def __post_init__(self):
        if not (-1 <= self.low <= self.value <= self.high <= 1 and 0 <= self.bias <= 1):
            raise ValueError("Expected ordered contrasts in [-1,1] and bias in [0,1]")


def _terms(g, x):
    """Return half log odds and both log factors, including near-unit gains."""
    if abs(g*x) <= .9:
        return atanh(g*x), log1p(g*x), log1p(-g*x)
    z = abs(x)
    # Form 1-g*z without subtracting a rounded product close to unity.
    large, small = log1p(g*z), log((1-g)+g*(1-z))
    positive, negative = (large, small) if x > 0 else (small, large)
    return .5*(positive-negative), positive, negative


def _add(acc, value):
    """Renormalised compensated sum. The residual follows the selected path."""
    a, residual = acc
    total = a+value
    delta = ((a-total)+value if abs(a) >= abs(value) else (value-total)+a) + residual
    leading = total+delta
    # Also handle near cancellation, when |delta| may exceed |total|.
    trailing = ((total-leading)+delta if abs(total) >= abs(delta) else (delta-leading)+total)
    return leading,trailing


class CreditBounds:
    """Maintain exact extrema of half-log-odds for at most k disputed days.

    The transition is monotone in both the previous state and the new
    contrast. With fixed measurement records, keeping only two extremal
    states per budget is sufficient. No exponential history enumeration.
    """
    def __init__(self, budget: int = 1, *, hazard: float = 1/24, gain: float = .8):
        if type(budget) is not int or budget < 0:
            raise ValueError("Budget must be a nonnegative integer")
        if not 0 <= hazard <= .5 or not 0 < gain < 1:
            raise ValueError("Invalid hazard or gain")
        self.budget, self.hazard, self.gain = budget, hazard, gain
        self._lo = [(0.,0.)] * (budget+1)
        self._hi = self._lo.copy()
        self._positive = self._lo.copy()
        self._negative = self._lo.copy()
        self.steps = 0

    def _transition(self, x):
        if not self.hazard:
            # atanh(tanh(x)) loses precision for long stable runs.
            return x
        h = self.hazard
        if h == .5:
            return 0.
        if abs(x) < 1. or h > .1:
            return atanh((1-2*h)*tanh(x))
        # tanh(x) can round to +/-1 before applying a small but nonzero
        # switching probability. Work with odds scaled by exp(-2|x|).
        a = -2*abs(x)
        num = log1p(h*expm1(a))
        if a < -700:  # In the subnormal range, exp(a) loses relative precision.
            left, right = log(h), log1p(-h)+a
            den = max(left,right)+log1p(exp(-abs(left-right)))
        else:
            den = log(h+(1-h)*exp(a))
        return copysign(.5*(num-den),x)

    def _extend(self, prior, value):
        if self.hazard == 0.:
            return _add(prior,value)
        return self._transition(prior[0])+value,0.

    def update(self, observation: Observation | None) -> None:
        if observation is None:  # No observation opportunity. No transition.
            return
        if not isinstance(observation, Observation):
            raise TypeError("Expected one measured day or None")
        r, g = observation, self.gain
        inc, pos, neg = _terms(g,r.value)
        lower, worst_pos, _ = _terms(g,r.low)
        upper, _, worst_neg = _terms(g,r.high)
        penalty = log1p(g*r.bias)
        pos, worst_pos = pos-penalty, worst_pos-penalty
        neg, worst_neg = neg-penalty, worst_neg-penalty
        # Descending order keeps the previous day's k-1 entry intact.
        for k in range(self.budget, -1, -1):
            lo = self._extend(self._lo[k],inc)
            hi = self._extend(self._hi[k],inc)
            p, n = _add(self._positive[k],pos), _add(self._negative[k],neg)
            if k:
                lo = min(lo, self._extend(self._lo[k-1],lower))
                hi = max(hi, self._extend(self._hi[k-1],upper))
                p = min(p, _add(self._positive[k-1],worst_pos))
                n = min(n, _add(self._negative[k-1],worst_neg))
            self._lo[k], self._hi[k] = lo, hi
            self._positive[k], self._negative[k] = p, n
        self.steps += 1

    def _index(self, k):
        if k is None:
            return self.budget
        if type(k) is not int or k < 0 or k > self.budget:
            raise ValueError("Untracked dispute budget")
        return k

    def bounds(self, k=None):
        """Lower and upper scores in [-1,1]. Zero signifies an exact tie."""
        j=self._index(k)
        return tanh(self._lo[j][0]), tanh(self._hi[j][0])

    def margin(self, k=None):
        """Signed distance of the interval from zero, or zero if unresolved."""
        lo, hi=self.bounds(k)
        return max(lo,0.)+min(hi,0.)

    def direction(self, k=None, *, tolerance=1e-12):
        if not isfinite(tolerance) or tolerance < 0:
            raise ValueError("Invalid tie tolerance")
        score=self.margin(k)
        return int(score>0) if abs(score)>tolerance else None

    def first_unresolved(self):
        """First budget without agreement beyond the numerical tolerance."""
        return next((k for k in range(self.budget+1) if self.direction(k) is None),None)

    def log_evidence(self, k=None):
        """Lower log wealth for fixed directions 0 and 1, *not* posterior odds.

        A crossing guarantee requires an admissible nonanticipating sequence
        with conditional mean in the stated null range. Neither this assumption
        nor the dispute budget can be established from the observations.
        """
        j=self._index(k)
        return self._negative[j][0], self._positive[j][0]
