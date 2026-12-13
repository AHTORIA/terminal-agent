"""Online scheduling for a persistent instruction, one instance per stream.

IntegralGate wraps the pinned author's class. DerivativeGate implements Algorithm 1
of https://arxiv.org/abs/2610.16129 on top of the same integral primitive.
A fire commits exactly one edit attempt. Keep the old instruction on parse failure.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

from .upstream.gates import IntegralGate as _AuthorIntegral


@dataclass(frozen=True, slots=True)
class Observation:
    """Only the visible action and its observed, possibly wrong, response."""

    action: str
    accepted: bool
    context: str
    feedback: str


@dataclass(frozen=True, slots=True)
class Decision:
    """Actions take effect on the NEXT prediction. History is oldest first."""

    reason: str
    calls: int
    observations: int
    history: tuple[Observation, ...]

    @property
    def fire(self) -> bool:
        return self.reason == "edit"

    @property
    def rollback(self) -> bool:
        return self.reason == "rollback"


def _count(name: str, value: int, minimum: int) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _number(name: str, value: float, maximum: float = math.inf) -> float:
    if (type(value) not in (int, float) or not math.isfinite(value)
            or not 0 <= value <= maximum):
        raise ValueError(f"invalid {name}")
    return float(value)


class _FeedbackGate(ABC):
    """Consume observed responses and track the common attempt allowance.

    accepted=True indicates visible approval, False visible rejection. With
    None the feedback clock, history and state all stay unchanged. Do not feed
    in hidden labels, unobserved alternatives, or a grader's clean reward.
    """

    def __init__(self, budget: int, history_size: int) -> None:
        self._budget = _count("budget", budget, 0)
        self._recent: deque[Observation] = deque(maxlen=_count("history_size", history_size, 1))
        self._calls = 0
        self._observations = 0

    @property
    def calls(self) -> int:
        return self._calls

    @property
    def observations(self) -> int:
        return self._observations

    @property
    def history(self) -> tuple[Observation, ...]:
        return tuple(self._recent)

    def observe(self, action: str, accepted: bool | None, context: str = "",
                feedback: str = "") -> Decision:
        """Pass only visible approval (True), rejection (False) or no feedback (None)."""
        if not all(isinstance(x, str) for x in (action, context, feedback)) or not action.strip():
            raise ValueError("expected a nonempty action and text context and feedback")
        if accepted is None:
            reason = "missing"
        elif type(accepted) is bool:
            self._recent.append(Observation(action, accepted, context, feedback))
            self._observations += 1
            reason = self._advance(float(not accepted))
        else:
            raise ValueError("accepted must be True, False, or None")
        return Decision(reason, self.calls, self.observations, self.history)

    @abstractmethod
    def _advance(self, error: float) -> str:
        """Return the next decision reason."""

    def _attempt(self) -> str:
        if self._calls >= self._budget:
            return "budget"
        self._calls += 1
        return "edit"


class IntegralGate(_FeedbackGate):
    """Author's integral trigger with feedback conversion, history and budget."""

    def __init__(self, *, budget: int = 180, history_size: int = 8,
                 alpha: float = 0.9, tau_i: float = 1.5) -> None:
        super().__init__(budget, history_size)
        self._integral = _AuthorIntegral(alpha=_number("alpha", alpha, 1),
                                         tau_i=_number("tau_i", tau_i))

    def _advance(self, error: float) -> str:
        self._integral.observe(error)
        return self._trigger()

    def _trigger(self) -> str:
        if not self._integral.should_fire():
            return "wait"
        reason = self._attempt()
        if reason == "edit":
            self._integral.on_edit()
        return reason


class DerivativeGate(IntegralGate):
    """Paper D. Keep an accumulator through the pause and expire every check.

    At each fire snapshot the currently deployed instruction, including before
    invalid or unchanged proposals. Restore only that snapshot on rollback.
    Procedure handles this when the instruction is a string.
    """

    def __init__(self, *, budget: int = 180, history_size: int = 8,
                 alpha: float = 0.9, tau_i: float = 1.5,
                 window: int = 5, tau_d: float = 0.15) -> None:
        super().__init__(budget=budget, history_size=history_size, alpha=alpha, tau_i=tau_i)
        self._window = _count("window", window, 1)
        self._tau_d = _number("tau_d", tau_d)
        self._errors: deque[float] = deque(maxlen=self._window)
        self._pre_mean: float | None = None
        self._remaining = 0

    def _advance(self, error: float) -> str:
        self._errors.append(error)
        if self._remaining:
            self._remaining -= 1
            if self._remaining == 0 and self._pre_mean is not None:
                previous, self._pre_mean = self._pre_mean, None
                # Exactly W observations have replaced all the pre-edit errors.
                if sum(self._errors) / self._window >= previous + self._tau_d:
                    self._integral.on_edit()  # reset only, no call charged
                    return "rollback"
            self._integral.observe(error)
            return "cooldown"

        self._integral.observe(error)
        result = self._trigger()
        if result == "edit":
            self._remaining = self._window
            if len(self._errors) == self._window:
                self._pre_mean = sum(self._errors) / self._window
        return result


class CusumGate(_FeedbackGate):
    """One-sided Bernoulli CUSUM control. These are local stress-test settings."""

    def __init__(self, *, budget: int = 180, history_size: int = 8,
                 p0: float = .1, p1: float = .6, threshold: float = math.log(20)) -> None:
        super().__init__(budget, history_size)
        p0, p1 = _number("p0", p0, 1), _number("p1", p1, 1)
        self._threshold = _number("threshold", threshold)
        if not 0 < p0 < p1 < 1 or self._threshold == 0:
            raise ValueError("expected 0 < p0 < p1 < 1 and threshold > 0")
        self._failure = math.log(p1) - math.log(p0)
        self._success = math.log1p(-p1) - math.log1p(-p0)
        self._statistic = 0.

    def _advance(self, error: float) -> str:
        self._statistic = max(0., self._statistic + (self._failure if error else self._success))
        if self._statistic < self._threshold:
            return "wait"
        reason = self._attempt()
        if reason == "edit":
            self._statistic = 0.
        return reason


@dataclass(slots=True)
class Procedure:
    """Optional driver for a string instruction and a caller-supplied editor.

    The editor must return a validated instruction or None on parse failure.
    A blank response also retains the old instruction. Unexpected exceptions
    propagate and should stop the run. Each fire already consumed a call.
    """

    instruction: str
    gate: _FeedbackGate
    editor: Callable[[str, tuple[Observation, ...]], str | None]
    _snapshot: str | None = field(default=None, init=False, repr=False)

    def observe(self, action: str, accepted: bool | None, context: str = "",
                feedback: str = "") -> Decision:
        decision = self.gate.observe(action, accepted, context, feedback)
        if decision.rollback:
            if self._snapshot is None:
                raise RuntimeError("missing instruction snapshot")
            self.instruction, self._snapshot = self._snapshot, None
        elif decision.fire:
            self._snapshot = self.instruction
            proposal = self.editor(self.instruction, decision.history)
            if proposal is not None and not isinstance(proposal, str):
                raise TypeError("editor must return a validated str or None")
            if proposal and proposal.strip():
                self.instruction = proposal
        return decision
