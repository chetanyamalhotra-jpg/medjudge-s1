"""Anytime-valid testing-by-betting conformal e-process drift monitor (zero PyTorch)."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

HealthVerdict = Literal["HEALTHY", "DRIFT_ALERT_EPROCESS", "SHIFT_ALERT_TASCHE"]


@dataclass(frozen=True)
class EProcessState:
    """Snapshot of the online anytime-valid e-process monitor."""

    t: int
    wealth: float
    max_wealth: float
    alert_triggered: bool
    stopping_time: int | None
    running_error_rate: float
    alpha_null: float
    delta: float
    threshold: float


class AnytimeEProcess:
    """Sequential betting supermartingale testing H0: E[X_t] <= alpha_null.

    Uses strictly predictable (F_{t-1}-measurable) bets eta_t in [0, c / (1 - alpha_null)]
    so E_{H0}[1 + eta_t * (X_t - alpha_null) | F_{t-1}] <= 1 at every step t.
    By Ville's inequality, P_{H0}(exists t >= 1: M_t >= 1/delta) <= delta under
    arbitrary continuous peeking.
    """

    def __init__(
        self,
        *,
        alpha_null: float = 0.10,
        delta: float = 0.05,
        c_cap: float = 0.75,
        prior_strength: float = 20.0,
    ) -> None:
        if not (0.0 < alpha_null < 1.0):
            raise ValueError(f"alpha_null must be in (0, 1); got {alpha_null}")
        if not (0.0 < delta < 1.0):
            raise ValueError(f"delta must be in (0, 1); got {delta}")
        if not (0.0 < c_cap < 1.0):
            raise ValueError(f"c_cap must be in (0, 1); got {c_cap}")
        self.alpha_null = float(alpha_null)
        self.delta = float(delta)
        self.c_cap = float(c_cap)
        self.prior_strength = float(prior_strength)
        self.threshold = 1.0 / self.delta
        self._eta_max = self.c_cap / self.alpha_null  # ensures 1 + eta * (0 - alpha_null) >= 1 - c_cap > 0
        self.reset()

    def reset(self) -> None:
        """Reset the e-process state to t=0, M_0=1.0."""
        self.t = 0
        self.sum_x = 0.0
        self.log_wealth = 0.0
        self.max_wealth = 1.0
        self.alert_triggered = False
        self.stopping_time: int | None = None

    def _predictable_bet(self) -> float:
        """Compute F_{t-1}-measurable Kelly-inspired betting fraction eta_t >= 0."""
        # Beta prior centered at alpha_null so early steps stay conservative under H0
        p_hat_prev = (self.sum_x + self.prior_strength * self.alpha_null) / (
            float(self.t) + self.prior_strength
        )
        edge = p_hat_prev - self.alpha_null
        if edge <= 0.0:
            return 0.0
        denom = max(p_hat_prev * (1.0 - p_hat_prev), 1e-6)
        eta = edge / denom
        return float(min(max(eta, 0.0), self._eta_max))

    def update(self, x_t: int | float) -> EProcessState:
        """Ingest one binary error indicator X_t in {0, 1} and return updated state."""
        val = float(x_t)
        if not (0.0 <= val <= 1.0):
            raise ValueError(f"x_t must lie in [0, 1]; got {x_t}")

        # 1. Predictable bet computed strictly BEFORE observing X_t
        eta_t = self._predictable_bet()
        factor = 1.0 + eta_t * (val - self.alpha_null)
        # Guaranteed strictly positive by _eta_max = c_cap / alpha_null
        self.log_wealth += math.log(max(factor, 1e-12))
        wealth = float(math.exp(min(self.log_wealth, 700.0)))

        # 2. Update running counts after betting step
        self.t += 1
        self.sum_x += val
        if wealth > self.max_wealth:
            self.max_wealth = wealth
        if not self.alert_triggered and wealth >= self.threshold:
            self.alert_triggered = True
            self.stopping_time = self.t

        return self.state()

    def state(self) -> EProcessState:
        """Return immutable snapshot of current monitor state."""
        wealth = float(math.exp(min(self.log_wealth, 700.0)))
        rate = self.sum_x / float(self.t) if self.t > 0 else 0.0
        return EProcessState(
            t=self.t,
            wealth=round(wealth, 6),
            max_wealth=round(self.max_wealth, 6),
            alert_triggered=self.alert_triggered,
            stopping_time=self.stopping_time,
            running_error_rate=round(rate, 6),
            alpha_null=self.alpha_null,
            delta=self.delta,
            threshold=round(self.threshold, 4),
        )

    def run_stream(self, xs: Iterable[int | float]) -> EProcessState:
        """Process a sequential stream of observations and return final EProcessState."""
        for x in xs:
            self.update(x)
        return self.state()


def check_deployment_health(
    e_state: EProcessState,
    source_auroc_ci: tuple[float, float] | None = None,
    target_auroc_ci: tuple[float, float] | None = None,
) -> HealthVerdict:
    """Combine online e-process alert with periodic Tasche AUROC CI disjointness check."""
    if e_state.alert_triggered:
        return "DRIFT_ALERT_EPROCESS"
    if source_auroc_ci is not None and target_auroc_ci is not None:
        s_lo, s_hi = float(source_auroc_ci[0]), float(source_auroc_ci[1])
        t_lo, t_hi = float(target_auroc_ci[0]), float(target_auroc_ci[1])
        if t_hi < s_lo or t_lo > s_hi:
            return "SHIFT_ALERT_TASCHE"
    return "HEALTHY"
