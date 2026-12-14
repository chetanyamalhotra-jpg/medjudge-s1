"""Finite-sample Learn-Then-Test (LTT) conformal risk control with certified abstention."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import numpy as np
from pydantic import BaseModel
from scipy.stats import beta


def one_sided_clopper_pearson_ucb(errors: int, total: int, delta: float = 0.05) -> float:
    """Exact one-sided (1 - delta) Clopper-Pearson upper confidence bound on error rate."""
    if total <= 0:
        return 1.0
    if errors <= 0:
        return float(1.0 - float(delta) ** (1.0 / float(total)))
    if errors >= total:
        return 1.0
    return float(beta.ppf(1.0 - float(delta), errors + 1, total - errors))


def min_n_for_zero_error_certification(
    alpha_risk: float,
    delta_conf: float = 0.05,
) -> int:
    """Minimum accepted sample size required to certify risk <= alpha_risk at 0 errors."""
    if not (0.0 < alpha_risk < 1.0) or not (0.0 < delta_conf < 1.0):
        raise ValueError("alpha_risk and delta_conf must be in (0, 1)")
    return int(math.ceil(math.log(delta_conf) / math.log(1.0 - alpha_risk)))


class LttThresholdResult(BaseModel):
    """LTT fixed-sequence threshold certification outcome for one decision class."""

    tau: float | None
    certified_abstention: bool
    reason: str
    alpha_risk: float
    delta_conf: float
    min_accepted: int
    min_n_zero_error_required: int
    n_accepted: int = 0
    n_errors: int = 0
    empirical_error_rate: float | None = None
    clopper_pearson_ucb: float | None = None
    n_grid_tested: int = 0


class LttCalibrationResult(BaseModel):
    """Joint LTT calibration outcome for PASS and FAIL asymmetric gates."""

    pass_gate: LttThresholdResult
    fail_gate: LttThresholdResult
    n_total: int
    coverage: float


def _select_ltt_single_class(
    class_probs: np.ndarray,
    other_class_probs: np.ndarray,
    errors_mask: np.ndarray,
    *,
    alpha_risk: float,
    delta_conf: float,
    min_accepted: int,
    grid: Sequence[float],
) -> LttThresholdResult:
    min_zero_n = min_n_for_zero_error_certification(alpha_risk, delta_conf)
    # Sort descending from strictest threshold so fixed-sequence testing avoids Bonferroni loss
    sorted_grid = sorted((float(g) for g in grid), reverse=True)

    # Label-free covariate filter: only test thresholds with n_accepted(X) >= max(min_accepted, min_zero_n)
    effective_min_n = max(int(min_accepted), int(min_zero_n))
    eligible_grid: list[float] = []
    for tau in sorted_grid:
        sel = (class_probs >= tau) & (other_class_probs < tau)
        if int(np.sum(sel)) >= effective_min_n:
            eligible_grid.append(tau)

    if not eligible_grid:
        max_sel = max(
            (int(np.sum((class_probs >= t) & (other_class_probs < t))) for t in sorted_grid),
            default=0,
        )
        return LttThresholdResult(
            tau=None,
            certified_abstention=True,
            reason="insufficient_statistical_power_or_risk_exceeded",
            alpha_risk=alpha_risk,
            delta_conf=delta_conf,
            min_accepted=min_accepted,
            min_n_zero_error_required=min_zero_n,
            n_accepted=max_sel,
            n_grid_tested=0,
        )

    best_tau: float | None = None
    best_n = 0
    best_err = 0
    best_ucb: float | None = None
    tested = 0

    for tau in eligible_grid:
        sel = (class_probs >= tau) & (other_class_probs < tau)
        n_acc = int(np.sum(sel))
        n_err = int(np.sum(errors_mask[sel]))
        ucb = one_sided_clopper_pearson_ucb(n_err, n_acc, delta=delta_conf)
        tested += 1
        if ucb <= alpha_risk:
            best_tau = round(float(tau), 4)
            best_n = n_acc
            best_err = n_err
            best_ucb = round(float(ucb), 6)
        else:
            # Fixed-sequence stopping rule: halt at first UCB violation
            break

    if best_tau is None:
        first_sel = (class_probs >= eligible_grid[0]) & (other_class_probs < eligible_grid[0])
        return LttThresholdResult(
            tau=None,
            certified_abstention=True,
            reason="insufficient_statistical_power_or_risk_exceeded",
            alpha_risk=alpha_risk,
            delta_conf=delta_conf,
            min_accepted=min_accepted,
            min_n_zero_error_required=min_zero_n,
            n_accepted=int(np.sum(first_sel)),
            n_errors=int(np.sum(errors_mask[first_sel])),
            n_grid_tested=tested,
        )

    return LttThresholdResult(
        tau=best_tau,
        certified_abstention=False,
        reason="certified",
        alpha_risk=alpha_risk,
        delta_conf=delta_conf,
        min_accepted=min_accepted,
        min_n_zero_error_required=min_zero_n,
        n_accepted=best_n,
        n_errors=best_err,
        empirical_error_rate=round(best_err / max(1, best_n), 6),
        clopper_pearson_ucb=best_ucb,
        n_grid_tested=tested,
    )


def fit_ltt_thresholds(
    probs: np.ndarray,
    labels: np.ndarray,
    *,
    alpha_risk: float = 0.02,
    fail_alpha_risk: float | None = None,
    delta_conf: float = 0.05,
    min_accepted: int = 50,
    grid: Sequence[float] | None = None,
    error_mode: Literal["non_pass", "fail_only"] = "non_pass",
) -> LttCalibrationResult:
    """Fit LTT-certified asymmetric thresholds; never falls back below min_accepted."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if p.ndim != 2 or p.shape[1] != 3 or p.shape[0] != y.shape[0]:
        raise ValueError("probs must be (N, 3) and labels must be (N,)")

    cand_grid = (
        [round(float(v), 4) for v in grid]
        if grid is not None
        else [round(0.500 + 0.005 * k, 4) for k in range(100)]
    )
    f_alpha = float(fail_alpha_risk) if fail_alpha_risk is not None else float(alpha_risk)

    pass_errors = (y != 0) if error_mode == "non_pass" else (y == 1)
    fail_errors = y != 1

    pass_res = _select_ltt_single_class(
        p[:, 0],
        p[:, 1],
        pass_errors,
        alpha_risk=float(alpha_risk),
        delta_conf=float(delta_conf),
        min_accepted=int(min_accepted),
        grid=cand_grid,
    )
    fail_res = _select_ltt_single_class(
        p[:, 1],
        p[:, 0],
        fail_errors,
        alpha_risk=f_alpha,
        delta_conf=float(delta_conf),
        min_accepted=int(min_accepted),
        grid=cand_grid,
    )

    n_total = int(len(y))
    n_acc_joint = 0
    if pass_res.tau is not None:
        sel_p = (p[:, 0] >= pass_res.tau) & (
            p[:, 1] < (fail_res.tau if fail_res.tau is not None else 1.1)
        )
        n_acc_joint += int(np.sum(sel_p))
    if fail_res.tau is not None:
        sel_f = (p[:, 1] >= fail_res.tau) & (
            p[:, 0] < (pass_res.tau if pass_res.tau is not None else 1.1)
        )
        n_acc_joint += int(np.sum(sel_f))

    return LttCalibrationResult(
        pass_gate=pass_res,
        fail_gate=fail_res,
        n_total=n_total,
        coverage=round(n_acc_joint / max(1, n_total), 6),
    )
