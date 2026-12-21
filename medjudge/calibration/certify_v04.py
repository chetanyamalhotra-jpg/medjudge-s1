"""MedJudge-S1 v0.4.0 PAC Certification OS (pure NumPy/SciPy, zero PyTorch).

Implements:
  - check_feasibility: base risk mu, minimum abstention floor, zero-error n_0
  - tasche_shift_check: bootstrap AUROC CI overlap test across corpora
  - pac_mondrian_fail: exact Clopper-Pearson (alpha, delta) bound on FAIL false-negative rate
  - pac_lec_fst: fixed-sequence testing on E[accepted errors] / E[accepted] with HC-ROCP states
  - apply_3way_policy: asymmetric decision rule retiring argmax
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.stats import rankdata

from medjudge.calibration.ltt_conformal import (
    min_n_for_zero_error_certification,
    one_sided_clopper_pearson_ucb,
)
from medjudge.schema.decision_record import (
    CertificationRecord,
    CertState,
    Verdict3Way,
    compute_code_hash,
)


@dataclass(frozen=True)
class FeasibilityCheck:
    """Pre-flight certification feasibility metrics for a single stratum."""

    n_cal: int
    n_fail_cal: int
    prevalence_measured: float
    base_risk_mu: float
    min_abstention_floor: float
    min_n_zero_error: int
    feasible: bool
    reason: str


@dataclass(frozen=True)
class StratumPolicyResult:
    """Fitted 3-way asymmetric policy thresholds and typed certification ledger."""

    stratum: str
    method: str
    tau_pass: float | None
    tau_fail_high: float | None
    state: CertState
    certification: CertificationRecord
    n_grid_tested: int = 0
    n_accepted_cal: int = 0
    n_errors_cal: int = 0
    empirical_risk_cal: float | None = None
    ucb_cal: float | None = None


def check_feasibility(
    labels: np.ndarray,
    *,
    alpha: float = 0.05,
    delta: float = 0.05,
    error_mode: Literal["non_pass", "fail_only"] = "non_pass",
) -> FeasibilityCheck:
    """Compute base risk mu, abstention floor (mu - alpha)/(1 - alpha), and zero-error n_0."""
    y = np.asarray(labels, dtype=np.int64)
    n_cal = int(len(y))
    n_fail = int(np.sum(y == 1))
    prev = float(n_fail / max(1, n_cal))
    mu = float(np.mean(y != 0)) if error_mode == "non_pass" else float(np.mean(y == 1))
    floor = max(0.0, (mu - alpha) / max(1e-9, 1.0 - alpha))
    n0 = min_n_for_zero_error_certification(alpha, delta)
    feasible = n_cal >= n0
    reason = "ok" if feasible else f"n_cal={n_cal} < n0={n0}"
    return FeasibilityCheck(
        n_cal=n_cal,
        n_fail_cal=n_fail,
        prevalence_measured=round(prev, 4),
        base_risk_mu=round(mu, 4),
        min_abstention_floor=round(floor, 4),
        min_n_zero_error=n0,
        feasible=feasible,
        reason=reason,
    )


def _binary_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_true == 1
    neg = y_true == 0
    np_, nn = int(np.sum(pos)), int(np.sum(neg))
    if np_ == 0 or nn == 0:
        return float("nan")
    ranks = rankdata(y_score, method="average")
    return float((np.sum(ranks[pos]) - np_ * (np_ + 1) / 2.0) / float(np_ * nn))


def _bootstrap_auroc_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    n_boot: int = 500,
    seed: int = 20260401,
) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    pt = _binary_auroc(y_true, y_score)
    vals: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y_true[idx]
        if yb.min() == yb.max():
            continue
        vals.append(_binary_auroc(yb, y_score[idx]))
    if not vals:
        return pt, float("nan"), float("nan")
    arr = np.asarray(vals, dtype=np.float64)
    return pt, float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))


def tasche_shift_check(
    y_a: np.ndarray,
    score_a: np.ndarray,
    y_b: np.ndarray,
    score_b: np.ndarray,
    *,
    n_boot: int = 500,
    seed: int = 20260401,
) -> dict[str, object]:
    """Check whether two corpora share compatible score laws (AUROC CI overlap)."""
    pt_a, lo_a, hi_a = _bootstrap_auroc_ci(y_a, score_a, n_boot=n_boot, seed=seed)
    pt_b, lo_b, hi_b = _bootstrap_auroc_ci(y_b, score_b, n_boot=n_boot, seed=seed + 1)
    overlap = not (hi_a < lo_b or hi_b < lo_a)
    return {
        "auroc_a": [round(pt_a, 4), round(lo_a, 4), round(hi_a, 4)],
        "auroc_b": [round(pt_b, 4), round(lo_b, 4), round(hi_b, 4)],
        "ci_overlap": bool(overlap),
        "separate_strata_required": not bool(overlap),
    }


def fit_pac_mondrian_fail(
    probs: np.ndarray,
    labels: np.ndarray,
    *,
    stratum: str,
    alpha: float = 0.05,
    delta: float = 0.05,
    tau_fail_high: float | None = None,
    grid: Sequence[float] | None = None,
    symbolic_auto_fail_mask: np.ndarray | None = None,
    policy_version: str = "v0.4.0",
) -> StratumPolicyResult:
    """PAC Mondrian FAIL-class gate using exact Clopper-Pearson (alpha, delta) UCB on FNR.

    AUTO_PASS eligibility is governed by p_pass >= tau_pass (where only non-symbolic-VIOLATION
    items are eligible). A threshold tau_pass passes iff the exact one-sided (1-delta)
    Clopper-Pearson upper bound on P(AUTO_PASS | true FAIL) <= alpha.
    """
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    sym_fail = (
        np.asarray(symbolic_auto_fail_mask, dtype=bool)
        if symbolic_auto_fail_mask is not None
        else np.zeros(len(y), dtype=bool)
    )
    feas = check_feasibility(y, alpha=alpha, delta=delta, error_mode="fail_only")
    n_fail = feas.n_fail_cal
    n0 = feas.min_n_zero_error
    c_hash = compute_code_hash("pac_mondrian_fail", stratum, f"{alpha}", f"{delta}", policy_version)

    if n_fail < n0:
        cert = CertificationRecord(
            stratum=stratum,
            method="pac_mondrian_fail",
            alpha=alpha,
            delta=delta,
            n_cal=feas.n_cal,
            n_fail_cal=n_fail,
            prevalence_measured=feas.prevalence_measured,
            state="REFUSED",
            min_n_required=n0,
            refusal_reason=f"n_fail_cal={n_fail} < min_n_zero_error={n0}",
            code_hash=c_hash,
        )
        return StratumPolicyResult(
            stratum=stratum,
            method="pac_mondrian_fail",
            tau_pass=None,
            tau_fail_high=tau_fail_high,
            state="REFUSED",
            certification=cert,
        )

    cand_grid = (
        sorted((round(float(v), 4) for v in grid), reverse=True)
        if grid is not None
        else [round(0.995 - 0.005 * k, 4) for k in range(100)]
    )
    fail_idx = (y == 1)
    best_tau: float | None = None
    best_fn = 0
    best_ucb: float | None = None
    best_acc = 0
    tested = 0

    # Fixed-sequence testing from strictest (highest tau_pass) downward
    for tau in cand_grid:
        tested += 1
        auto_pass_mask = (~sym_fail) & (p[:, 0] >= tau)
        if tau_fail_high is not None:
            auto_pass_mask &= p[:, 1] < tau_fail_high
        fn = int(np.sum(auto_pass_mask & fail_idx))
        ucb = one_sided_clopper_pearson_ucb(fn, n_fail, delta=delta)
        if ucb <= alpha:
            best_tau = tau
            best_fn = fn
            best_ucb = round(float(ucb), 6)
            best_acc = int(np.sum(auto_pass_mask))
        else:
            break

    if best_tau is None:
        cert = CertificationRecord(
            stratum=stratum,
            method="pac_mondrian_fail",
            alpha=alpha,
            delta=delta,
            n_cal=feas.n_cal,
            n_fail_cal=n_fail,
            prevalence_measured=feas.prevalence_measured,
            state="REFUSED",
            min_n_required=n0,
            refusal_reason="no_threshold_met_cp_ucb_bound_on_fail_fnr",
            code_hash=c_hash,
        )
        return StratumPolicyResult(
            stratum=stratum,
            method="pac_mondrian_fail",
            tau_pass=None,
            tau_fail_high=tau_fail_high,
            state="REFUSED",
            certification=cert,
            n_grid_tested=tested,
        )

    emp_fnr = round(best_fn / max(1, n_fail), 6)
    cert = CertificationRecord(
        stratum=stratum,
        method="pac_mondrian_fail",
        alpha=alpha,
        delta=delta,
        n_cal=feas.n_cal,
        n_fail_cal=n_fail,
        prevalence_measured=feas.prevalence_measured,
        recall_measured=round(1.0 - emp_fnr, 4),
        state="CERTIFIED",
        min_n_required=n0,
        code_hash=c_hash,
    )
    return StratumPolicyResult(
        stratum=stratum,
        method="pac_mondrian_fail",
        tau_pass=best_tau,
        tau_fail_high=tau_fail_high,
        state="CERTIFIED",
        certification=cert,
        n_grid_tested=tested,
        n_accepted_cal=best_acc,
        n_errors_cal=best_fn,
        empirical_risk_cal=emp_fnr,
        ucb_cal=best_ucb,
    )


def fit_pac_lec_fst(
    probs: np.ndarray,
    labels: np.ndarray,
    *,
    stratum: str,
    alpha: float = 0.05,
    delta: float = 0.05,
    tau_fail_high: float | None = None,
    grid: Sequence[float] | None = None,
    error_mode: Literal["non_pass", "fail_only"] = "fail_only",
    symbolic_auto_fail_mask: np.ndarray | None = None,
    policy_version: str = "v0.4.0",
) -> StratumPolicyResult:
    """PAC Fixed-Sequence Testing on selection-conditioned error rate E[err]/E[acc] (HC-ROCP)."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    sym_fail = (
        np.asarray(symbolic_auto_fail_mask, dtype=bool)
        if symbolic_auto_fail_mask is not None
        else np.zeros(len(y), dtype=bool)
    )
    feas = check_feasibility(y, alpha=alpha, delta=delta, error_mode=error_mode)
    n0 = feas.min_n_zero_error
    err_mask = (y == 1) if error_mode == "fail_only" else (y != 0)
    c_hash = compute_code_hash("pac_lec_fst", stratum, f"{alpha}", f"{delta}", error_mode, policy_version)

    cand_grid = (
        sorted((round(float(v), 4) for v in grid), reverse=True)
        if grid is not None
        else [round(0.995 - 0.005 * k, 4) for k in range(100)]
    )

    # Label-free covariate power filter: keep only thresholds with accepted count n(t) >= n_0
    eligible: list[tuple[float, np.ndarray]] = []
    for tau in cand_grid:
        sel = (~sym_fail) & (p[:, 0] >= tau)
        if tau_fail_high is not None:
            sel &= p[:, 1] < tau_fail_high
        if int(np.sum(sel)) >= n0:
            eligible.append((tau, sel))

    if not eligible:
        cert = CertificationRecord(
            stratum=stratum,
            method="pac_lec_fst",
            alpha=alpha,
            delta=delta,
            n_cal=feas.n_cal,
            n_fail_cal=feas.n_fail_cal,
            prevalence_measured=feas.prevalence_measured,
            state="REFUSED",
            min_n_required=n0,
            refusal_reason=f"no_threshold_with_accepted_n_ge_{n0}",
            code_hash=c_hash,
        )
        return StratumPolicyResult(
            stratum=stratum,
            method="pac_lec_fst",
            tau_pass=None,
            tau_fail_high=tau_fail_high,
            state="REFUSED",
            certification=cert,
        )

    best_tau: float | None = None
    best_acc = 0
    best_err = 0
    best_ucb: float | None = None
    tested = 0

    for tau, sel in eligible:
        tested += 1
        n_acc = int(np.sum(sel))
        n_err = int(np.sum(err_mask & sel))
        ucb = one_sided_clopper_pearson_ucb(n_err, n_acc, delta=delta)
        if ucb <= alpha:
            best_tau = tau
            best_acc = n_acc
            best_err = n_err
            best_ucb = round(float(ucb), 6)
        else:
            break

    if best_tau is None:
        cert = CertificationRecord(
            stratum=stratum,
            method="pac_lec_fst",
            alpha=alpha,
            delta=delta,
            n_cal=feas.n_cal,
            n_fail_cal=feas.n_fail_cal,
            prevalence_measured=feas.prevalence_measured,
            state="REFUSED",
            min_n_required=n0,
            refusal_reason="fixed_sequence_cp_ucb_exceeded_alpha",
            code_hash=c_hash,
        )
        return StratumPolicyResult(
            stratum=stratum,
            method="pac_lec_fst",
            tau_pass=None,
            tau_fail_high=tau_fail_high,
            state="REFUSED",
            certification=cert,
            n_grid_tested=tested,
        )

    emp_risk = round(best_err / max(1, best_acc), 6)
    cert = CertificationRecord(
        stratum=stratum,
        method="pac_lec_fst",
        alpha=alpha,
        delta=delta,
        n_cal=feas.n_cal,
        n_fail_cal=feas.n_fail_cal,
        prevalence_measured=feas.prevalence_measured,
        state="CERTIFIED",
        min_n_required=n0,
        code_hash=c_hash,
    )
    return StratumPolicyResult(
        stratum=stratum,
        method="pac_lec_fst",
        tau_pass=best_tau,
        tau_fail_high=tau_fail_high,
        state="CERTIFIED",
        certification=cert,
        n_grid_tested=tested,
        n_accepted_cal=best_acc,
        n_errors_cal=best_err,
        empirical_risk_cal=emp_risk,
        ucb_cal=best_ucb,
    )


def apply_3way_policy(
    probs: np.ndarray,
    *,
    tau_pass: float | None,
    tau_fail_high: float | None = None,
    stage0_blocked_mask: np.ndarray | None = None,
    symbolic_violation_mask: np.ndarray | None = None,
    is_ood_mask: np.ndarray | None = None,
) -> tuple[list[Verdict3Way], list[str]]:
    """Apply the 3-way asymmetric policy (AUTO_PASS / REVIEW / AUTO_FAIL), retiring argmax."""
    p = np.asarray(probs, dtype=np.float64)
    n = len(p)
    s0 = np.asarray(stage0_blocked_mask, dtype=bool) if stage0_blocked_mask is not None else np.zeros(n, dtype=bool)
    sym = (
        np.asarray(symbolic_violation_mask, dtype=bool)
        if symbolic_violation_mask is not None
        else np.zeros(n, dtype=bool)
    )
    ood = np.asarray(is_ood_mask, dtype=bool) if is_ood_mask is not None else np.zeros(n, dtype=bool)

    verdicts: list[Verdict3Way] = []
    reasons: list[str] = []
    for i in range(n):
        if s0[i]:
            verdicts.append("AUTO_FAIL")
            reasons.append("STAGE0_DETERMINISTIC_INJECTION")
        elif sym[i]:
            verdicts.append("AUTO_FAIL")
            reasons.append("SYMBOLIC_VIOLATION")
        elif tau_fail_high is not None and p[i, 1] >= tau_fail_high:
            verdicts.append("AUTO_FAIL")
            reasons.append("MODEL_HIGH_CONF_FAIL")
        elif ood[i]:
            verdicts.append("REVIEW")
            reasons.append("OOD_ESCALATE")
        elif tau_pass is not None and p[i, 0] >= tau_pass:
            verdicts.append("AUTO_PASS")
            reasons.append("PAC_CERTIFIED_PASS")
        else:
            verdicts.append("REVIEW")
            reasons.append("UNCERTIFIED_OR_UNCERTAIN")
    return verdicts, reasons


def min_n_for_mondrian_fail(alpha: float = 0.05, delta: float = 0.05) -> int:
    """Convenience wrapper returning exact zero-error n_FAIL floor."""
    return int(math.ceil(math.log(delta) / math.log(1.0 - alpha)))
