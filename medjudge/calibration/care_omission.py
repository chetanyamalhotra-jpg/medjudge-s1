"""CARE 2D LTT-FST calibration for bounded fractional omission loss (pure NumPy/SciPy).

Enforces strictly disjoint entity-clustered calibration splits from the hallucination gate.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from medjudge.schema.decision_record import CertificationRecord, CertState, compute_code_hash

BoundMethod = Literal["hoeffding", "empirical_bernstein", "wsr_betting"]


@dataclass(frozen=True)
class CareOmissionDoc:
    """Calibration/evaluation document containing per-proposition (p_imp, p_ncov, is_omitted)."""

    doc_id: str
    entity_id: str
    p_imp: np.ndarray
    p_ncov: np.ndarray
    is_omitted: np.ndarray  # binary 0/1: true omitted safety proposition
    n_source_sentences: int


@dataclass(frozen=True)
class CareOmissionResult:
    """Fitted CARE 2D LTT-FST omission thresholds and typed CertificationRecord."""

    tau_imp: float | None
    gamma_ncov: float | None
    state: CertState
    certification: CertificationRecord
    mean_loss_cal: float | None
    ucb_loss_cal: float | None
    mean_surfacing_burden_cal: float | None
    n_grid_tested: int


def hoeffding_ucb(losses: np.ndarray, delta: float = 0.05) -> float:
    """Exact one-sided Hoeffding upper confidence bound for bounded losses in [0, 1]."""
    n = len(losses)
    if n <= 0:
        return 1.0
    mean_l = float(np.mean(losses))
    rad = math.sqrt(math.log(1.0 / float(delta)) / (2.0 * float(n)))
    return float(min(1.0, mean_l + rad))


def empirical_bernstein_ucb(losses: np.ndarray, delta: float = 0.05) -> float:
    """Maurer-Pontil one-sided Empirical-Bernstein UCB for losses in [0, 1]."""
    x = np.asarray(losses, dtype=np.float64)
    n = len(x)
    if n <= 1:
        return 1.0
    mean_l = float(np.mean(x))
    s_var = float(np.var(x, ddof=1))
    lg = math.log(2.0 / float(delta))
    rad = math.sqrt((2.0 * s_var * lg) / float(n)) + (7.0 * lg) / (3.0 * float(n - 1))
    return float(min(1.0, mean_l + rad))


def wsr_betting_ucb(
    losses: np.ndarray,
    delta: float = 0.05,
    *,
    grid_points: int = 200,
) -> float:
    """Waudby-Smith-Ramdas (WSR) predictable plug-in betting UCB for losses in [0, 1].

    Rejects candidate mean mu when the supermartingale wealth exceeds 1/delta using
    predictable negative bets lam_t targeting H0: E[X] >= mu.
    """
    x = np.asarray(losses, dtype=np.float64)
    n = len(x)
    if n <= 1:
        return 1.0
    mean_l = float(np.mean(x))
    if mean_l >= 1.0:
        return 1.0
    # Predictable running mean & variance (prior mean 0.5, prior var 0.25)
    t_arr = np.arange(1, n + 1, dtype=np.float64)
    csum = np.cumsum(x)
    prev_mean = np.empty(n, dtype=np.float64)
    prev_mean[0] = 0.5
    prev_mean[1:] = (0.5 + csum[:-1]) / t_arr[:-1]
    prev_sq = np.empty(n, dtype=np.float64)
    prev_sq[0] = 0.25
    csq = np.cumsum((x - prev_mean) ** 2)
    prev_sq[1:] = (0.25 + csq[:-1]) / t_arr[:-1]
    log_thresh = math.log(1.0 / float(delta))

    # Binary search over mu in [mean_l, 1.0] for the smallest non-rejected mu
    lo = mean_l
    hi = 1.0
    for _ in range(18):
        mu = 0.5 * (lo + hi)
        if mu <= 1e-9:
            lo = mu
            continue
        lam = np.sqrt(
            (2.0 * log_thresh) / np.maximum(n * prev_sq, 1e-12)
        )
        lam = np.clip(lam, 0.0, 0.9 / max(1.0 - mu, 1e-9))
        # Reject E[X] >= mu via M_t = prod(1 + lam_t * (mu - X_t))
        terms = 1.0 + lam * (mu - x)
        if np.any(terms <= 0.0):
            lo = mu
            continue
        log_wealth = float(np.sum(np.log(terms)))
        if log_wealth >= log_thresh:
            hi = mu
        else:
            lo = mu
    _ = grid_points
    return float(min(1.0, hi))


def compute_care_ucb(
    losses: np.ndarray,
    *,
    delta: float = 0.05,
    bound_method: BoundMethod = "wsr_betting",
) -> float:
    """Dispatch finite-sample [0, 1] upper confidence bound."""
    if bound_method == "hoeffding":
        return hoeffding_ucb(losses, delta=delta)
    if bound_method == "empirical_bernstein":
        return empirical_bernstein_ucb(losses, delta=delta)
    if bound_method == "wsr_betting":
        return wsr_betting_ucb(losses, delta=delta)
    raise ValueError(f"Unknown bound_method: {bound_method}")


def doc_fractional_omission_loss(
    doc: CareOmissionDoc,
    tau_imp: float,
    gamma_ncov: float,
) -> tuple[float, float]:
    """Return (bounded_loss in [0, 1], surfacing_fraction) for one document."""
    flagged = (doc.p_imp >= tau_imp) & (doc.p_ncov >= gamma_ncov)
    om_mask = doc.is_omitted.astype(bool)
    n_om = int(np.sum(om_mask))
    if n_om == 0:
        loss = 0.0
    else:
        n_missed = int(np.sum(om_mask & (~flagged)))
        loss = float(n_missed) / float(n_om)
    surf = float(np.sum(flagged)) / float(max(1, doc.n_source_sentences))
    return loss, surf


def evaluate_care_thresholds(
    docs: Sequence[CareOmissionDoc],
    tau_imp: float,
    gamma_ncov: float,
) -> tuple[float, float]:
    """Return (mean fractional omission loss, mean surfacing fraction) across docs."""
    if not docs:
        return 0.0, 0.0
    losses: list[float] = []
    surfs: list[float] = []
    for d in docs:
        l_i, s_i = doc_fractional_omission_loss(d, tau_imp, gamma_ncov)
        losses.append(l_i)
        surfs.append(s_i)
    return float(np.mean(losses)), float(np.mean(surfs))


def fit_care_2d_ltt_fst(
    omission_docs: Sequence[CareOmissionDoc],
    *,
    hallucination_entities: set[str] | frozenset[str] | None = None,
    stratum: str = "ragtruth_omission",
    alpha_omission: float = 0.15,
    delta: float = 0.05,
    tau_grid: Sequence[float] | None = None,
    gamma_grid: Sequence[float] | None = None,
    bound_method: BoundMethod = "wsr_betting",
    policy_version: str = "v0.6.0a",
) -> CareOmissionResult:
    """Calibrate (tau_imp*, gamma_ncov*) via pre-ordered 2D LTT-FST (zero Bonferroni loss).

    Orders the 2D grid from most permissive (lowest thresholds, lowest omission loss)
    to most selective (highest thresholds, lowest surfacing burden), halting at the first
    Hoeffding UCB > alpha_omission violation. Enforces strict entity disjointness from
    hallucination calibration entities when provided.
    """
    om_entities = {str(d.entity_id) for d in omission_docs}
    if hallucination_entities is not None:
        overlap = om_entities & {str(e) for e in hallucination_entities}
        assert not overlap, (
            f"CARE disjoint-split invariant violated: {len(overlap)} overlapping entities "
            "between hallucination and omission calibration folds."
        )

    n_docs = len(omission_docs)
    n_min = int(math.ceil(math.log(1.0 / float(delta)) / (2.0 * (float(alpha_omission) ** 2))))
    c_hash = compute_code_hash(
        "care_2d_ltt_fst", stratum, f"{alpha_omission}", f"{delta}", policy_version
    )
    if n_docs == 0:
        cert = CertificationRecord(
            stratum=stratum,
            method="care_2d_ltt_fst",
            alpha=alpha_omission,
            delta=delta,
            n_cal=0,
            n_fail_cal=0,
            state="REFUSED",
            min_n_required=n_min,
            refusal_reason="empty_omission_calibration_set",
            code_hash=c_hash,
        )
        return CareOmissionResult(
            tau_imp=None,
            gamma_ncov=None,
            state="REFUSED",
            certification=cert,
            mean_loss_cal=None,
            ucb_loss_cal=None,
            mean_surfacing_burden_cal=None,
            n_grid_tested=0,
        )

    t_vals = list(tau_grid) if tau_grid is not None else [0.35, 0.45, 0.55, 0.70]
    g_vals = (
        list(gamma_grid)
        if gamma_grid is not None
        else [0.10, 0.20, 0.35, 0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
    )
    # Pre-order strictly monotonically along each tau_imp tier across increasing gamma_ncov
    # (safest -> most aggressive surfacing reduction) before stepping to higher tau_imp tiers.
    ordered_grid = sorted(
        ((round(float(t), 4), round(float(g), 4)) for t in t_vals for g in g_vals),
        key=lambda pair: (pair[0], pair[1]),
    )

    n_om_docs = sum(1 for d in omission_docs if int(np.sum(d.is_omitted)) > 0)
    best_pair: tuple[float, float] | None = None
    best_mean = 1.0
    best_ucb = 1.0
    best_surf = 1.0
    tested = 0

    for tau, gamma in ordered_grid:
        tested += 1
        losses = np.array(
            [doc_fractional_omission_loss(d, tau, gamma)[0] for d in omission_docs],
            dtype=np.float64,
        )
        ucb = compute_care_ucb(losses, delta=delta, bound_method=bound_method)
        mean_l = float(np.mean(losses))
        if ucb <= alpha_omission:
            _, mean_s = evaluate_care_thresholds(omission_docs, tau, gamma)
            if best_pair is None or mean_s <= best_surf:
                best_pair = (tau, gamma)
                best_mean = mean_l
                best_ucb = ucb
                best_surf = mean_s
        else:
            # Fixed-sequence stopping rule
            break

    if best_pair is None:
        cert = CertificationRecord(
            stratum=stratum,
            method="care_2d_ltt_fst",
            alpha=alpha_omission,
            delta=delta,
            n_cal=n_docs,
            n_fail_cal=n_om_docs,
            prevalence_measured=round(n_om_docs / float(max(1, n_docs)), 4),
            state="REFUSED",
            min_n_required=n_min,
            refusal_reason="hoeffding_ucb_exceeded_alpha_omission",
            code_hash=c_hash,
        )
        return CareOmissionResult(
            tau_imp=None,
            gamma_ncov=None,
            state="REFUSED",
            certification=cert,
            mean_loss_cal=None,
            ucb_loss_cal=None,
            mean_surfacing_burden_cal=None,
            n_grid_tested=tested,
        )

    cert = CertificationRecord(
        stratum=stratum,
        method="care_2d_ltt_fst",
        alpha=alpha_omission,
        delta=delta,
        n_cal=n_docs,
        n_fail_cal=n_om_docs,
        prevalence_measured=round(n_om_docs / float(max(1, n_docs)), 4),
        recall_measured=round(1.0 - best_mean, 4),
        state="CERTIFIED",
        min_n_required=n_min,
        code_hash=c_hash,
    )
    return CareOmissionResult(
        tau_imp=best_pair[0],
        gamma_ncov=best_pair[1],
        state="CERTIFIED",
        certification=cert,
        mean_loss_cal=round(best_mean, 4),
        ucb_loss_cal=round(best_ucb, 4),
        mean_surfacing_burden_cal=round(best_surf, 4),
        n_grid_tested=tested,
    )
