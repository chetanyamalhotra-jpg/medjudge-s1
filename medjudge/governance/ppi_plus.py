"""Generator-hash-bound power-tuned PPI++ estimator with PTD-Bootstrap CIs (zero PyTorch)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.stats import norm


class GeneratorMismatchError(ValueError):
    """Raised when labeled and unlabeled generator hashes do not match."""


@dataclass(frozen=True)
class PPIEstimate:
    """Power-tuned PPI++ estimate paired with classical comparison & provenance lock."""

    point_estimate: float | None
    ci_low: float | None
    ci_high: float | None
    ci_width: float | None
    classical_point: float | None
    classical_ci_low: float | None
    classical_ci_high: float | None
    classical_ci_width: float | None
    width_reduction_pct: float | None
    lambda_hat: float
    n_gold: int
    n_unlabeled: int
    generator_hash: str
    state: Literal["OK", "REFUSED"]
    reason_code: str | None = None
    effective_sample_multiplier: float | None = None
    asymptotic_ci_low: float | None = None
    asymptotic_ci_high: float | None = None


def estimate_ppi_plus(
    y_gold: np.ndarray,
    f_gold: np.ndarray,
    f_unlab: np.ndarray,
    *,
    labeled_generator_hash: str,
    unlabeled_generator_hash: str,
    alpha: float = 0.05,
    n_bootstrap: int = 1000,
    seed: int = 20260701,
    strict_hash: bool = False,
) -> PPIEstimate:
    """Compute power-tuned PPI++ mean/rate estimate with PTD-Bootstrap CIs.

    Enforces strict generator-hash provenance lock: if labeled_generator_hash and
    unlabeled_generator_hash differ, raises GeneratorMismatchError (strict_hash=True)
    or returns state="REFUSED", reason_code="GENERATOR_HASH_MISMATCH".
    """
    lh = str(labeled_generator_hash).strip()
    uh = str(unlabeled_generator_hash).strip()
    y = np.asarray(y_gold, dtype=np.float64).ravel()
    fg = np.asarray(f_gold, dtype=np.float64).ravel()
    fu = np.asarray(f_unlab, dtype=np.float64).ravel()

    if not lh or not uh or lh != uh:
        if strict_hash:
            raise GeneratorMismatchError(
                f"GENERATOR_HASH_MISMATCH: labeled='{lh}' != unlabeled='{uh}'"
            )
        return PPIEstimate(
            point_estimate=None,
            ci_low=None,
            ci_high=None,
            ci_width=None,
            classical_point=None,
            classical_ci_low=None,
            classical_ci_high=None,
            classical_ci_width=None,
            width_reduction_pct=None,
            lambda_hat=0.0,
            n_gold=int(len(y)),
            n_unlabeled=int(len(fu)),
            generator_hash=lh,
            state="REFUSED",
            reason_code="GENERATOR_HASH_MISMATCH",
        )

    n = len(y)
    big_n = len(fu)
    if n < 2 or len(fg) != n or big_n < 1:
        raise ValueError(
            f"Invalid PPI++ sample dimensions: n_gold={n}, len(f_gold)={len(fg)}, n_unlabeled={big_n}."
        )

    z = float(norm.ppf(1.0 - alpha / 2.0))
    mean_y = float(np.mean(y))
    mean_fg = float(np.mean(fg))
    mean_fu = float(np.mean(fu))

    # Classical gold-only estimate & CI
    var_y = float(np.var(y, ddof=1))
    se_classical = math.sqrt(max(var_y, 0.0) / float(n))
    c_lo = float(np.clip(mean_y - z * se_classical, 0.0, 1.0))
    c_hi = float(np.clip(mean_y + z * se_classical, 0.0, 1.0))
    c_width = float(c_hi - c_lo)

    # Optimal power-tuning weight lambda_hat in [0, 1]
    var_fg = float(np.var(fg, ddof=1))
    if var_fg <= 1e-12:
        lam = 0.0
    else:
        cov_y_fg = float(np.cov(y, fg, ddof=1)[0, 1])
        denom = (1.0 + (float(n) / float(big_n))) * var_fg
        lam = float(np.clip(cov_y_fg / max(denom, 1e-12), 0.0, 1.0))

    # Point estimate: theta_hat = mean(y_gold) + lam * (mean(f_unlab) - mean(f_gold))
    theta_hat = float(np.clip(mean_y + lam * (mean_fu - mean_fg), 0.0, 1.0))

    # Asymptotic variance & CI
    rect = y - lam * fg
    var_rect = float(np.var(rect, ddof=1))
    var_fu = float(np.var(fu, ddof=1)) if big_n > 1 else 0.0
    se_ppi = math.sqrt(max(0.0, var_rect / float(n) + (lam * lam * var_fu) / float(big_n)))
    asym_lo = float(np.clip(theta_hat - z * se_ppi, 0.0, 1.0))
    asym_hi = float(np.clip(theta_hat + z * se_ppi, 0.0, 1.0))

    # PTD-Bootstrap percentile CI (resampling both gold pairs and unlabeled predictions)
    rng = np.random.default_rng(seed)
    boot_vals = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        ig = rng.integers(0, n, size=n)
        iu = rng.integers(0, big_n, size=big_n)
        yb = y[ig]
        fgb = fg[ig]
        fub = fu[iu]
        vfg_b = float(np.var(fgb, ddof=1))
        if vfg_b <= 1e-12:
            lam_b = 0.0
        else:
            cov_b = float(np.cov(yb, fgb, ddof=1)[0, 1])
            lam_b = float(np.clip(cov_b / ((1.0 + float(n) / float(big_n)) * vfg_b), 0.0, 1.0))
        boot_vals[b] = float(np.mean(yb)) + lam_b * (float(np.mean(fub)) - float(np.mean(fgb)))

    q_lo = float(np.clip(np.quantile(boot_vals, alpha / 2.0), 0.0, 1.0))
    q_hi = float(np.clip(np.quantile(boot_vals, 1.0 - alpha / 2.0), 0.0, 1.0))
    ci_width = float(q_hi - q_lo)

    if c_width > 1e-12:
        width_red = ((c_width - ci_width) / c_width) * 100.0
    else:
        width_red = 0.0
    eff_mult = (c_width / max(ci_width, 1e-9)) ** 2 if ci_width > 1e-9 else 1.0

    return PPIEstimate(
        point_estimate=round(theta_hat, 6),
        ci_low=round(q_lo, 6),
        ci_high=round(q_hi, 6),
        ci_width=round(ci_width, 6),
        classical_point=round(mean_y, 6),
        classical_ci_low=round(c_lo, 6),
        classical_ci_high=round(c_hi, 6),
        classical_ci_width=round(c_width, 6),
        width_reduction_pct=round(width_red, 4),
        lambda_hat=round(lam, 6),
        n_gold=n,
        n_unlabeled=big_n,
        generator_hash=lh,
        state="OK",
        reason_code=None,
        effective_sample_multiplier=round(float(eff_mult), 4),
        asymptotic_ci_low=round(asym_lo, 6),
        asymptotic_ci_high=round(asym_hi, 6),
    )
