"""Multi-judge reliability, residual error correlation & prevalence-enforced metrics (zero PyTorch)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, model_validator
from scipy.stats import binomtest


@dataclass(frozen=True)
class PassPowerSummary:
    """Summary of pass^k and fail@k across items with bootstrap 95% CIs."""

    k: int
    n_items: int
    pass_power_k: float
    pass_power_k_ci95: tuple[float, float]
    fail_at_k: float
    fail_at_k_ci95: tuple[float, float]


@dataclass(frozen=True)
class JudgePanelReport:
    """Pairwise residual error correlation, McNemar p-values & effective independent judges."""

    k_judges: int
    n_items: int
    judge_names: tuple[str, ...]
    rho_matrix: list[list[float]]
    mcnemar_p_matrix: list[list[float]]
    rho_bar: float
    n_eff: float


def pass_power_k(
    per_item_pass_rates: Sequence[float] | np.ndarray,
    k: int = 3,
    *,
    n_bootstrap: int = 1000,
    seed: int = 20260702,
) -> PassPowerSummary:
    """Estimate mean pass^k (all k runs succeed) and fail@k with bootstrap 95% CIs."""
    if k < 1:
        raise ValueError(f"k must be >= 1; got {k}")
    p = np.asarray(per_item_pass_rates, dtype=np.float64).ravel()
    if len(p) == 0:
        raise ValueError("per_item_pass_rates must be non-empty.")
    p = np.clip(p, 0.0, 1.0)
    ppk_arr = p**k
    fak_arr = 1.0 - (p**k)  # probability at least 1 failure in k independent trials

    rng = np.random.default_rng(seed)
    n = len(p)
    b_ppk = np.empty(n_bootstrap, dtype=np.float64)
    b_fak = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        b_ppk[b] = float(np.mean(ppk_arr[idx]))
        b_fak[b] = float(np.mean(fak_arr[idx]))

    return PassPowerSummary(
        k=k,
        n_items=n,
        pass_power_k=round(float(np.mean(ppk_arr)), 6),
        pass_power_k_ci95=(
            round(float(np.quantile(b_ppk, 0.025)), 6),
            round(float(np.quantile(b_ppk, 0.975)), 6),
        ),
        fail_at_k=round(float(np.mean(fak_arr)), 6),
        fail_at_k_ci95=(
            round(float(np.quantile(b_fak, 0.025)), 6),
            round(float(np.quantile(b_fak, 0.975)), 6),
        ),
    )


def judge_panel_independence(
    correctness_matrix: np.ndarray,
    *,
    judge_names: Sequence[str] | None = None,
) -> JudgePanelReport:
    """Compute pairwise error correlation rho_err, exact McNemar p, and effective panel size n_eff.

    Args:
        correctness_matrix: Shape (n_items, K_judges) binary {0, 1} correctness array.
    """
    mat = np.asarray(correctness_matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[1] < 2 or mat.shape[0] < 2:
        raise ValueError(
            f"correctness_matrix must have shape (n >= 2, K >= 2); got {mat.shape}"
        )
    n, k = mat.shape
    err = 1.0 - mat
    names = tuple(judge_names) if judge_names is not None else tuple(f"judge_{i}" for i in range(k))
    if len(names) != k:
        raise ValueError(f"Expected {k} judge_names; got {len(names)}")

    rho_mat = np.eye(k, dtype=np.float64)
    mcn_mat = np.ones((k, k), dtype=np.float64)
    off_diag: list[float] = []

    for i in range(k):
        for j in range(i + 1, k):
            ei, ej = err[:, i], err[:, j]
            si, sj = float(np.std(ei)), float(np.std(ej))
            if si <= 1e-12 or sj <= 1e-12:
                rho = 0.0 if (si > 1e-12 or sj > 1e-12) else 1.0
            else:
                rho = float(np.corrcoef(ei, ej)[0, 1])
            rho_mat[i, j] = rho_mat[j, i] = rho
            off_diag.append(rho)

            # Exact two-sided McNemar test on discordant pairs (b, c)
            b = int(np.sum((mat[:, i] == 1) & (mat[:, j] == 0)))
            c = int(np.sum((mat[:, i] == 0) & (mat[:, j] == 1)))
            disc = b + c
            pval = float(binomtest(b, disc, 0.5).pvalue) if disc > 0 else 1.0
            mcn_mat[i, j] = mcn_mat[j, i] = pval

    rho_bar = float(np.mean(off_diag)) if off_diag else 0.0
    n_eff = float(k) / (1.0 + float(k - 1) * max(0.0, rho_bar))

    return JudgePanelReport(
        k_judges=k,
        n_items=n,
        judge_names=names,
        rho_matrix=[[round(float(v), 6) for v in row] for row in rho_mat],
        mcnemar_p_matrix=[[round(float(v), 6) for v in row] for row in mcn_mat],
        rho_bar=round(rho_bar, 6),
        n_eff=round(n_eff, 6),
    )


class PrevalencePairedMetric(BaseModel):
    """Prevalence-enforced clinical metric schema.

    Refuses to validate or serialize recall/sensitivity/PPV/FPR without
    measured prevalence and exact n_pos / n_total counts.
    """

    model_config = ConfigDict(frozen=True)

    metric_name: str
    value: float
    prevalence_measured: float | None = None
    n_pos: int | None = None
    n_total: int | None = None

    @model_validator(mode="after")
    def _require_prevalence_and_counts(self) -> PrevalencePairedMetric:
        if self.prevalence_measured is None or self.n_pos is None or self.n_total is None:
            raise ValueError(
                "PrevalencePairedMetric requires prevalence_measured, n_pos, and n_total."
            )
        if self.n_total <= 0 or not (0 <= self.n_pos <= self.n_total):
            raise ValueError(f"Invalid counts: n_pos={self.n_pos}, n_total={self.n_total}")
        return self

    def to_safe_dict(self) -> dict[str, Any]:
        """Serialize enforcing prevalence & exact denominator presence."""
        return self.model_dump(mode="json")
