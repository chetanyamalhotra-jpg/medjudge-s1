"""Calibration, decoupled local-accepted risk-coverage, and fragility audits."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.stats import beta

from medjudge.audit.adapters import AuditItem, AuditPrediction
from medjudge.eval.benchmarks import compute_brier_score, compute_ece
from medjudge.schemas.models import Verdict

_IDX = {Verdict.PASS: 0, Verdict.FAIL: 1, Verdict.UNKNOWN: 2}


def one_sided_95_ucb(failures: int, total: int) -> float | None:
    """Exact one-sided 95% Clopper-Pearson upper confidence bound on binary failure rate."""
    if total <= 0:
        return None
    if failures <= 0:
        return float(1.0 - 0.05 ** (1.0 / total))
    if failures >= total:
        return 1.0
    return float(beta.ppf(0.95, failures + 1, total - failures))


def audit_calibration_and_routing(
    items: Sequence[AuditItem],
    predictions: Sequence[AuditPrediction],
    *,
    target_false_pass_rate: float = 0.02,
    tau_pass: float | None = None,
    tau_fail: float | None = None,
    grid_floor_pass: float = 0.50,
    grid_floor_fail: float = 0.90,
) -> dict[str, Any]:
    """Compute decoupled local-accepted vs. escalated metrics, UCBs, ECE, and fragility flags."""
    if len(items) != len(predictions):
        raise ValueError("items and predictions must have equal length")

    labeled_pairs = [
        (it, pr) for it, pr in zip(items, predictions, strict=True) if it.label is not None
    ]
    n_total = len(labeled_pairs)

    local_pairs = [(it, pr) for it, pr in labeled_pairs if pr.accepted_local]
    n_local = len(local_pairs)
    n_esc_conf = sum(1 for _, pr in labeled_pairs if pr.route_state == "escalated_confidence")
    n_esc_len = sum(1 for _, pr in labeled_pairs if pr.route_state == "escalated_length")

    n_auto_pass = sum(1 for _, pr in local_pairs if pr.verdict == Verdict.PASS)
    n_auto_fail = sum(1 for _, pr in local_pairs if pr.verdict == Verdict.FAIL)
    n_fp_strict = sum(
        1 for it, pr in local_pairs if pr.verdict == Verdict.PASS and it.label == Verdict.FAIL
    )
    n_nonpass_ap = sum(
        1 for it, pr in local_pairs if pr.verdict == Verdict.PASS and it.label != Verdict.PASS
    )
    n_local_correct = sum(1 for it, pr in local_pairs if pr.verdict == it.label)

    ucb_strict = one_sided_95_ucb(n_fp_strict, n_auto_pass)
    ucb_nonpass = one_sided_95_ucb(n_nonpass_ap, n_auto_pass)

    # Overall calibration metrics across items with probabilities & <=1024 length
    prob_pairs = [
        (it, pr)
        for it, pr in labeled_pairs
        if pr.probabilities is not None and pr.route_state != "escalated_length"
    ]
    cal_metrics: dict[str, Any] = {"n": len(prob_pairs)}
    if prob_pairs:
        probs_arr = np.array(
            [
                [
                    float(pr.probabilities.get("PASS", 0.0)),
                    float(pr.probabilities.get("FAIL", 0.0)),
                    float(pr.probabilities.get("UNKNOWN", 0.0)),
                ]
                for _, pr in prob_pairs
            ],
            dtype=np.float64,
        )
        labels_arr = np.array([_IDX[it.label] for it, _ in prob_pairs], dtype=np.int64)
        p_true = np.clip(probs_arr[np.arange(len(labels_arr)), labels_arr], 1e-12, 1.0)
        cal_metrics.update(
            {
                "nll": round(float(-np.mean(np.log(p_true))), 5),
                "ece": round(compute_ece(probs_arr, labels_arr), 5),
                "brier_multiclass": round(compute_brier_score(probs_arr, labels_arr), 5),
            }
        )

    fragility_flags: list[str] = []
    if n_local < 30:
        fragility_flags.append("small_n_accepted_lt_30")
    if tau_pass is not None and tau_pass <= grid_floor_pass + 1e-9:
        fragility_flags.append("grid_floor_hit_pass")
    if tau_fail is not None and tau_fail <= grid_floor_fail + 1e-9:
        fragility_flags.append("grid_floor_hit_fail")
    if ucb_strict is not None and ucb_strict > target_false_pass_rate:
        fragility_flags.append("ucb_exceeds_target")

    return {
        "n_total": n_total,
        "local_coverage": round(n_local / max(1, n_total), 4),
        "local_accepted_subset": {
            "n_accepted": n_local,
            "n_auto_pass": n_auto_pass,
            "n_auto_fail": n_auto_fail,
            "accepted_accuracy": round(n_local_correct / n_local, 4) if n_local > 0 else None,
            "n_false_pass": n_fp_strict,
            "empirical_false_pass_rate": round(n_fp_strict / n_auto_pass, 6)
            if n_auto_pass > 0
            else None,
            "false_pass_one_sided_95_ucb": round(ucb_strict, 6)
            if ucb_strict is not None
            else None,
            "n_nonpass_on_autopass": n_nonpass_ap,
            "nonpass_one_sided_95_ucb": round(ucb_nonpass, 6)
            if ucb_nonpass is not None
            else None,
        },
        "escalated_subset": {
            "n_escalated_total": n_total - n_local,
            "n_escalated_confidence": n_esc_conf,
            "n_escalated_length": n_esc_len,
        },
        "calibration_metrics": cal_metrics,
        "fragility_flags": fragility_flags,
    }
