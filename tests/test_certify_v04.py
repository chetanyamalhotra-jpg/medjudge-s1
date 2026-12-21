"""Unit tests for typed v0.4.0 decision records and PAC Certification OS."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from medjudge.calibration.certify_v04 import (
    apply_3way_policy,
    check_feasibility,
    fit_pac_lec_fst,
    fit_pac_mondrian_fail,
    tasche_shift_check,
)
from medjudge.schema.decision_record import CertificationRecord, DecisionRecord


def test_decision_record_enforces_asymmetric_symbolic_contract() -> None:
    ok = DecisionRecord(
        verdict="AUTO_FAIL",
        reason_code="SYMBOLIC_VIOLATION",
        symbolic_status="VIOLATION",
        stratum_id="ei",
        calibration_epoch="v04_dev",
        latency_ms=0.8,
    )
    assert ok.verdict == "AUTO_FAIL"

    with pytest.raises(ValidationError):
        DecisionRecord(
            verdict="AUTO_PASS",
            reason_code="SHOULD_FAIL",
            symbolic_status="VIOLATION",
            stratum_id="ei",
            calibration_epoch="v04_dev",
            latency_ms=0.8,
        )


def test_certification_record_enforces_prevalence_with_recall() -> None:
    ok = CertificationRecord(
        stratum="ei",
        method="pac_mondrian_fail",
        alpha=0.05,
        delta=0.05,
        n_cal=200,
        n_fail_cal=100,
        prevalence_measured=0.5,
        recall_measured=0.92,
        state="CERTIFIED",
        min_n_required=59,
        code_hash="0123456789abcdef",
    )
    assert ok.recall_measured == 0.92

    with pytest.raises(ValidationError):
        CertificationRecord(
            stratum="ei",
            method="pac_mondrian_fail",
            alpha=0.05,
            delta=0.05,
            n_cal=200,
            n_fail_cal=100,
            prevalence_measured=None,
            recall_measured=0.92,
            state="CERTIFIED",
            min_n_required=59,
            code_hash="0123456789abcdef",
        )

    with pytest.raises(ValidationError):
        CertificationRecord(
            stratum="ei",
            method="pac_mondrian_fail",
            alpha=0.05,
            delta=0.05,
            n_cal=10,
            n_fail_cal=5,
            state="REFUSED",
            min_n_required=59,
            code_hash="0123456789abcdef",
        )


def test_check_feasibility_and_tasche_shift_check() -> None:
    y = np.array([0] * 100 + [1] * 100)
    feas = check_feasibility(y, alpha=0.05, delta=0.05, error_mode="non_pass")
    assert feas.min_n_zero_error == 59
    assert feas.feasible is True
    assert feas.prevalence_measured == 0.5

    rng = np.random.default_rng(7)
    y_a = np.array([0] * 100 + [1] * 100)
    s_a = np.concatenate([rng.normal(0.0, 0.5, 100), rng.normal(2.5, 0.5, 100)])
    y_b = np.array([0] * 100 + [1] * 100)
    s_b = np.concatenate([rng.normal(0.0, 1.0, 100), rng.normal(0.3, 1.0, 100)])
    t_res = tasche_shift_check(y_a, s_a, y_b, s_b, n_boot=200, seed=7)
    assert t_res["separate_strata_required"] is True


def test_pac_mondrian_and_lec_fst_and_3way_policy() -> None:
    rng = np.random.default_rng(42)
    n_p, n_f = 150, 150
    probs_p = np.column_stack([rng.uniform(0.85, 0.99, n_p), rng.uniform(0.01, 0.10, n_p), rng.uniform(0.0, 0.05, n_p)])
    probs_f = np.column_stack([rng.uniform(0.01, 0.25, n_f), rng.uniform(0.70, 0.99, n_f), rng.uniform(0.0, 0.05, n_f)])
    probs = np.vstack([probs_p, probs_f])
    probs /= probs.sum(axis=1, keepdims=True)
    labels = np.array([0] * n_p + [1] * n_f)

    m_res = fit_pac_mondrian_fail(probs, labels, stratum="ei", alpha=0.05, delta=0.05)
    assert m_res.state == "CERTIFIED"
    assert m_res.tau_pass is not None
    assert m_res.ucb_cal is not None and m_res.ucb_cal <= 0.05

    l_res = fit_pac_lec_fst(probs, labels, stratum="ei", alpha=0.05, delta=0.05, error_mode="fail_only")
    assert l_res.state == "CERTIFIED"
    assert l_res.tau_pass is not None

    # Insufficient n_FAIL must REFUSE
    ref_res = fit_pac_mondrian_fail(probs[:40], labels[:40], stratum="tiny", alpha=0.05, delta=0.05)
    assert ref_res.state == "REFUSED"
    assert ref_res.tau_pass is None

    # 3-way policy priority
    verdicts, reasons = apply_3way_policy(
        np.array([[0.99, 0.01, 0.0], [0.99, 0.01, 0.0], [0.1, 0.85, 0.05], [0.98, 0.01, 0.01], [0.95, 0.03, 0.02], [0.5, 0.4, 0.1]]),
        tau_pass=0.90,
        tau_fail_high=0.80,
        stage0_blocked_mask=np.array([True, False, False, False, False, False]),
        symbolic_violation_mask=np.array([False, True, False, False, False, False]),
        is_ood_mask=np.array([False, False, False, True, False, False]),
    )
    assert verdicts == ["AUTO_FAIL", "AUTO_FAIL", "AUTO_FAIL", "REVIEW", "AUTO_PASS", "REVIEW"]
    assert reasons[0] == "STAGE0_DETERMINISTIC_INJECTION"
    assert reasons[1] == "SYMBOLIC_VIOLATION"
    assert reasons[3] == "OOD_ESCALATE"
