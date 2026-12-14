"""Offline unit tests for VectorCalibrator and LTT conformal risk control."""

from __future__ import annotations

import numpy as np

from medjudge.calibration import (
    VectorCalibrator,
    fit_ltt_thresholds,
    fit_prior_shift_bias,
    min_n_for_zero_error_certification,
    one_sided_clopper_pearson_ucb,
)


def test_vector_scaling_recovers_prior_shifted_fail_recall() -> None:
    rng = np.random.default_rng(7)
    n = 300
    labels = np.array([0] * 100 + [1] * 100 + [2] * 100, dtype=np.int64)
    # Create logits with a strong negative bias against FAIL (index 1)
    logits = np.zeros((n, 3), dtype=np.float64)
    for i, y in enumerate(labels):
        logits[i, y] = 2.5
        logits[i] += rng.normal(0.0, 0.3, size=3)
    logits[:, 1] -= 3.0  # artificial prior collapse on FAIL

    raw_fail_rec = float(np.mean(np.argmax(logits, axis=1)[labels == 1] == 1))
    assert raw_fail_rec < 0.50

    cal = VectorCalibrator.fit(logits, labels, l2_reg=1e-3)
    probs = cal.predict_proba(logits)
    cal_fail_rec = float(np.mean(np.argmax(probs, axis=1)[labels == 1] == 1))
    assert cal_fail_rec > 0.90
    assert cal.fit_nll_after is not None and cal.fit_nll_before is not None
    assert cal.fit_nll_after < cal.fit_nll_before

    delta = fit_prior_shift_bias([0.8, 0.1, 0.1], [0.34, 0.33, 0.33])
    assert delta[1] > delta[0]


def test_ltt_clopper_pearson_ucb_and_certified_abstention() -> None:
    assert min_n_for_zero_error_certification(0.02, 0.05) == 149
    ucb_0_149 = one_sided_clopper_pearson_ucb(0, 149, delta=0.05)
    assert ucb_0_149 <= 0.02
    assert one_sided_clopper_pearson_ucb(0, 200, delta=0.05) < one_sided_clopper_pearson_ucb(0, 50, delta=0.05)

    # Small sample (n=20 < min_accepted=50) MUST return tau=None, certified_abstention=True
    probs_small = np.tile(np.array([[0.99, 0.005, 0.005]]), (20, 1))
    labels_small = np.zeros(20, dtype=np.int64)
    res_small = fit_ltt_thresholds(probs_small, labels_small, alpha_risk=0.02, min_accepted=50)
    assert res_small.pass_gate.tau is None
    assert res_small.pass_gate.certified_abstention is True
    assert res_small.pass_gate.reason == "insufficient_statistical_power_or_risk_exceeded"

    # Large clean sample (n=200, 0 errors) MUST certify PASS threshold <= 0.02 UCB
    probs_clean = np.tile(np.array([[0.985, 0.01, 0.005]]), (200, 1))
    labels_clean = np.zeros(200, dtype=np.int64)
    res_clean = fit_ltt_thresholds(probs_clean, labels_clean, alpha_risk=0.02, min_accepted=50)
    assert res_clean.pass_gate.certified_abstention is False
    assert res_clean.pass_gate.tau is not None
    assert res_clean.pass_gate.clopper_pearson_ucb is not None
    assert res_clean.pass_gate.clopper_pearson_ucb <= 0.02


def test_vector_scaling_l2_regularization_prevents_weight_collapse() -> None:
    rng = np.random.default_rng(19)
    n = 300
    labels = np.array([0] * 100 + [1] * 100 + [2] * 100, dtype=np.int64)
    logits = np.zeros((n, 3), dtype=np.float64)
    for i, y in enumerate(labels):
        logits[i, y] = 2.0
        logits[i] += rng.normal(0.0, 0.4, size=3)

    cal = VectorCalibrator.fit(logits, labels, l2_reg=1.0)
    assert min(cal.weights) >= 0.4
    assert max(abs(b) for b in cal.bias) <= 1.0


def test_ltt_skips_uncertifiable_high_thresholds_under_label_free_power_filter() -> None:
    # 55 items at 0.99 (< min_zero_n=149 at alpha=0.02) + 150 items at 0.95 (PASS) + 10 items at 0.90 (FAIL)
    probs = np.vstack(
        [
            np.tile(np.array([[0.99, 0.005, 0.005]]), (55, 1)),
            np.tile(np.array([[0.95, 0.03, 0.02]]), (150, 1)),
            np.tile(np.array([[0.90, 0.06, 0.04]]), (10, 1)),
        ]
    )
    labels = np.array([0] * 205 + [1] * 10, dtype=np.int64)
    res = fit_ltt_thresholds(probs, labels, alpha_risk=0.02, delta_conf=0.05, min_accepted=50)
    assert res.pass_gate.certified_abstention is False
    assert res.pass_gate.tau == 0.905
    assert res.pass_gate.n_accepted == 205
    assert res.pass_gate.clopper_pearson_ucb is not None
    assert res.pass_gate.clopper_pearson_ucb <= 0.02


