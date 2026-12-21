"""Unit tests for MedJudge-S1 v0.7.0 Statistical Governance SDK (zero torch)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from medjudge.governance import (
    AnytimeEProcess,
    GeneratorMismatchError,
    PrevalencePairedMetric,
    check_deployment_health,
    estimate_ppi_plus,
    judge_panel_independence,
    pass_power_k,
)


def test_ppi_plus_generator_hash_mismatch_refused_and_raises() -> None:
    y = np.array([0.0, 1.0, 0.0, 1.0, 1.0])
    f = np.array([0.1, 0.9, 0.2, 0.8, 0.7])
    fu = np.array([0.2, 0.8, 0.3, 0.7, 0.6, 0.5])

    res = estimate_ppi_plus(
        y,
        f,
        fu,
        labeled_generator_hash="gen_a_v1",
        unlabeled_generator_hash="gen_b_v2",
        n_bootstrap=200,
    )
    assert res.state == "REFUSED"
    assert res.reason_code == "GENERATOR_HASH_MISMATCH"
    assert res.point_estimate is None

    with pytest.raises(GeneratorMismatchError):
        estimate_ppi_plus(
            y,
            f,
            fu,
            labeled_generator_hash="gen_a_v1",
            unlabeled_generator_hash="gen_b_v2",
            strict_hash=True,
        )


def test_ppi_plus_collapses_to_classical_on_pure_noise() -> None:
    rng = np.random.default_rng(123)
    y = rng.binomial(1, 0.4, size=100).astype(np.float64)
    # Constant predictions -> zero variance -> lambda_hat must collapse to 0.0
    fg = np.full(100, 0.5)
    fu = np.full(500, 0.5)
    res = estimate_ppi_plus(
        y,
        fg,
        fu,
        labeled_generator_hash="h1",
        unlabeled_generator_hash="h1",
        n_bootstrap=400,
        seed=7,
    )
    assert res.state == "OK"
    assert res.lambda_hat == 0.0
    assert res.point_estimate == round(float(np.mean(y)), 6)


def test_e_process_predictable_martingale_and_drift_detection() -> None:
    mon = AnytimeEProcess(alpha_null=0.10, delta=0.05)
    # Under pure zeros, bet is 0 and wealth stays strictly >= 1.0
    st0 = mon.run_stream([0] * 25)
    assert st0.wealth >= 1.0
    assert st0.alert_triggered is False
    assert check_deployment_health(st0, (0.80, 0.90), (0.82, 0.92)) == "HEALTHY"
    assert check_deployment_health(st0, (0.80, 0.90), (0.60, 0.72)) == "SHIFT_ALERT_TASCHE"

    # Under strong drift (p_err = 0.50), wealth crosses 1/delta = 20.0 quickly
    mon.reset()
    st_drift = mon.run_stream([1, 0, 1, 1, 0, 1, 1, 1, 0, 1] * 8)
    assert st_drift.alert_triggered is True
    assert st_drift.stopping_time is not None
    assert st_drift.max_wealth >= 20.0
    assert check_deployment_health(st_drift) == "DRIFT_ALERT_EPROCESS"


def test_judge_panel_independence_analytical_bounds() -> None:
    rng = np.random.default_rng(42)
    j0 = rng.binomial(1, 0.7, size=200)
    # Identical judges -> rho = 1.0 -> n_eff = 1.0
    rep_same = judge_panel_independence(np.column_stack([j0, j0, j0]))
    assert math.isclose(rep_same.rho_bar, 1.0, abs_tol=1e-6)
    assert math.isclose(rep_same.n_eff, 1.0, abs_tol=1e-6)

    # Opposing judges -> rho < 0 -> n_eff = K
    rep_opp = judge_panel_independence(np.column_stack([j0, 1 - j0]))
    assert rep_opp.rho_bar < 0.0
    assert math.isclose(rep_opp.n_eff, 2.0, abs_tol=1e-6)


def test_pass_power_k_and_prevalence_metric() -> None:
    s = pass_power_k([0.8, 0.9, 1.0, 0.5], k=3, n_bootstrap=300)
    assert 0.0 <= s.pass_power_k <= 1.0
    assert math.isclose(s.pass_power_k + s.fail_at_k, 1.0, abs_tol=1e-5)

    with pytest.raises(ValueError, match="prevalence_measured"):
        PrevalencePairedMetric(metric_name="recall", value=0.90)

    ok = PrevalencePairedMetric(
        metric_name="recall",
        value=0.90,
        prevalence_measured=0.10,
        n_pos=9,
        n_total=100,
    )
    d = ok.to_safe_dict()
    assert d["prevalence_measured"] == 0.10
    assert d["n_pos"] == 9
    assert d["n_total"] == 100
