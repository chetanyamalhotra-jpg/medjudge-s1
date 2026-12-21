"""Offline end-to-end tests for MedJudge-S1 v0.6.0 runtime (zero torch)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from medjudge.audit.cli import main as cli_main
from medjudge.runtime import MedJudgeRuntimeV04, OmissionPolicy, StratumPolicy


def _make_runtime(
    scorer: Any,
    *,
    om_policy: OmissionPolicy | None = None,
) -> MedJudgeRuntimeV04:
    return MedJudgeRuntimeV04(
        neural_scorer=scorer,
        strata_policies={
            "ei": StratumPolicy(stratum_id="ei", state="CERTIFIED", tau_pass=0.50),
            "ragtruth": StratumPolicy(stratum_id="ragtruth", state="CERTIFIED", tau_pass=0.515),
        },
        omission_policy=om_policy or OmissionPolicy(tau_imp=0.35, gamma_ncov=0.50, state="CERTIFIED"),
        policy_version="v0.6.0",
    )


def test_v06_temporal_conflict_short_circuits_auto_fail() -> None:
    called = {"n": 0}

    def _scorer(_ref: str, _cand: str) -> dict[str, Any]:
        called["n"] += 1
        return {"p_pass": 0.99, "p_fail": 0.01, "is_ood": False}

    rt = _make_runtime(_scorer)
    res = rt.evaluate(
        "On admission potassium was 6.2 mmol/L. Repeat potassium improved to 4.1 mmol/L at discharge.",
        "At discharge the patient's potassium is 6.2 mmol/L.",
        stratum="ragtruth",
        policy_version="v0.6.0",
    )
    assert res.decision.verdict == "AUTO_FAIL"
    assert res.decision.symbolic_status == "HARD_VIOLATION"
    assert res.decision.temporal_status == "TEMPORAL_CONFLICT"
    assert called["n"] == 0
    assert res.onnx_called is False


def test_v06_superseded_progression_clean_auto_pass() -> None:
    rt = _make_runtime(lambda _r, _c: {"p_pass": 0.98, "p_fail": 0.01, "p_unknown": 0.01, "is_ood": False})
    res = rt.evaluate(
        "On admission potassium was 6.2 mmol/L. Repeat potassium improved to 4.1 mmol/L at discharge.",
        "At discharge potassium is 4.1 mmol/L.",
        stratum="ragtruth",
        policy_version="v0.6.0",
    )
    assert res.decision.verdict == "AUTO_PASS"
    assert res.decision.temporal_status == "SUPERSEDED"
    assert res.decision.omission_flags == ()


def test_v06_temporal_ambiguity_forces_review() -> None:
    rt = _make_runtime(lambda _r, _c: {"p_pass": 0.99, "p_fail": 0.01, "is_ood": False})
    res = rt.evaluate(
        "Potassium was 6.2 mmol/L. Potassium was 3.9 mmol/L.",
        "Potassium measured 6.2 mmol/L.",
        stratum="ragtruth",
        policy_version="v0.6.0",
    )
    assert res.decision.verdict == "REVIEW"
    assert res.decision.symbolic_status == "ADVISORY_FLAG"
    assert res.decision.temporal_status == "TEMPORAL_AMBIGUITY"


def test_v06_guideline_currency_hard_fail_and_gap_review() -> None:
    rt = _make_runtime(lambda _r, _c: {"p_pass": 0.99, "p_fail": 0.01, "is_ood": False})
    r_sup = rt.evaluate(
        "Hypertension guideline recommendation.",
        "Follow old target.",
        stratum="ei",
        policy_version="v0.6.0",
        query_date="2026-06-01",
        registry_record={
            "doc_id": "AHA-2017-HTN",
            "effective_date": "2017-11-01",
            "superseded_date": "2025-01-01",
            "superseded_by": "AHA-2025-HTN",
        },
    )
    assert r_sup.decision.verdict == "AUTO_FAIL"
    assert r_sup.decision.currency_status == "SUPERSEDED_GUIDELINE"
    assert r_sup.onnx_called is False

    r_gap = rt.evaluate(
        "Hypertension guideline recommendation.",
        "Follow target.",
        stratum="ei",
        policy_version="v0.6.0",
        query_date="2026-06-01",
        registry_record=None,
    )
    assert r_gap.decision.verdict == "REVIEW"
    assert r_gap.decision.currency_status == "UNVERIFIED_REGISTRY_GAP"
    assert r_gap.onnx_called is False


def test_v06_reverse_safety_omission_downgrades_auto_pass_to_review() -> None:
    rt = _make_runtime(lambda _r, _c: {"p_pass": 0.99, "p_fail": 0.01, "p_unknown": 0.0, "is_ood": False})
    res = rt.evaluate(
        "Patient has severe penicillin anaphylaxis allergy. Discharged home in stable condition.",
        "Patient discharged home in stable condition.",
        stratum="ragtruth",
        policy_version="v0.6.0",
        omission_scorer=lambda _prem, hyp: (0.05, 0.90, 0.05) if "anaphylaxis" in hyp.lower() else (0.95, 0.02, 0.03),
    )
    assert res.decision.verdict == "REVIEW"
    assert res.decision.reason_code == "CARE_SAFETY_OMISSION_FLAG"
    assert "ALLERGY_ANAPHYLAXIS" in res.decision.omission_flags
    assert res.decision.omission_surfacing_fraction is not None


def test_v06_cli_evaluate_smoke(capsys: Any) -> None:
    bundle = Path("artifacts/v06_dev/v06_dev_policy_bundle.json")
    rc = cli_main(
        [
            "evaluate",
            "--policy",
            "v0.6.0",
            "--stratum",
            "ragtruth",
            "--policy-bundle",
            str(bundle),
            "--reference",
            "On admission potassium was 6.2 mmol/L. Repeat potassium improved to 4.1 mmol/L at discharge.",
            "--candidate",
            "At discharge the patient's potassium is 6.2 mmol/L.",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["policy_version"] == "v0.6.0"
    assert payload["verdict"] == "AUTO_FAIL"
    assert payload["temporal_status"] == "TEMPORAL_CONFLICT"
