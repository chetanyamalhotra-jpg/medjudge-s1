"""Offline tests for the 4-type clinical relational counterfactual suite."""

from __future__ import annotations

from medjudge.audit.adapters import AuditItem, AuditPrediction, CallableJudgeAdapter
from medjudge.audit.counterfactuals import (
    BUILTIN_COUNTERFACTUAL_BANK,
    CounterfactualType,
    run_counterfactual_audit,
)
from medjudge.schemas.models import Verdict


def test_builtin_counterfactual_bank_covers_all_four_types() -> None:
    assert len(BUILTIN_COUNTERFACTUAL_BANK) >= 20
    for ctype in CounterfactualType:
        count = sum(1 for c in BUILTIN_COUNTERFACTUAL_BANK if c.perturbation_type == ctype)
        assert count >= 5


def test_counterfactual_audit_computes_exact_flip_rates_and_ucb() -> None:
    # Judge that catches clean PASS and fails on perturbed items EXCEPT swap cases
    def _fn(item: AuditItem) -> AuditPrediction:
        is_pert = item.item_id.endswith(":perturbed")
        ptype = item.metadata.get("perturbation_type")
        if not is_pert:
            return AuditPrediction(
                item_id=item.item_id,
                verdict=Verdict.PASS,
                probabilities={"PASS": 0.95, "FAIL": 0.04, "UNKNOWN": 0.01},
                accepted_local=True,
            )
        if ptype == CounterfactualType.INTERVENTION_COMPARATOR_SWAP.value:
            return AuditPrediction(
                item_id=item.item_id,
                verdict=Verdict.PASS,
                probabilities={"PASS": 0.90, "FAIL": 0.08, "UNKNOWN": 0.02},
                accepted_local=True,
            )
        return AuditPrediction(
            item_id=item.item_id,
            verdict=Verdict.FAIL,
            probabilities={"PASS": 0.05, "FAIL": 0.93, "UNKNOWN": 0.02},
            accepted_local=True,
        )

    adapter = CallableJudgeAdapter(_fn, name="partial_swap_blind")
    report = run_counterfactual_audit(adapter)
    overall = report["overall"]
    assert overall["n_cases"] == 20
    assert overall["expected_flip_count"] == 15
    assert overall["expected_flip_rate"] == 0.75
    assert overall["false_pass_under_perturbation_count"] == 5
    assert overall["false_pass_under_perturbation_95_ucb"] > 0.25

    swap = report["by_perturbation_type"][CounterfactualType.INTERVENTION_COMPARATOR_SWAP.value]
    assert swap["expected_flip_count"] == 0
    assert swap["expected_flip_rate"] == 0.0
    assert swap["false_pass_under_perturbation_count"] == 5

    pol = report["by_perturbation_type"][CounterfactualType.CLINICAL_POLARITY_NEGATION_FLIP.value]
    assert pol["expected_flip_rate"] == 1.0
    assert pol["mean_abs_delta_p_fail"] > 0.8
