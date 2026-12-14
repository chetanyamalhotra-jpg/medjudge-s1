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


def test_local_onnx_and_dry_run_cascade_preserve_identical_raw_counterfactual_flip_rate() -> None:
    from medjudge.audit.adapters import CascadeAdapter, LocalOnnxAdapter
    from medjudge.schemas.models import EvalTier, GradeDecision

    class _MockTier1:
        max_length = 1024
        last_raw_logits: list[float] | None = None

        def count_input_tokens(self, _c, _a, _s) -> int:
            return 80

        def predict_logits(self, _t: str, _p: str | None = None):
            return [2.0, 0.0, 0.0]

        def predict(self, crit, art, sliced) -> GradeDecision:
            is_pert = art.artifact_id.endswith(":perturbed")
            verdict = Verdict.FAIL if is_pert else Verdict.PASS
            # Below tau_pass=0.977 so CascadeAdapter(tier2=None) must escalate
            probs = (
                {"PASS": 0.10, "FAIL": 0.85, "UNKNOWN": 0.05}
                if is_pert
                else {"PASS": 0.85, "FAIL": 0.10, "UNKNOWN": 0.05}
            )
            self.last_raw_logits = [2.0, 0.0, 0.0]
            return GradeDecision(
                criterion_id=crit.id,
                criterion_version=crit.version,
                criterion_sha256=crit.sha256,
                verdict=verdict,
                probabilities=probs,
                calibrated_confidence=0.85,
                tier_used=EvalTier.TIER1_LOCAL_ONNX,
                sufficiency=sliced.sufficiency,
            )

    local = LocalOnnxAdapter(_MockTier1(), tau_pass=0.977, tau_fail=0.978)
    cascade = CascadeAdapter(local, tier2=None)

    r_direct = run_counterfactual_audit(local)
    r_dry = run_counterfactual_audit(cascade)

    assert r_direct["overall"]["n_clean_predicted_pass"] == 20
    assert r_dry["overall"]["n_clean_predicted_pass"] == 20
    assert r_direct["overall"]["expected_flip_rate"] == 1.0
    assert r_dry["overall"]["expected_flip_rate"] == 1.0
    assert r_dry["overall"]["routed_clean_auto_pass_count"] == 0
    assert r_dry["overall"]["routed_perturbed_escalated_count"] == 20
