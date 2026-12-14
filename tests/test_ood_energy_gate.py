"""Offline unit tests for EnergyOodGate in adapters and EvaluationRouter."""

from __future__ import annotations

import numpy as np

from medjudge.audit.adapters import AuditItem, LocalOnnxAdapter
from medjudge.calibration import EnergyOodGate, compute_energy_score
from medjudge.router.engine import EvaluationRouter
from medjudge.rubrics.loader import load_default_rubrics
from medjudge.schemas.models import (
    ClinicalArtifact,
    EvalTier,
    GradeDecision,
    SufficiencyManifest,
    Verdict,
)


class _StubTier1:
    max_length = 1024

    def __init__(self, logits: list[float]) -> None:
        self._logits = logits
        self.last_raw_logits: list[float] | None = None
        self.manifest = type("M", (), {"temperature": 1.0})()

    def count_input_tokens(self, _crit, _art, _sliced) -> int:
        return 100

    def predict_logits(self, _text: str, _pair: str | None = None) -> np.ndarray:
        return np.array(self._logits, dtype=np.float64)

    def predict(self, crit, _art, sliced) -> GradeDecision:
        self.last_raw_logits = list(self._logits)
        return GradeDecision(
            criterion_id=crit.id,
            criterion_version=crit.version,
            criterion_sha256=crit.sha256,
            verdict=Verdict.PASS,
            probabilities={"PASS": 0.99, "FAIL": 0.005, "UNKNOWN": 0.005},
            calibrated_confidence=0.99,
            tier_used=EvalTier.TIER1_LOCAL_ONNX,
            sufficiency=sliced.sufficiency,
        )


def test_energy_score_and_adapter_escalation() -> None:
    id_logits = np.array([[6.0, -2.0, -2.0]] * 40, dtype=np.float64)
    ood_logits = np.array([[0.2, 0.1, 0.1]], dtype=np.float64)
    assert compute_energy_score(id_logits)[0] > compute_energy_score(ood_logits)[0]

    gate = EnergyOodGate.fit(id_logits, quantile=0.05)
    assert gate.is_ood(ood_logits[0])[0] is True
    assert gate.is_ood(id_logits[0])[0] is False

    # Even when softmax PASS=0.99 >= tau_pass=0.95, OOD energy gate must block auto-PASS
    stub = _StubTier1([0.2, 0.1, 0.1])
    adapter = LocalOnnxAdapter(stub, tau_pass=0.95, tau_fail=0.95, ood_gate=gate)
    preds = adapter.predict_batch([AuditItem(item_id="ood1", reference_context="ref", candidate_response="cand")])
    assert preds[0].route_state == "escalated_ood"
    assert preds[0].accepted_local is False
    assert preds[0].escalation_reason == "ood_energy_gate"


async def test_router_escalates_on_ood_energy_gate_before_softmax() -> None:
    id_logits = np.array([[6.0, -2.0, -2.0]] * 40, dtype=np.float64)
    gate = EnergyOodGate.fit(id_logits, quantile=0.05)
    stub = _StubTier1([0.2, 0.1, 0.1])
    router = EvaluationRouter(tier1=stub, tier2=None, ood_gate=gate)
    crit = load_default_rubrics().get("s2_medhallu_grounding")
    art = ClinicalArtifact(
        artifact_id="ood_art",
        reference_context="Clinical abstract text.",
        candidate_response="Candidate text.",
        turns=[{"role": "user", "content": "Question?"}],
    )
    dec = await router.evaluate(crit, art)
    assert dec.verdict == Verdict.UNKNOWN
    assert dec.escalation_reason == "ood_energy_gate"
    assert isinstance(dec.sufficiency, SufficiencyManifest)
