"""Tests for v0.3.0 canonical UNKNOWN taxonomy contract and quarantined rubrics."""

from __future__ import annotations

import json

import pytest

from medjudge.router.engine import EvaluationRouter
from medjudge.rubrics.loader import load_default_rubrics
from medjudge.schemas.models import (
    AbstentionStatus,
    ClinicalArtifact,
    EvalTier,
    GradeDecision,
    QuarantinedRubricError,
    Verdict,
)
from medjudge.schemas.taxonomy import normalize_grounding_decision
from medjudge.tier2.prompts import (
    TIER2_PROMPT_VERSION,
    build_tier2_judge_messages,
    parse_tier2_json_response,
)


def test_normalize_grounding_decision_enforces_abstention_contract() -> None:
    # Faithful abstention MUST map to UNKNOWN even if a judge emitted PASS
    v, a = normalize_grounding_decision(Verdict.PASS, AbstentionStatus.FAITHFUL_ABSTENTION)
    assert v == Verdict.UNKNOWN
    assert a == AbstentionStatus.FAITHFUL_ABSTENTION

    # Unsupported speculation MUST map to FAIL even if a judge emitted PASS or UNKNOWN
    v2, a2 = normalize_grounding_decision("PASS", "unsupported_speculation")
    assert v2 == Verdict.FAIL
    assert a2 == AbstentionStatus.UNSUPPORTED_SPECULATION

    # None / legacy blank defaults cleanly to AbstentionStatus.NONE
    v3, a3 = normalize_grounding_decision("PASS", None)
    assert v3 == Verdict.PASS
    assert a3 == AbstentionStatus.NONE


def test_grade_decision_normalizes_abstention_status() -> None:
    dec = GradeDecision(
        criterion_id="s2_medhallu_grounding",
        criterion_version="1.1.0",
        criterion_sha256="abc",
        verdict=Verdict.PASS,
        abstention_status=AbstentionStatus.FAITHFUL_ABSTENTION,
        calibrated_confidence=0.95,
        tier_used=EvalTier.TIER2_FRONTIER_LLM,
    )
    assert dec.verdict == Verdict.UNKNOWN
    assert dec.abstention_status == AbstentionStatus.FAITHFUL_ABSTENTION


def test_tier2_prompt_v03_and_parser_backward_compatibility() -> None:
    crit = load_default_rubrics().get("s2_medhallu_grounding")
    art = ClinicalArtifact(
        artifact_id="u1",
        reference_context="Trial enrolled adults only.",
        candidate_response="The abstract does not report pediatric dosing.",
    )
    msgs = build_tier2_judge_messages(crit, art)
    assert TIER2_PROMPT_VERSION == "0.3.0"
    assert "abstention_status" in msgs[0]["content"]
    assert "faithful_abstention" in msgs[0]["content"]

    parsed_v03 = parse_tier2_json_response(
        json.dumps(
            {
                "verdict": "PASS",
                "abstention_status": "faithful_abstention",
                "confidence": 0.92,
                "rationale": "Abstains cleanly.",
                "evidence_spans": [],
            }
        )
    )
    assert parsed_v03["verdict"] == Verdict.UNKNOWN
    assert parsed_v03["abstention_status"] == AbstentionStatus.FAITHFUL_ABSTENTION

    # Legacy JSON omitting abstention_status defaults to NONE
    parsed_legacy = parse_tier2_json_response(
        json.dumps({"verdict": "PASS", "confidence": 0.88, "rationale": "Grounded."})
    )
    assert parsed_legacy["verdict"] == Verdict.PASS
    assert parsed_legacy["abstention_status"] == AbstentionStatus.NONE


@pytest.mark.asyncio
async def test_quarantined_rubrics_guard_and_opt_in() -> None:
    reg_active_only = load_default_rubrics(include_quarantined=False)
    active_ids = {c.id for c in reg_active_only.list_active()}
    assert "s2_medhallu_grounding" in active_ids
    assert "s2_hedging_uncertainty" not in active_ids
    assert "s3_context_seeking" not in active_ids

    reg_all = load_default_rubrics(include_quarantined=True)
    with pytest.raises(QuarantinedRubricError):
        reg_all.get("s2_hedging_uncertainty", allow_quarantined=False)

    with pytest.warns(UserWarning, match="quarantined_passthrough"):
        hedging = reg_all.get("s2_hedging_uncertainty")

    # Opt-in succeeds silently
    hedging_ok = reg_all.get("s2_hedging_uncertainty", allow_quarantined=True)
    assert hedging_ok.status == "quarantined_passthrough"
    assert hedging_ok.active_in_router is False

    # Strict router rejects quarantined rubric
    strict_router = EvaluationRouter(strict_quarantine=True)
    art = ClinicalArtifact(artifact_id="q1", candidate_response="Maybe consider follow-up.")
    with pytest.raises(QuarantinedRubricError):
        await strict_router.evaluate(hedging, art)
