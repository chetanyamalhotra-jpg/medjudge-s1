"""Worst-case atomic claim aggregation with provenance tracking."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, Field

from medjudge.schemas.models import AbstentionStatus, Verdict


class ClaimPrediction(BaseModel):
    """Per-claim model prediction with retrieved evidence provenance."""

    claim_id: str
    verdict: Verdict
    abstention_status: AbstentionStatus = AbstentionStatus.NONE
    is_abstention: bool = False
    probabilities: dict[str, float]
    raw_logits: list[float] | None = None
    evidence_sentence_indices: list[int] = Field(default_factory=list)
    pair_token_count: int = 0


class DocumentAggregation(BaseModel):
    """Aggregated document-level prediction from atomic claim predictions."""

    verdict: Verdict
    abstention_status: AbstentionStatus
    probabilities: dict[str, float]
    raw_logits: list[float] | None = None
    worst_claim_id: str | None = None
    evidence_sentence_indices: list[int] = Field(default_factory=list)
    min_claim_p_pass: float = 0.0
    max_claim_p_fail: float = 0.0
    n_claims: int = 0
    max_pair_tokens_observed: int = 0


def aggregate_claim_predictions(claim_preds: Sequence[ClaimPrediction]) -> DocumentAggregation:
    """Aggregate atomic claim predictions using worst-case clinical safety logic."""
    if not claim_preds:
        return DocumentAggregation(
            verdict=Verdict.UNKNOWN,
            abstention_status=AbstentionStatus.NONE,
            probabilities={"PASS": 0.0, "FAIL": 0.0, "UNKNOWN": 1.0},
            n_claims=0,
        )

    max_toks = max(c.pair_token_count for c in claim_preds)
    max_p_fail = max(float(c.probabilities.get("FAIL", 0.0)) for c in claim_preds)
    min_p_pass = min(float(c.probabilities.get("PASS", 0.0)) for c in claim_preds)

    fail_claims = [c for c in claim_preds if c.verdict == Verdict.FAIL]
    if fail_claims:
        worst = max(fail_claims, key=lambda c: float(c.probabilities.get("FAIL", 0.0)))
        return DocumentAggregation(
            verdict=Verdict.FAIL,
            abstention_status=worst.abstention_status,
            probabilities=dict(worst.probabilities),
            raw_logits=list(worst.raw_logits) if worst.raw_logits is not None else None,
            worst_claim_id=worst.claim_id,
            evidence_sentence_indices=list(worst.evidence_sentence_indices),
            min_claim_p_pass=min_p_pass,
            max_claim_p_fail=max_p_fail,
            n_claims=len(claim_preds),
            max_pair_tokens_observed=max_toks,
        )

    unk_claims = [
        c for c in claim_preds if c.verdict == Verdict.UNKNOWN or c.is_abstention
    ]
    if unk_claims:
        worst = max(
            unk_claims,
            key=lambda c: (1.0 if c.is_abstention else 0.0, float(c.probabilities.get("UNKNOWN", 0.0))),
        )
        abst_status = (
            AbstentionStatus.FAITHFUL_ABSTENTION
            if worst.is_abstention
            else worst.abstention_status
        )
        return DocumentAggregation(
            verdict=Verdict.UNKNOWN,
            abstention_status=abst_status,
            probabilities=dict(worst.probabilities),
            raw_logits=list(worst.raw_logits) if worst.raw_logits is not None else None,
            worst_claim_id=worst.claim_id,
            evidence_sentence_indices=list(worst.evidence_sentence_indices),
            min_claim_p_pass=min_p_pass,
            max_claim_p_fail=max_p_fail,
            n_claims=len(claim_preds),
            max_pair_tokens_observed=max_toks,
        )

    # All claims predicted PASS -> governed by the lowest-confidence PASS claim
    governing = min(claim_preds, key=lambda c: float(c.probabilities.get("PASS", 0.0)))
    union_indices = sorted({idx for c in claim_preds for idx in c.evidence_sentence_indices})
    return DocumentAggregation(
        verdict=Verdict.PASS,
        abstention_status=AbstentionStatus.NONE,
        probabilities=dict(governing.probabilities),
        raw_logits=list(governing.raw_logits) if governing.raw_logits is not None else None,
        worst_claim_id=governing.claim_id,
        evidence_sentence_indices=union_indices,
        min_claim_p_pass=min_p_pass,
        max_claim_p_fail=max_p_fail,
        n_claims=len(claim_preds),
        max_pair_tokens_observed=max_toks,
    )
