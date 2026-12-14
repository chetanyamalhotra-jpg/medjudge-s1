"""Atomic clinical claim decomposition, <= 256-token windowing, and worst-case aggregation."""

from medjudge.windowing.aggregator import (
    ClaimPrediction,
    DocumentAggregation,
    aggregate_claim_predictions,
)
from medjudge.windowing.decomposer import (
    AtomicClaim,
    decompose_clinical_claims,
    is_abstention_claim,
    split_clinical_sentences,
)
from medjudge.windowing.retriever import (
    EvidenceWindow,
    count_pair_tokens,
    retrieve_evidence_window,
)

__all__ = [
    "AtomicClaim",
    "ClaimPrediction",
    "DocumentAggregation",
    "EvidenceWindow",
    "aggregate_claim_predictions",
    "count_pair_tokens",
    "decompose_clinical_claims",
    "is_abstention_claim",
    "retrieve_evidence_window",
    "split_clinical_sentences",
]
