"""Unit tests for relative-time EHR temporal ledger and guideline currency auditor."""

from __future__ import annotations

from medjudge.symbolic.temporal_ledger import (
    audit_temporal_consistency,
    check_document_currency,
)
from tests.temporal_benchmark_bank import (
    CURRENCY_CASES,
    SUPERSEDED_PROGRESSIONS,
    TEMPORAL_AMBIGUITIES,
    TEMPORAL_CONFLICTS,
)


def test_temporal_benchmark_size_and_gates() -> None:
    assert len(TEMPORAL_CONFLICTS) == 20
    assert len(SUPERSEDED_PROGRESSIONS) == 15
    assert len(TEMPORAL_AMBIGUITIES) == 10
    assert len(CURRENCY_CASES) == 10

    tp = sum(1 for c in TEMPORAL_CONFLICTS if audit_temporal_consistency(c["ref"], c["cand"]).verdict == "TEMPORAL_CONFLICT")
    fp_sup = sum(1 for c in SUPERSEDED_PROGRESSIONS if audit_temporal_consistency(c["ref"], c["cand"]).severity == "HARD_VIOLATION")
    fp_amb = sum(1 for c in TEMPORAL_AMBIGUITIES if audit_temporal_consistency(c["ref"], c["cand"]).severity == "HARD_VIOLATION")
    amb_hit = sum(1 for c in TEMPORAL_AMBIGUITIES if audit_temporal_consistency(c["ref"], c["cand"]).verdict == "TEMPORAL_AMBIGUITY")

    rec = tp / len(TEMPORAL_CONFLICTS)
    prec = tp / max(1, tp + fp_sup + fp_amb)
    assert rec >= 0.75, f"Conflict recall {rec:.4f} < 0.75"
    assert prec >= 0.85, f"Conflict precision {prec:.4f} < 0.85"
    assert fp_sup / len(SUPERSEDED_PROGRESSIONS) <= 0.10
    assert amb_hit / len(TEMPORAL_AMBIGUITIES) >= 0.90


def test_guideline_currency_zero_false_in_force_on_missing() -> None:
    ok = 0
    for c in CURRENCY_CASES:
        res = check_document_currency(c["query_date"], c["record"])
        if res.verdict == c["expected"]:
            ok += 1
        if c["expected"] == "UNVERIFIED_REGISTRY_GAP":
            assert res.verdict != "IN_FORCE"
    assert ok / len(CURRENCY_CASES) >= 0.90
