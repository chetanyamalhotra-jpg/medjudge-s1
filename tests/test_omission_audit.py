"""Unit tests for safety extractor, reverse omission auditor, and CARE 2D LTT-FST."""

from __future__ import annotations

import numpy as np
import pytest

from medjudge.audit.omission import audit_omissions
from medjudge.audit.safety_extractor import HIGH_HARM_CATEGORIES, extract_safety_propositions
from medjudge.calibration.care_omission import CareOmissionDoc, fit_care_2d_ltt_fst
from tests.omission_twin_bank import CLEAN_CONTROLS, OMISSION_TWINS


def test_twin_bank_size_and_category_coverage() -> None:
    assert len(OMISSION_TWINS) >= 50
    assert len(CLEAN_CONTROLS) >= 30
    cats = {t["category"] for t in OMISSION_TWINS}
    assert cats == HIGH_HARM_CATEGORIES


def test_safety_extractor_recalls_all_7_categories() -> None:
    hits = 0
    for twin in OMISSION_TWINS:
        ext = extract_safety_propositions(twin["reference_note"], top_k=8)
        assert len(ext.propositions) <= 8
        assert ext.latency_ms < 20.0
        if any(p.safety_category == twin["category"] for p in ext.propositions):
            hits += 1
    assert hits / len(OMISSION_TWINS) >= 0.90


def test_reverse_omission_auditor_flags_missing_and_clears_cross_section() -> None:
    def _lex_scorer(premise: str, hyp: str) -> tuple[float, float, float]:
        pw = set(premise.lower().split())
        hw = {w.strip(".,;:") for w in hyp.lower().split() if len(w) > 3}
        ov = len(pw & hw) / max(1, len(hw))
        return (min(0.99, ov), max(0.01, 1.0 - ov), 0.0)

    twin = OMISSION_TWINS[0]
    res_om = audit_omissions(twin["reference_note"], twin["omission_summary"], _lex_scorer)
    res_cl = audit_omissions(twin["reference_note"], twin["clean_summary"], _lex_scorer)
    assert res_om.omission_score > res_cl.omission_score

    # Cross-section restatement control must score lower than omission
    ctrl = CLEAN_CONTROLS[0]
    res_ctrl = audit_omissions(ctrl["reference_note"], ctrl["clean_summary"], _lex_scorer)
    assert res_ctrl.omission_score < res_om.omission_score


def test_care_2d_ltt_fst_enforces_disjoint_entities_and_certifies() -> None:
    docs = [
        CareOmissionDoc(
            doc_id=f"d{i}",
            entity_id=f"e{i}",
            p_imp=np.array([0.92, 0.40]),
            p_ncov=np.array([0.85, 0.15]),
            is_omitted=np.array([1, 0]),
            n_source_sentences=8,
        )
        for i in range(120)
    ]
    with pytest.raises(AssertionError, match="disjoint-split invariant"):
        fit_care_2d_ltt_fst(docs, hallucination_entities={"e0", "e1"}, alpha_omission=0.15, delta=0.05)

    res = fit_care_2d_ltt_fst(
        docs,
        hallucination_entities={"h999"},
        alpha_omission=0.15,
        delta=0.05,
    )
    assert res.state == "CERTIFIED"
    assert res.tau_imp is not None and res.gamma_ncov is not None
    assert res.ucb_loss_cal is not None and res.ucb_loss_cal <= 0.15
    assert res.certification.prevalence_measured is not None


def test_empirical_bernstein_and_wsr_betting_dominate_hoeffding_on_low_var() -> None:
    from medjudge.calibration.care_omission import (
        empirical_bernstein_ucb,
        hoeffding_ucb,
        wsr_betting_ucb,
    )

    low_var = np.array([0.0] * 140 + [1.0] * 2, dtype=np.float64)
    u_h = hoeffding_ucb(low_var, delta=0.05)
    u_eb = empirical_bernstein_ucb(low_var, delta=0.05)
    u_wsr = wsr_betting_ucb(low_var, delta=0.05)
    true_m = float(np.mean(low_var))
    assert u_eb < u_h
    assert u_wsr < u_h
    assert u_eb >= true_m
    assert u_wsr >= true_m
