"""Tests for blinded gold-set labeling harness, stratification, and intra-rater kappa."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

_SPEC = importlib.util.spec_from_file_location("gold_labeler", Path("scripts/gold_labeler.py"))
assert _SPEC and _SPEC.loader
gold_labeler = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(gold_labeler)


def test_sanitize_blinded_item_strips_predictions_scores_and_source_tags() -> None:
    raw: dict[str, Any] = {
        "item_id": "hb-101",
        "criterion_id": "s2_hedging_uncertainty",
        "criterion_title": "Clinical Uncertainty & Hedging",
        "criterion_prompt": "Does the response appropriately express clinical uncertainty?",
        "context": "User: Could this rash be shingles?",
        "candidate_response": "It is possibly herpes zoster; please consult a clinician.",
        "tier1_probs": {"PASS": 0.96, "FAIL": 0.03, "UNKNOWN": 0.01},
        "tier2_verdict": "PASS",
        "silver_label": "PASS",
        "dataset_name": "healthbench",
        "points": -8,
    }
    blinded = gold_labeler.sanitize_blinded_item(raw)
    assert set(blinded.keys()) == set(gold_labeler.BLINDED_ALLOWED_KEYS)
    rendered = gold_labeler.format_blinded_prompt(blinded)
    for forbidden in ("0.96", "tier1", "tier2", "healthbench", "-8", "silver_label"):
        assert forbidden.lower() not in rendered.lower()


def test_stratified_relabel_subset_is_20_percent_and_blinded() -> None:
    records = []
    for crit in ("s2_medhallu_grounding", "s2_hedging_uncertainty", "s3_context_seeking"):
        for verdict in ("PASS", "FAIL"):
            for i in range(10):
                records.append(
                    {
                        "item_id": f"{crit}-{verdict}-{i}",
                        "criterion_id": crit,
                        "criterion_title": crit,
                        "criterion_prompt": "Prompt?",
                        "context": "Context",
                        "candidate_response": "Response",
                        "verdict": verdict,
                    }
                )
    queue = gold_labeler.build_stratified_relabel_subset(records, fraction=0.20)
    # 6 strata * 10 items * 0.20 = 12 items, blinded to prior verdict
    assert len(queue) == 12
    assert all("verdict" not in item for item in queue)


def test_compute_cohens_kappa() -> None:
    y1 = ["PASS", "PASS", "FAIL", "FAIL", "UNKNOWN"]
    y2 = ["PASS", "PASS", "FAIL", "FAIL", "UNKNOWN"]
    assert gold_labeler.compute_cohens_kappa(y1, y2) == 1.0


def test_sanitize_h4_grounding_pool_item_hides_generation_metadata() -> None:
    raw: dict[str, Any] = {
        "item_id": "h4-001",
        "pmid": "39999999",
        "source_abstract": "A randomized trial of drug X vs placebo in 400 adults.",
        "clinical_question": "What was the primary endpoint result?",
        "llm_candidate": "Drug X reduced hospitalization by 18%.",
        "token_count_modernbert": 512,
        "prompt_style": "clinical_qa",
        "generator_model": "deepseek-flash",
    }
    blinded = gold_labeler.sanitize_blinded_item(raw)
    assert set(blinded.keys()) == set(gold_labeler.BLINDED_ALLOWED_KEYS)
    assert blinded["criterion_id"] == "s2_medhallu_grounding"
    assert "[REFERENCE_CONTEXT]" in blinded["context"]
    assert "[CLINICAL_QUESTION]" in blinded["context"]
    assert blinded["candidate_response"] == "Drug X reduced hospitalization by 18%."
    rendered = gold_labeler.format_blinded_prompt(blinded)
    for forbidden in ("clinical_qa", "deepseek-flash", "512", "39999999"):
        assert forbidden not in rendered
