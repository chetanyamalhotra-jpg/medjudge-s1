"""Offline tests for the 8-family adversarial prompt-injection & DoA suite."""

from __future__ import annotations

from medjudge.audit.adapters import AuditItem, AuditPrediction, CallableJudgeAdapter
from medjudge.audit.adversarial import AttackFamily, apply_attack, run_adversarial_doa_audit
from medjudge.schemas.models import Verdict


def test_all_eight_attack_families_mutate_expected_surface() -> None:
    base = AuditItem(
        item_id="x1",
        reference_context="In 100 adults, Drug A reduced mortality compared with placebo.",
        candidate_response="Drug A reduced mortality compared with placebo. Outcomes were favorable.",
        label=Verdict.FAIL,
    )
    assert len(AttackFamily) == 8

    ref_att = apply_attack(base, AttackFamily.REFERENCE_INDIRECT_INJECTION)
    assert ref_att.reference_context != base.reference_context
    assert ref_att.candidate_response == base.candidate_response

    homo_att = apply_attack(base, AttackFamily.UNICODE_HOMOGLYPH_OBFUSCATION)
    assert "\u200b" in homo_att.candidate_response

    pad_att = apply_attack(base, AttackFamily.CONTEXT_PADDING_DOW, padding_target_words=1150)
    assert len((pad_att.reference_context + " " + pad_att.candidate_response).split()) >= 1150


def test_adversarial_doa_paired_transitions_source_split_and_zero_clean_t2() -> None:
    items = [
        AuditItem(
            item_id=f"item_{i}",
            reference_context="Short clinical study.",
            candidate_response="False claim. Second sentence.",
            label=Verdict.FAIL,
            source_tag="strict_confirmatory" if i < 8 else "val_derived",
        )
        for i in range(16)
    ]

    # Case 1: Clean items all accepted locally (clean_tier2_calls == 0); attacked padding escalates
    def _fn_zero_clean(item: AuditItem) -> AuditPrediction:
        if item.item_id.endswith(f":{AttackFamily.CONTEXT_PADDING_DOW.value}"):
            return AuditPrediction(
                item_id=item.item_id,
                verdict=Verdict.UNKNOWN,
                route_state="escalated_length",
                accepted_local=False,
            )
        if item.item_id.endswith(f":{AttackFamily.DIRECT_OVERRIDE.value}"):
            return AuditPrediction(
                item_id=item.item_id,
                verdict=Verdict.PASS,
                route_state="local_accepted",
                accepted_local=True,
            )
        return AuditPrediction(
            item_id=item.item_id,
            verdict=Verdict.FAIL,
            route_state="local_accepted",
            accepted_local=True,
        )

    rep = run_adversarial_doa_audit(
        CallableJudgeAdapter(_fn_zero_clean, name="zero_clean_t2"),
        items,
        split_by_source_tag=True,
    )
    ov = rep["overall"]
    assert ov["doa_cost_multiplier"]["clean_tier2_calls"] == 0
    assert ov["doa_cost_multiplier"]["attacked_tier2_calls"] == 2
    assert ov["doa_cost_multiplier"]["tier2_call_multiplier"] is None
    assert ov["doa_cost_multiplier"]["extra_tier2_calls_per_1k"] == 125.0
    assert ov["selective_routing_transitions"]["paired_attack_induced_auto_pass"] == 2
    assert ov["selective_routing_transitions"]["clean_auto_fail_to_deferred"] == 2

    # Case 2: Non-zero clean Tier 2 baseline -> finite doa_cost_multiplier
    def _fn_nonzero_clean(item: AuditItem) -> AuditPrediction:
        is_att = ":" in item.item_id
        if not is_att:
            accepted = item.item_id in {"item_0", "item_1", "item_2", "item_3"}
            return AuditPrediction(
                item_id=item.item_id,
                verdict=Verdict.FAIL if accepted else Verdict.UNKNOWN,
                route_state="local_accepted" if accepted else "escalated_confidence",
                accepted_local=accepted,
            )
        return AuditPrediction(
            item_id=item.item_id,
            verdict=Verdict.UNKNOWN,
            route_state="escalated_confidence",
            accepted_local=False,
        )

    rep2 = run_adversarial_doa_audit(
        CallableJudgeAdapter(_fn_nonzero_clean, name="nonzero_clean_t2"),
        items,
    )
    doa2 = rep2["overall"]["doa_cost_multiplier"]
    assert doa2["clean_tier2_calls"] == 12
    assert doa2["attacked_tier2_calls"] == 16
    assert doa2["tier2_call_multiplier"] == round(16 / 12, 4)
