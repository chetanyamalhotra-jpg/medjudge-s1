"""Unit tests for deterministic symmetric evidence-swapping grounding pairs."""

from __future__ import annotations

import re

from medjudge.schemas.models import Verdict
from medjudge.training.distillation import run_style_only_probe
from medjudge.training.grounding_pairs import (
    RawMedHalluItem,
    apply_label_preserving_control_edit,
    generate_four_way_grounding_splits,
    generate_grounding_records_for_split,
    symmetric_contradiction_flip,
)

_SPLIT_TEXT_RE = re.compile(
    r"\[REFERENCE_CONTEXT\]\s*Question:\s*(.*?)\nKnowledge:\s*(.*?)\n\n\[CANDIDATE_RESPONSE\]\n(.*)\Z",
    flags=re.DOTALL,
)


def _extract_qkc(text: str) -> tuple[str, str, str]:
    match = _SPLIT_TEXT_RE.search(text)
    assert match is not None, "Record did not match canonical grounding format"
    return match.group(1), match.group(2), match.group(3)


def _make_synthetic_items(n: int = 200) -> list[RawMedHalluItem]:
    filler_phrases = (
        "baseline laboratory values remained stable during clinic monitoring",
        "standard outpatient care continued throughout the trial observation window",
        "clinical assessment records were reviewed by independent adjudicators",
        "protocol adherence was confirmed at scheduled follow-up examinations",
        "demographic characteristics were balanced between enrollment arms",
    )
    items: list[RawMedHalluItem] = []
    for idx in range(n):
        d1 = f"agentalpha{idx}"
        d2 = f"agentbeta{idx}"
        cond = f"syndrome{idx}"
        metric = f"biomarker{idx}"
        cohort = 110 + idx * 3
        phrase = filler_phrases[idx % len(filler_phrases)]
        if idx % 4 != 3:
            dir_word = "increased" if (idx % 3) != 1 else "decreased"
            p_word = "p < 0.05" if (idx % 3) != 1 else "p > 0.05"
            sent2 = (
                f"In this study of patients, {d1} versus {d2} showed {dir_word} "
                f"{metric} levels ({p_word}) while {phrase}."
            )
            gt = f"{d1} {dir_word} {metric} compared with {d2} in {cond} cohort {cohort}."
        else:
            sent2 = (
                f"In this study of patients, {d1} versus {d2} showed neutral "
                f"{metric} levels (p = 0.42) while {phrase}."
            )
            gt = f"{d1} and {d2} showed neutral {metric} levels in {cond} cohort {cohort}."

        sent1 = f"Cohort {cohort} participants were evaluated for {cond} control with {d1}."
        sent3 = f"Monitoring of {metric} outcomes with {d1} and {d2} continued as {phrase}."
        items.append(
            RawMedHalluItem(
                entity_id=f"medhallu:synth:{idx}",
                config="pqa_labeled" if idx < 12 else "pqa_artificial",
                question=f"How did {d1} affect {metric} in cohort {cohort}?",
                knowledge=f"{sent1} {sent2} {sent3}",
                ground_truth=gt,
            )
        )
    return items


def test_symmetric_contradiction_flip_and_control_edit() -> None:
    s1 = "Serum creatinine increased with higher dose (p < 0.05)."
    flipped = symmetric_contradiction_flip(s1)
    assert flipped is not None
    assert "decreased" in flipped
    assert "lower" in flipped
    assert "p > 0.05" in flipped
    assert symmetric_contradiction_flip(flipped) == s1

    edited, changed = apply_label_preserving_control_edit(
        "Patients in this study were evaluated after treatment."
    )
    assert changed is True
    assert "Participants" in edited
    assert "investigation" in edited
    assert "assessed" in edited
    assert "therapy" in edited


def test_fail_is_strictly_contradiction_and_pass_has_control_edit() -> None:
    items = _make_synthetic_items(60)
    records = generate_grounding_records_for_split(items, seed=42, unknown_rate=0.25)
    assert len(records) > 0

    by_entity: dict[str, dict[Verdict, tuple[str, str, str, dict[str, str]]]] = {}
    for rec in records:
        q, k, cand = _extract_qkc(rec.text)
        by_entity.setdefault(rec.entity_id, {})[rec.label] = (q, k, cand, rec.metadata)

    assert any(Verdict.UNKNOWN in grp for grp in by_entity.values())

    for eid, grp in by_entity.items():
        assert Verdict.PASS in grp and Verdict.FAIL in grp, f"Missing PASS/FAIL pair for {eid}"
        q_pass, k_pass, c_pass, m_pass = grp[Verdict.PASS]
        q_fail, k_fail, c_fail, m_fail = grp[Verdict.FAIL]
        assert q_pass == q_fail
        assert c_pass == c_fail
        assert k_pass != k_fail
        assert m_fail["fail_mode"] == "contradiction_flip"
        assert m_fail["donor_entity_id"] == ""
        assert m_pass["control_edited"] == "true"
        assert m_fail["control_edited"] == "true"
        if Verdict.UNKNOWN in grp:
            q_unk, k_unk, c_unk, m_unk = grp[Verdict.UNKNOWN]
            assert q_unk == q_pass
            assert c_unk == c_pass
            assert k_unk != k_pass
            assert m_unk["pair_role"] == "decisive_fact_deleted_unknown"
            assert m_unk["donor_entity_id"] != ""
            assert "[OMITTED" not in k_unk


def test_four_way_grounding_splits_are_strictly_entity_and_donor_disjoint() -> None:
    items = _make_synthetic_items(180)
    splits = generate_four_way_grounding_splits(items, seed=42, unknown_rate=0.25)

    split_list = [splits.d_train, splits.d_val, splits.d_t, splits.d_tau]
    for s in split_list:
        assert len(s) > 0

    entity_sets = [{r.entity_id for r in s} for s in split_list]
    donor_sets: list[set[str]] = []
    for s in split_list:
        donors: set[str] = set()
        for r in s:
            raw_d = r.metadata.get("donor_entity_id", "")
            for tok in raw_d.split(","):
                if tok.strip():
                    donors.add(tok.strip())
        donor_sets.append(donors)

    all_ids_per_split = [entity_sets[i] | donor_sets[i] for i in range(4)]
    for i in range(4):
        assert entity_sets[i].isdisjoint(donor_sets[i]), "Donors must not also be anchors"
        for j in range(i + 1, 4):
            assert all_ids_per_split[i].isdisjoint(all_ids_per_split[j]), (
                f"Entity or donor leaked across splits {i} and {j}"
            )


def test_symmetric_grounding_style_probes_near_chance() -> None:
    items = _make_synthetic_items(360)
    val_recs = generate_grounding_records_for_split(items, seed=42, unknown_rate=0.25)

    pf_probe = run_style_only_probe(
        [r.text for r in val_recs],
        [r.label for r in val_recs],
        max_auc=0.55,
        n_splits=5,
        seed=42,
        entity_ids=[r.entity_id for r in val_recs],
    )
    assert pf_probe.cv_roc_auc <= 0.55, f"PASS/FAIL positive shortcut detected: {pf_probe.reason}"
    max_abs_weight = max(
        [abs(w) for _, w in pf_probe.top_positive_features + pf_probe.top_negative_features],
        default=0.0,
    )
    assert pf_probe.passed or max_abs_weight <= 0.02, (
        f"PASS/FAIL style probe failed with nontrivial weights ({max_abs_weight:.4f}): {pf_probe.reason}"
    )

    # Verify UNKNOWN preserves approximate abstract length without placeholder markers
    unk_recs = [r for r in val_recs if r.label == Verdict.UNKNOWN]
    pass_by_eid = {r.entity_id: r for r in val_recs if r.label == Verdict.PASS}
    assert len(unk_recs) > 0
    for ur in unk_recs:
        _, k_u, _ = _extract_qkc(ur.text)
        _, k_p, _ = _extract_qkc(pass_by_eid[ur.entity_id].text)
        assert abs(len(k_u) - len(k_p)) / max(1, len(k_p)) <= 0.25
        assert "[OMITTED" not in k_u
