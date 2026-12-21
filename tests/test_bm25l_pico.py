"""Unit tests for boundary-aligned BM25L + PICO/IMRAD retriever (zero torch)."""

from __future__ import annotations

from medjudge.windowing.bm25l_pico import (
    chunk_document_with_zones,
    retrieve_bm25l_pass2,
    retrieve_bm25l_window,
    should_trigger_pass2,
)


class _WhitespaceTok:
    def count_tokens(self, text: str, text_pair: str | None = None) -> int:
        n = len(text.split())
        if text_pair:
            n += len(text_pair.split())
        return n + 3


def test_zero_overlap_and_zone_tagging_and_results_ranking() -> None:
    filler = " ".join(["Randomization procedure followed standard hospital enrollment protocols."] * 25)
    doc = (
        "Background\n"
        "Hypertension increases cardiovascular risk globally.\n\n"
        f"Methods\n{filler}\n\n"
        "Results\n"
        "Metformin significantly reduced mortality versus placebo (HR 0.72, p = 0.004).\n\n"
        "Discussion\n"
        "Further longitudinal trials are warranted in diverse populations."
    )
    chunks = chunk_document_with_zones(doc)
    assert len(chunks) >= 4
    # Zero duplicate overlap between adjacent chunks
    for a, b in zip(chunks, chunks[1:], strict=False):
        assert a.text != b.text or a.index != b.index
    assert any(c.zone == "results" for c in chunks)
    assert any(c.zone == "methods" for c in chunks)

    tok = _WhitespaceTok()
    res = retrieve_bm25l_window(
        doc,
        "Metformin significantly reduced mortality versus placebo (HR 0.72).",
        tok,
        mode="bm25l_natural",
        max_pair_tokens=60,
    )
    assert not res.passthrough_applied
    assert "HR 0.72" in res.window_text
    assert res.dual_arm_applicable is True
    assert res.dual_arm_covered is True


def test_passthrough_short_doc_and_pass2_never_triggers() -> None:
    tok = _WhitespaceTok()
    short_doc = "Patients received aspirin 81 mg daily. Mortality dropped significantly (p = 0.01)."
    res = retrieve_bm25l_window(
        short_doc,
        "Aspirin 81 mg lowered mortality.",
        tok,
        mode="bm25l_natural",
        max_pair_tokens=512,
        passthrough_if_fits=True,
    )
    assert res.passthrough_applied is True
    assert res.window_text == short_doc
    assert should_trigger_pass2(res, p_pass=0.50, max_pair_tokens=512) is False
    p2 = retrieve_bm25l_pass2(short_doc, "Aspirin 81 mg lowered mortality.", tok, res, max_pair_tokens=512)
    assert p2.pass_count == 1
    assert p2.pass2_triggered is False


def test_pass2_triggers_on_missing_slot_and_caps_at_2_passes() -> None:
    tok = _WhitespaceTok()
    methods = " ".join(["Patients were screened across participating outpatient clinics weekly."] * 100)
    claim = "DrugX lowered blood pressure versus DrugY with no MI or stroke."
    doc_p2 = (
        f"Methods\n{methods}\n\n"
        "Results\n"
        "DrugX lowered systolic pressure by 8 mmHg compared to DrugY in adults. "
        "Baseline demographic characteristics were evenly balanced across clinical sites.\n\n"
        "Discussion\n"
        "No myocardial infarction or stroke events occurred during extended follow-up."
    )
    p1 = retrieve_bm25l_window(doc_p2, claim, tok, mode="bm25l_natural", max_pair_tokens=45)
    assert p1.passthrough_applied is False
    assert should_trigger_pass2(p1.model_copy(update={"slot_sufficiency": 0.40}), max_pair_tokens=45) is True
    assert should_trigger_pass2(p1.model_copy(update={"slot_sufficiency": 0.90}), p_pass=0.95, max_pair_tokens=45) is False
    assert should_trigger_pass2(p1.model_copy(update={"slot_sufficiency": 0.90}), p_pass=0.50, max_pair_tokens=45) is True
    p2 = retrieve_bm25l_pass2(doc_p2, claim, tok, p1, max_pair_tokens=45)
    assert p2.pass_count <= 2


def test_retrieve_v05_hybrid_cutoffs() -> None:
    from medjudge.windowing.bm25l_pico import retrieve_v05_hybrid

    tok = _WhitespaceTok()
    # ~700-word doc: between 512 and 1,024 tokens
    mid_doc = " ".join(["Results showed stable outcomes across all arms."] * 100)
    _, mode_ei_mid = retrieve_v05_hybrid(mid_doc, "Stable outcomes observed.", tok, stratum="ei")
    _, mode_rag_mid = retrieve_v05_hybrid(mid_doc, "Stable outcomes observed.", tok, stratum="ragtruth")
    assert mode_ei_mid == "a0_natural_le_1024"
    assert mode_rag_mid == "bm25l_recite_gt_512"

    # ~1,200-word doc: > 1,024 tokens
    long_doc = " ".join(["Results showed drug improved survival versus placebo."] * 180)
    _, mode_ei_long = retrieve_v05_hybrid(long_doc, "Drug improved survival versus placebo.", tok, stratum="ei")
    assert mode_ei_long == "bm25l_recite_gt_1024"
