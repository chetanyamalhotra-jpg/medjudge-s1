"""Offline unit tests for atomic claim decomposition, <=256-token windowing, and aggregation."""

from __future__ import annotations

import numpy as np

from medjudge.audit.adapters import AuditItem, WindowedOnnxAdapter
from medjudge.schemas.models import AbstentionStatus, Verdict
from medjudge.windowing import (
    ClaimPrediction,
    aggregate_claim_predictions,
    decompose_clinical_claims,
    retrieve_evidence_window,
    split_clinical_sentences,
)


class _WhitespaceStubTokenizer:
    pad_token_id = 0

    def count_tokens(self, text: str, text_pair: str | None = None) -> int:
        n = len(text.split()) + 2
        if text_pair is not None:
            n += len(text_pair.split()) + 1
        return n

    def encode_pairs_batch_to_arrays(
        self, pairs: list[tuple[str, str]], max_length: int
    ) -> tuple[np.ndarray, np.ndarray]:
        lens = [min(max_length, self.count_tokens(p, h)) for p, h in pairs]
        max_len = max(lens) if lens else 1
        ids = np.zeros((len(pairs), max_len), dtype=np.int64)
        mask = np.zeros((len(pairs), max_len), dtype=np.int64)
        for i, ln in enumerate(lens):
            ids[i, :ln] = 1
            mask[i, :ln] = 1
        return ids, mask


class _MockBatchClassifier:
    onnx_model_path = "stub.onnx"

    def __init__(self, logits_fn) -> None:
        self.tokenizer = _WhitespaceStubTokenizer()
        self.manifest = type("M", (), {"temperature": 1.0})()
        self._logits_fn = logits_fn
        self.batch_calls = 0

    def predict_logits_batch(self, pairs: list[tuple[str, str]], *, max_length: int = 256) -> np.ndarray:
        self.batch_calls += 1
        assert max_length == 256
        return np.array([self._logits_fn(p, h) for p, h in pairs], dtype=np.float64)


def test_split_clinical_sentences_protects_decimals_abbreviations_and_parens() -> None:
    text = (
        "Dr. Smith et al. found Drug A reduced LDL by 12.5 mg/dL vs. placebo (95% CI 8.1-16.9; p < 0.05). "
        "However, 28-day mortality did not differ (3.1% vs. 3.4%)."
    )
    sents = split_clinical_sentences(text)
    assert len(sents) == 2
    for sent_text, start, end in sents:
        assert text[start:end] == sent_text
    assert sents[0][0].startswith("Dr. Smith et al.")
    assert sents[1][0].startswith("However, 28-day mortality")


def test_decompose_preserves_abstention_and_exact_offsets() -> None:
    abst = "The abstract does not report the 90-day mortality rate. Therefore it cannot be determined."
    claims = decompose_clinical_claims(abst)
    assert len(claims) == 1
    assert claims[0].is_abstention is True
    assert abst[claims[0].start_char : claims[0].end_char] == claims[0].text

    multi = (
        "Drug A lowered systolic BP by 8.2 mmHg compared with placebo, "
        "whereas Drug B increased adverse events to 14.0% in older adults."
    )
    multi_claims = decompose_clinical_claims(multi)
    assert len(multi_claims) == 2
    for cl in multi_claims:
        assert multi[cl.start_char : cl.end_char] == cl.text
        assert cl.is_abstention is False


def test_retrieve_evidence_window_packs_within_256_tokens_in_order() -> None:
    sents = [f"Filler sentence {i} describes baseline demographics in 100 subjects." for i in range(30)]
    sents[2] = "In 400 adults, Drug A lowered 28-day mortality compared with Drug B (18% vs. 27%, p=0.02)."
    sents[18] = "Adverse events were similar between Drug A and Drug B (4.1% vs. 4.3%)."
    ref = " ".join(sents)
    claim = "Drug A lowered 28-day mortality compared with Drug B (18% vs. 27%, p=0.02)."
    tok = _WhitespaceStubTokenizer()

    win = retrieve_evidence_window(ref, claim, tok, top_k=3, max_pair_tokens=256, claim_id="c0")
    assert win.pair_token_count <= 256
    assert 2 in win.sentence_indices
    assert win.sentence_indices == sorted(win.sentence_indices)


def test_aggregate_claim_predictions_worst_case_and_min_pass() -> None:
    c_pass_hi = ClaimPrediction(
        claim_id="c0",
        verdict=Verdict.PASS,
        probabilities={"PASS": 0.99, "FAIL": 0.005, "UNKNOWN": 0.005},
        evidence_sentence_indices=[0],
        pair_token_count=40,
    )
    c_pass_lo = ClaimPrediction(
        claim_id="c1",
        verdict=Verdict.PASS,
        probabilities={"PASS": 0.88, "FAIL": 0.10, "UNKNOWN": 0.02},
        evidence_sentence_indices=[2],
        pair_token_count=45,
    )
    c_fail = ClaimPrediction(
        claim_id="c2",
        verdict=Verdict.FAIL,
        probabilities={"PASS": 0.02, "FAIL": 0.96, "UNKNOWN": 0.02},
        evidence_sentence_indices=[4],
        pair_token_count=50,
    )
    agg_pass = aggregate_claim_predictions([c_pass_hi, c_pass_lo])
    assert agg_pass.verdict == Verdict.PASS
    assert agg_pass.min_claim_p_pass == 0.88
    assert agg_pass.evidence_sentence_indices == [0, 2]

    agg_fail = aggregate_claim_predictions([c_pass_hi, c_fail])
    assert agg_fail.verdict == Verdict.FAIL
    assert agg_fail.worst_claim_id == "c2"
    assert agg_fail.evidence_sentence_indices == [4]


def test_windowed_onnx_adapter_batches_single_pass() -> None:
    def _logits(_ref: str, claim: str) -> list[float]:
        if "Drug B lowered" in claim:
            return [-2.0, 5.0, -2.0]  # FAIL
        return [5.0, -2.0, -2.0]  # PASS

    clf = _MockBatchClassifier(_logits)
    adapter = WindowedOnnxAdapter(clf, tau_pass=0.90, tau_fail=0.90)
    items = [
        AuditItem(
            item_id="it1",
            reference_context="Drug A lowered mortality vs. Drug B.",
            candidate_response=(
                "Drug A lowered mortality compared with Drug B; "
                "whereas Drug B lowered adverse events by 50%."
            ),
        )
    ]
    preds = adapter.predict_batch(items)
    assert clf.batch_calls == 1
    assert preds[0].verdict == Verdict.FAIL
    assert preds[0].abstention_status == AbstentionStatus.NONE


def test_resolve_onnx_providers_sets_2gb_cuda_arena_limit(monkeypatch) -> None:
    import onnxruntime as ort

    from medjudge.tier1.runtime import _resolve_onnx_providers

    monkeypatch.setattr(
        ort,
        "get_available_providers",
        lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    cuda_provs = _resolve_onnx_providers("auto")
    assert isinstance(cuda_provs[0], tuple)
    assert cuda_provs[0][0] == "CUDAExecutionProvider"
    assert cuda_provs[0][1]["gpu_mem_limit"] == 2 * 1024**3
    assert cuda_provs[0][1]["arena_extend_strategy"] == "kSameAsRequested"
    assert cuda_provs[1] == "CPUExecutionProvider"


def test_retrieve_evidence_window_passthrough_if_fits_keeps_all_sentences() -> None:
    sents = [f"Sentence {i} reports clinical outcome details." for i in range(8)]
    ref = " ".join(sents)
    claim = "Sentence 3 reports clinical outcome details."
    tok = _WhitespaceStubTokenizer()

    win_pass = retrieve_evidence_window(ref, claim, tok, top_k=3, max_pair_tokens=256)
    assert win_pass.window_text == ref
    assert win_pass.sentence_indices == list(range(8))
    assert win_pass.pair_token_count <= 256

    # Oversized reference still packs <= top_k sentences within max_pair_tokens
    long_sents = [f"Long filler sentence {i} with extra clinical words." for i in range(40)]
    long_ref = " ".join(long_sents)
    win_trunc = retrieve_evidence_window(long_ref, claim, tok, top_k=3, max_pair_tokens=256)
    assert len(win_trunc.sentence_indices) <= 3
    assert win_trunc.pair_token_count <= 256

