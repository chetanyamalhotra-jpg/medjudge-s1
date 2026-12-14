"""Pure-Python BM25 + clinical lexical overlap sentence window retriever (<= 256 tokens)."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from pydantic import BaseModel

from medjudge.windowing.decomposer import split_clinical_sentences

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[./-][A-Za-z0-9]+)*%?")
_NUM_UNIT_RE = re.compile(
    r"(?:\d+(?:\.\d+)?%?|\bp\s*[<>=]\s*0?\.\d+|mg/dl|meq/l|mmhg|ml|kg|mg|mcg|iu)",
    flags=re.IGNORECASE,
)
_DRUG_ARM_RE = re.compile(r"\b(?:[A-Z][A-Za-z0-9-]{1,}|[A-Z]{2,}|[A-Za-z]+-\d+)\b")

_STOPWORDS = frozenset(
    {
        "the", "a", "an", "of", "in", "to", "and", "or", "for", "with", "on", "at",
        "by", "from", "is", "are", "was", "were", "be", "been", "being", "that",
        "this", "these", "those", "as", "it", "its", "than", "we", "our", "patients",
        "patient", "study", "group", "groups", "results", "compared", "between",
    }
)


class EvidenceWindow(BaseModel):
    """Top-k retrieved evidence window packed within max_pair_tokens."""

    claim_id: str
    window_text: str
    sentence_indices: list[int]
    pair_token_count: int
    n_reference_sentences: int


def _tokenize_bm25(text: str) -> list[str]:
    return [
        tok.lower()
        for tok in _TOKEN_RE.findall(text)
        if tok.lower() not in _STOPWORDS and len(tok) > 1
    ]


def _extract_clinical_features(text: str) -> tuple[set[str], set[str]]:
    nums = {m.group(0).lower().replace(" ", "") for m in _NUM_UNIT_RE.finditer(text)}
    arms = {
        m.group(0).lower()
        for m in _DRUG_ARM_RE.finditer(text)
        if m.group(0).lower() not in _STOPWORDS and len(m.group(0)) > 1
    }
    return nums, arms


def count_pair_tokens(tokenizer: Any, reference_text: str, claim_text: str) -> int:
    """Count untruncated pair tokens across HFTokenizerAdapter, tokenizers.Tokenizer, or stubs."""
    if hasattr(tokenizer, "count_tokens") and callable(tokenizer.count_tokens):
        return int(tokenizer.count_tokens(reference_text, claim_text))
    if hasattr(tokenizer, "encode") and callable(tokenizer.encode):
        no_trunc = getattr(tokenizer, "no_truncation", None)
        if callable(no_trunc):
            no_trunc()
        enc = tokenizer.encode(reference_text, claim_text)
        if hasattr(enc, "ids"):
            return len(enc.ids)
        if isinstance(enc, (list, tuple)):
            return len(enc)
    if hasattr(tokenizer, "encode_pair_to_arrays") and callable(tokenizer.encode_pair_to_arrays):
        ids, _ = tokenizer.encode_pair_to_arrays(reference_text, claim_text, 4096)
        return int(ids.shape[-1])
    # Fallback whitespace estimate for minimal test stubs
    return len(reference_text.split()) + len(claim_text.split()) + 3


def _bm25_scores(
    doc_tokens_list: list[list[str]],
    query_tokens: list[str],
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    n_docs = len(doc_tokens_list)
    if n_docs == 0 or not query_tokens:
        return [0.0] * n_docs
    avgdl = sum(len(d) for d in doc_tokens_list) / max(1, n_docs)
    df: Counter[str] = Counter()
    tfs: list[Counter[str]] = []
    for d in doc_tokens_list:
        c = Counter(d)
        tfs.append(c)
        for term in c:
            df[term] += 1

    scores: list[float] = []
    q_terms = set(query_tokens)
    for d_tokens, tf in zip(doc_tokens_list, tfs, strict=True):
        dl = len(d_tokens)
        score = 0.0
        for term in q_terms:
            f = tf.get(term, 0)
            if f == 0:
                continue
            n_q = df.get(term, 0)
            idf = math.log((n_docs - n_q + 0.5) / (n_q + 0.5) + 1.0)
            denom = f + k1 * (1.0 - b + b * (dl / max(1e-9, avgdl)))
            score += idf * ((f * (k1 + 1.0)) / max(1e-9, denom))
        scores.append(score)
    return scores


def _trim_single_sentence(
    sentence: str,
    claim_text: str,
    tokenizer: Any,
    max_pair_tokens: int,
) -> str:
    """Deterministically trim an oversized sentence around its highest-overlap region."""
    words = sentence.split()
    if not words:
        return ""
    if count_pair_tokens(tokenizer, "", claim_text) > max_pair_tokens:
        return ""

    q_feats = set(_tokenize_bm25(claim_text))
    best_idx = 0
    for idx, w in enumerate(words):
        if any(t in q_feats for t in _tokenize_bm25(w)):
            best_idx = idx
            break

    # Binary search max word span centered near best_idx that fits max_pair_tokens
    lo, hi = 1, len(words)
    best_cand = ""
    while lo <= hi:
        mid = (lo + hi) // 2
        start = max(0, min(len(words) - mid, best_idx - mid // 2))
        cand = " ".join(words[start : start + mid])
        if count_pair_tokens(tokenizer, cand, claim_text) <= max_pair_tokens:
            best_cand = cand
            lo = mid + 1
        else:
            hi = mid - 1
    return best_cand


def retrieve_evidence_window(
    reference_text: str,
    claim_text: str,
    tokenizer: Any,
    *,
    top_k: int = 3,
    max_pair_tokens: int = 256,
    claim_id: str = "c0",
    passthrough_if_fits: bool = True,
) -> EvidenceWindow:
    """Retrieve top-k reference sentences within max_pair_tokens in original document order."""
    sentences = [s[0] for s in split_clinical_sentences(reference_text)]
    if not sentences:
        tok_cnt = count_pair_tokens(tokenizer, "", claim_text)
        return EvidenceWindow(
            claim_id=claim_id,
            window_text="",
            sentence_indices=[],
            pair_token_count=tok_cnt,
            n_reference_sentences=0,
        )

    if passthrough_if_fits:
        full_toks = count_pair_tokens(tokenizer, reference_text, claim_text)
        if full_toks <= max_pair_tokens:
            return EvidenceWindow(
                claim_id=claim_id,
                window_text=reference_text,
                sentence_indices=list(range(len(sentences))),
                pair_token_count=full_toks,
                n_reference_sentences=len(sentences),
            )

    doc_tokens = [_tokenize_bm25(s) for s in sentences]
    q_tokens = _tokenize_bm25(claim_text)
    bm25 = _bm25_scores(doc_tokens, q_tokens)

    q_nums, q_arms = _extract_clinical_features(claim_text)
    scored: list[tuple[float, int]] = []
    for idx, sent in enumerate(sentences):
        s_nums, s_arms = _extract_clinical_features(sent)
        boost = 2.0 * len(q_nums & s_nums) + 1.5 * len(q_arms & s_arms)
        scored.append((bm25[idx] + boost, idx))

    # Deterministic tie-breaking by original sentence order
    scored.sort(key=lambda item: (-item[0], item[1]))

    selected_idxs: list[int] = []
    for _, idx in scored:
        if len(selected_idxs) >= max(1, top_k):
            break
        trial_idxs = sorted([*selected_idxs, idx])
        trial_text = " ".join(sentences[i] for i in trial_idxs)
        if count_pair_tokens(tokenizer, trial_text, claim_text) <= max_pair_tokens:
            selected_idxs = trial_idxs

    if not selected_idxs:
        best_idx = scored[0][1]
        trimmed = _trim_single_sentence(sentences[best_idx], claim_text, tokenizer, max_pair_tokens)
        tok_cnt = count_pair_tokens(tokenizer, trimmed, claim_text)
        return EvidenceWindow(
            claim_id=claim_id,
            window_text=trimmed,
            sentence_indices=[best_idx] if trimmed else [],
            pair_token_count=tok_cnt,
            n_reference_sentences=len(sentences),
        )

    window_text = " ".join(sentences[i] for i in selected_idxs)
    tok_cnt = count_pair_tokens(tokenizer, window_text, claim_text)
    return EvidenceWindow(
        claim_id=claim_id,
        window_text=window_text,
        sentence_indices=selected_idxs,
        pair_token_count=tok_cnt,
        n_reference_sentences=len(sentences),
    )
