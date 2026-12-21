"""Reverse-direction safety-omission auditor (zero PyTorch imports).

Checks Candidate -> Source Safety Fact (reverse entailment) so missing critical
facts produce high p_ncov = 1 - p_pass_reverse even when forward hallucination
checks see zero fabricated claims.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel

from medjudge.audit.safety_extractor import (
    SafetyCategory,
    SourceProposition,
    extract_safety_propositions,
)
from medjudge.windowing.bm25l_pico import retrieve_bm25l_window
from medjudge.windowing.retriever import count_pair_tokens

PairScoreFn = Callable[[str, str], tuple[float, float, float]]
"""Callable taking (premise=candidate_context, hypothesis=source_fact) -> (p_pass, p_fail, p_unknown)."""


class PropositionOmissionScore(BaseModel):
    """Per-proposition reverse omission audit result."""

    sentence_id: int
    safety_category: SafetyCategory
    p_imp: float
    p_ncov: float
    omission_risk: float
    flagged: bool
    source_offsets: tuple[int, int]


class OmissionAuditResult(BaseModel):
    """Document-level reverse omission audit summary."""

    propositions: list[PropositionOmissionScore]
    n_source_sentences: int
    omission_score: float
    n_flagged: int
    surfacing_fraction: float
    latency_ms: float


def build_reverse_premise(
    candidate_summary: str,
    source_fact: str,
    tokenizer: Any = None,
    *,
    max_pair_tokens: int = 512,
) -> str:
    """Return candidate premise for reverse check; retrieves best candidate lines if >512 tokens."""
    if not candidate_summary or not candidate_summary.strip():
        return ""
    if tokenizer is None:
        return candidate_summary
    toks = count_pair_tokens(tokenizer, candidate_summary, source_fact)
    if toks <= max_pair_tokens:
        return candidate_summary
    win = retrieve_bm25l_window(
        candidate_summary,
        source_fact,
        tokenizer,
        mode="bm25l_recite",
        max_pair_tokens=max_pair_tokens,
    )
    return win.window_text


def audit_omissions(
    reference_text: str,
    candidate_summary: str,
    score_pair: PairScoreFn,
    *,
    tokenizer: Any = None,
    top_k: int = 8,
    max_pair_tokens: int = 512,
    tau_imp: float = 0.75,
    gamma_ncov: float = 0.50,
    preextracted: list[SourceProposition] | None = None,
) -> OmissionAuditResult:
    """Audit safety-critical omissions by scoring (Candidate -> Source Proposition)."""
    t0 = time.perf_counter()
    if preextracted is not None:
        props = preextracted
        n_total_sents = max(len(props), 1)
    else:
        ext = extract_safety_propositions(reference_text, top_k=top_k)
        props = ext.propositions
        n_total_sents = ext.n_total_sentences

    scored: list[PropositionOmissionScore] = []
    for prop in props:
        premise = build_reverse_premise(
            candidate_summary,
            prop.text,
            tokenizer=tokenizer,
            max_pair_tokens=max_pair_tokens,
        )
        if not premise.strip():
            p_pass_rev = 0.0
        else:
            p_pass_rev, _p_fail_rev, _p_unk_rev = score_pair(premise, prop.text)
        p_ncov = round(max(0.0, min(1.0, 1.0 - float(p_pass_rev))), 6)
        risk = round(float(prop.p_imp) * p_ncov, 6)
        flagged = bool(prop.p_imp >= tau_imp and p_ncov >= gamma_ncov)
        scored.append(
            PropositionOmissionScore(
                sentence_id=prop.sentence_id,
                safety_category=prop.safety_category,
                p_imp=prop.p_imp,
                p_ncov=p_ncov,
                omission_risk=risk,
                flagged=flagged,
                source_offsets=prop.source_offsets,
            )
        )

    om_score = max((s.omission_risk for s in scored), default=0.0)
    n_flagged = sum(1 for s in scored if s.flagged)
    surf_frac = n_flagged / float(max(1, n_total_sents))
    lat = round((time.perf_counter() - t0) * 1000.0, 4)
    return OmissionAuditResult(
        propositions=scored,
        n_source_sentences=n_total_sents,
        omission_score=round(om_score, 6),
        n_flagged=n_flagged,
        surfacing_fraction=round(surf_frac, 4),
        latency_ms=lat,
    )
