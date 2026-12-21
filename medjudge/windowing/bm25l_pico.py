"""Boundary-aligned BM25L + PICO/IMRAD retriever with recitation & budgeted Pass-2.

Pure Python + stdlib/NumPy (zero PyTorch, zero dense embeddings, zero chunk overlap,
and zero synthetic markdown/bracket tags injected into retrieved text).

Modes:
  - "bm25l_natural": Top-ranked field-boosted passages in natural reading order.
  - "bm25l_recite":  Compact ~60-token Title/Abstract/arm anchor + relevance-ordered
                     evidence sentences immediately adjacent to the claim.
  - "bm25l_pass2":   Sufficiency-gated Pass-2 querying strictly unmatched claim entities,
                     numbers, and clinical synonym cues over unread sentences (<=2 passes).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Literal

from pydantic import BaseModel

from medjudge.windowing.decomposer import split_clinical_sentences
from medjudge.windowing.retriever import count_pair_tokens

RetrieverMode = Literal["bm25l_natural", "bm25l_recite", "bm25l_pass2"]

_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:[./-][A-Za-z0-9]+)*%?")
_NUM_UNIT_RE = re.compile(
    r"(?:\d+(?:\.\d+)?%?|\bp\s*[<>=]\s*0?\.\d+|\b(?:hr|or|rr|ci|mg/dl|meq/l|mmhg|ml|kg|mg|mcg|iu)\b)",
    flags=re.IGNORECASE,
)
_CLIN_ENTITY_RE = re.compile(r"\b(?:[A-Z][A-Za-z0-9-]{2,}|[A-Z]{2,}|[a-z]+-\d+)\b")
_ARM_SPLIT_RE = re.compile(
    r"\b(?:versus|vs\.?|compared\s+(?:to|with)|than|over|relative\s+to)\b",
    flags=re.IGNORECASE,
)

_STOPWORDS = frozenset(
    {
        "the", "a", "an", "of", "in", "to", "and", "or", "for", "with", "on", "at",
        "by", "from", "is", "are", "was", "were", "be", "been", "being", "that",
        "this", "these", "those", "as", "it", "its", "than", "we", "our", "patients",
        "patient", "study", "trial", "group", "groups", "results", "compared", "between",
        "significantly", "increased", "decreased", "lower", "higher", "difference",
        "outcome", "primary", "secondary", "intervention", "comparator", "control",
        "treatment", "associated", "effect", "effects", "reported", "showed", "found",
        "using", "used", "during", "after", "before", "among", "when", "which", "both",
    }
)

# Static clinical abbreviation / synonym expansion map for Pass-2 only
_CLINICAL_SYNONYMS: dict[str, tuple[str, ...]] = {
    "mi": ("myocardial", "infarction", "heart attack"),
    "htn": ("hypertension", "blood pressure"),
    "dm2": ("diabetes", "diabetic", "t2dm", "glycemic"),
    "t2dm": ("diabetes", "diabetic", "dm2"),
    "sob": ("dyspnea", "shortness of breath", "breathlessness"),
    "hr": ("hazard ratio", "heart rate"),
    "or": ("odds ratio",),
    "rr": ("relative risk", "risk ratio", "respiratory rate"),
    "ci": ("confidence interval",),
    "p-value": ("significance", "significant", "p <", "p ="),
    "q.d.": ("daily", "once daily", "qd"),
    "b.i.d.": ("twice daily", "bid"),
    "placebo": ("control", "sham"),
    "mortality": ("death", "deaths", "survival"),
    "adverse": ("toxicity", "side effect", "safety", "ae"),
}

_NEG_POLARITY_RE = re.compile(
    r"\b(?:no|not|non|never|none|neither|nor|without|did\s+not|failed\s+to|"
    r"no\s+significant|unchanged|similar|comparable)\b",
    flags=re.IGNORECASE,
)

# Zone header & cue regexes (IMRAD + SOAP)
_ZONE_PATTERNS: tuple[tuple[str, float, re.Pattern[str]], ...] = (
    ("results", 2.5, re.compile(r"^\s*(?:\d+\.?\s*)?(?:results|findings|outcomes|primary\s+outcome|efficacy)\b", re.IGNORECASE)),
    ("tables", 2.5, re.compile(r"^\s*(?:table|figure|fig\.?)\s*\d+\b", re.IGNORECASE)),
    ("conclusion", 2.5, re.compile(r"^\s*(?:\d+\.?\s*)?(?:conclusions?|interpretation|summary)\b", re.IGNORECASE)),
    ("labs_objective", 2.5, re.compile(r"^\s*(?:objective|labs?|laboratory|vital\s+signs|physical\s+exam)\s*[:\-]?", re.IGNORECASE)),
    ("meds_allergies", 1.8, re.compile(r"^\s*(?:medications?|meds|allergies|current\s+medications?)\s*[:\-]?", re.IGNORECASE)),
    ("title_abstract", 1.5, re.compile(r"^\s*(?:title|abstract|background|objective|introduction)\s*[:\-]?", re.IGNORECASE)),
    ("hpi", 1.0, re.compile(r"^\s*(?:hpi|history\s+of\s+present\s+illness|chief\s+complaint)\s*[:\-]?", re.IGNORECASE)),
    ("assessment_plan", 1.0, re.compile(r"^\s*(?:assessment|plan|a/p)\s*[:\-]?", re.IGNORECASE)),
    ("methods", 1.0, re.compile(r"^\s*(?:\d+\.?\s*)?(?:methods|methodology|materials\s+and\s+methods|study\s+design|participants|statistical\s+analysis)\b", re.IGNORECASE)),
    ("discussion", 1.0, re.compile(r"^\s*(?:\d+\.?\s*)?(?:discussion|limitations|strengths|acknowledgements|references|funding|ethics)\b", re.IGNORECASE)),
)
_ZONE_BOOST: dict[str, float] = {
    "results": 2.5,
    "tables": 2.5,
    "conclusion": 2.5,
    "labs_objective": 2.5,
    "meds_allergies": 1.8,
    "title_abstract": 1.5,
    "hpi": 1.0,
    "assessment_plan": 1.0,
    "methods": 1.0,
    "discussion": 1.0,
}


class TaggedChunk(BaseModel):
    """Single zero-overlap boundary-aligned sentence chunk with IMRAD/SOAP zone tag."""

    index: int
    text: str
    zone: str
    zone_boost: float
    paragraph_index: int


class PicoQuery(BaseModel):
    """3-field PICO query compiled deterministically from a clinical claim."""

    entities: list[str]
    numbers_outcomes: list[str]
    intervention_terms: list[str]
    comparator_terms: list[str]


class BM25LWindowResult(BaseModel):
    """Retrieved window + deterministic slot-sufficiency telemetry."""

    mode: RetrieverMode
    window_text: str
    selected_indices: list[int]
    n_total_chunks: int
    pair_token_count: int
    doc_token_count: int
    passthrough_applied: bool
    slot_sufficiency: float
    dual_arm_applicable: bool
    dual_arm_covered: bool
    unmatched_terms: list[str]
    pass_count: int = 1
    pass2_triggered: bool = False


def _toks(text: str) -> list[str]:
    return [
        t.lower()
        for t in _WORD_RE.findall(text)
        if t.lower() not in _STOPWORDS and len(t) > 1
    ]


def chunk_document_with_zones(document_text: str) -> list[TaggedChunk]:
    """Zero-overlap boundary-aligned sentence chunking with stateful IMRAD/SOAP zone tags."""
    if not document_text or not document_text.strip():
        return []
    paragraphs = [p.strip() for p in re.split(r"\n{2,}|\r\n\r\n", document_text) if p.strip()]
    if len(paragraphs) <= 1:
        paragraphs = [p.strip() for p in document_text.splitlines() if p.strip()]
    if not paragraphs:
        paragraphs = [document_text.strip()]

    cur_zone = "title_abstract"
    chunks: list[TaggedChunk] = []
    idx = 0
    for p_idx, para in enumerate(paragraphs):
        head = para[:80]
        for z_name, _boost, pat in _ZONE_PATTERNS:
            if pat.search(head):
                cur_zone = z_name
                break
        sents = split_clinical_sentences(para)
        if not sents:
            continue
        for s_txt, _, _ in sents:
            clean = s_txt.strip()
            if not clean:
                continue
            # Also catch inline results cues (e.g. "p = 0.002", "95% CI") inside untagged body text
            z = cur_zone
            boost = _ZONE_BOOST.get(z, 1.0)
            if z in ("methods", "discussion", "title_abstract") and re.search(
                r"\b(?:p\s*[<>=]\s*0?\.\d+|95%\s*CI|HR\s*=?\s*\d|OR\s*=?\s*\d|RR\s*=?\s*\d)\b",
                clean,
                flags=re.IGNORECASE,
            ):
                boost = max(boost, 2.0)
            chunks.append(
                TaggedChunk(
                    index=idx,
                    text=clean,
                    zone=z,
                    zone_boost=boost,
                    paragraph_index=p_idx,
                )
            )
            idx += 1
    return chunks


def compile_pico_query(claim_text: str) -> PicoQuery:
    """Compile 3-field PICO query (entities, numbers/outcomes, intervention/comparator arms)."""
    if not claim_text:
        return PicoQuery(entities=[], numbers_outcomes=[], intervention_terms=[], comparator_terms=[])
    nums = sorted({m.group(0).lower().replace(" ", "") for m in _NUM_UNIT_RE.finditer(claim_text)})
    ents = sorted(
        {
            m.group(0).lower()
            for m in _CLIN_ENTITY_RE.finditer(claim_text)
            if m.group(0).lower() not in _STOPWORDS and len(m.group(0)) > 1
        }
    )
    inv_terms: list[str] = []
    cmp_terms: list[str] = []
    m_arm = _ARM_SPLIT_RE.search(claim_text)
    if m_arm:
        left_toks = _toks(claim_text[: m_arm.start()])
        right_toks = _toks(claim_text[m_arm.end() :])
        # Focus on the closest 4 substantive tokens to the comparator pivot
        inv_terms = left_toks[-4:]
        cmp_terms = right_toks[:4]
    return PicoQuery(
        entities=ents,
        numbers_outcomes=nums,
        intervention_terms=inv_terms,
        comparator_terms=cmp_terms,
    )


def _bm25l_scores(
    doc_tokens_list: list[list[str]],
    query_tokens: list[str],
    *,
    k1: float = 1.5,
    b: float = 0.75,
    delta: float = 0.5,
) -> list[float]:
    """Okapi BM25L length-normalized scorer (avoids penalizing longer informative clinical sentences)."""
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

    q_terms = set(query_tokens)
    scores: list[float] = []
    for d_tokens, tf in zip(doc_tokens_list, tfs, strict=True):
        dl = len(d_tokens)
        norm_denom = 1.0 - b + b * (dl / max(1e-9, avgdl))
        sc = 0.0
        for term in q_terms:
            f = tf.get(term, 0)
            if f == 0:
                continue
            n_q = df.get(term, 0)
            idf = math.log((n_docs + 1.0) / (n_q + 0.5))
            c_td = f / max(1e-9, norm_denom)
            tf_l = ((k1 + 1.0) * (c_td + delta)) / (k1 + c_td + delta)
            sc += idf * tf_l
        scores.append(sc)
    return scores


def _compute_slot_coverage(window_text: str, pico: PicoQuery) -> tuple[float, bool, bool, list[str]]:
    wl = window_text.lower()
    slots = sorted(set(pico.entities) | set(pico.numbers_outcomes) | set(pico.intervention_terms) | set(pico.comparator_terms))
    if not slots:
        return 1.0, False, False, []
    matched = [s for s in slots if s in wl]
    unmatched = [s for s in slots if s not in wl]
    suff = len(matched) / float(len(slots))

    dual_app = bool(pico.intervention_terms and pico.comparator_terms)
    dual_cov = False
    if dual_app:
        has_inv = any(t in wl for t in pico.intervention_terms)
        has_cmp = any(t in wl for t in pico.comparator_terms)
        dual_cov = bool(has_inv and has_cmp)
    return round(suff, 4), dual_app, dual_cov, unmatched


def _pack_chunks_in_budget(
    chunks: list[TaggedChunk],
    ordered_indices: list[int],
    claim_text: str,
    tokenizer: Any,
    max_pair_tokens: int,
    *,
    natural_order: bool,
    prefix_indices: list[int] | None = None,
) -> tuple[str, list[int], int]:
    """Greedily pack selected chunk indices strictly within max_pair_tokens."""
    chosen: list[int] = []
    seen: set[int] = set()
    candidates: list[int] = []
    if prefix_indices:
        for pi in prefix_indices:
            if pi not in seen and 0 <= pi < len(chunks):
                candidates.append(pi)
                seen.add(pi)
    for idx in ordered_indices:
        if idx not in seen and 0 <= idx < len(chunks):
            candidates.append(idx)
            seen.add(idx)

    for idx in candidates:
        trial = [*chosen, idx]
        disp = sorted(trial) if natural_order else trial
        txt = " ".join(chunks[j].text for j in disp)
        if count_pair_tokens(tokenizer, txt, claim_text) <= max_pair_tokens:
            chosen = trial

    if not chosen and chunks:
        # Trim the single highest-priority chunk by words so we always return a valid window
        top = chunks[candidates[0]].text
        words = top.split()
        lo, hi = 1, len(words)
        best_txt = words[0] if words else ""
        while lo <= hi:
            mid = (lo + hi) // 2
            cand_txt = " ".join(words[:mid])
            if count_pair_tokens(tokenizer, cand_txt, claim_text) <= max_pair_tokens:
                best_txt = cand_txt
                lo = mid + 1
            else:
                hi = mid - 1
        return best_txt, [candidates[0]], count_pair_tokens(tokenizer, best_txt, claim_text)

    final_idx = sorted(chosen) if natural_order else chosen
    final_txt = " ".join(chunks[j].text for j in final_idx)
    return final_txt, final_idx, count_pair_tokens(tokenizer, final_txt, claim_text)


def retrieve_bm25l_window(
    reference_text: str,
    claim_text: str,
    tokenizer: Any,
    *,
    mode: RetrieverMode = "bm25l_natural",
    max_pair_tokens: int = 512,
    passthrough_if_fits: bool = True,
    anchor_budget_tokens: int = 60,
) -> BM25LWindowResult:
    """Retrieve a zero-overlap, boundary-aligned BM25L evidence window (Pass 1)."""
    doc_toks = count_pair_tokens(tokenizer, reference_text, claim_text)
    pico = compile_pico_query(claim_text)
    chunks = chunk_document_with_zones(reference_text)

    if passthrough_if_fits and doc_toks <= max_pair_tokens:
        suff, dual_app, dual_cov, unm = _compute_slot_coverage(reference_text, pico)
        return BM25LWindowResult(
            mode=mode,
            window_text=reference_text,
            selected_indices=[c.index for c in chunks],
            n_total_chunks=len(chunks),
            pair_token_count=doc_toks,
            doc_token_count=doc_toks,
            passthrough_applied=True,
            slot_sufficiency=suff,
            dual_arm_applicable=dual_app,
            dual_arm_covered=dual_cov,
            unmatched_terms=unm,
            pass_count=1,
            pass2_triggered=False,
        )

    if not chunks:
        return BM25LWindowResult(
            mode=mode,
            window_text="",
            selected_indices=[],
            n_total_chunks=0,
            pair_token_count=count_pair_tokens(tokenizer, "", claim_text),
            doc_token_count=doc_toks,
            passthrough_applied=False,
            slot_sufficiency=0.0,
            dual_arm_applicable=bool(pico.intervention_terms and pico.comparator_terms),
            dual_arm_covered=False,
            unmatched_terms=sorted(set(pico.entities) | set(pico.numbers_outcomes)),
            pass_count=1,
            pass2_triggered=False,
        )

    doc_tok_lists = [_toks(c.text) for c in chunks]
    q_toks = _toks(claim_text)
    base_scores = _bm25l_scores(doc_tok_lists, q_toks)
    num_set = set(pico.numbers_outcomes)
    ent_set = set(pico.entities)

    boosted: list[float] = []
    for c, sc in zip(chunks, base_scores, strict=True):
        cl = c.text.lower()
        bonus = 0.0
        if num_set:
            bonus += 1.2 * sum(1 for n in num_set if n in cl)
        if ent_set:
            bonus += 0.6 * sum(1 for e in ent_set if e in cl)
        boosted.append((sc + bonus) * c.zone_boost)

    # Rank descending by boosted BM25L score
    ranked = sorted(range(len(chunks)), key=lambda i: (-boosted[i], i))

    # Dual-arm co-occurrence floor: ensure ≥1 passage covers each arm if both exist in claim
    arm_anchors: list[int] = []
    if pico.intervention_terms and pico.comparator_terms:
        inv_hit = next(
            (i for i in ranked if any(t in chunks[i].text.lower() for t in pico.intervention_terms)),
            None,
        )
        cmp_hit = next(
            (i for i in ranked if any(t in chunks[i].text.lower() for t in pico.comparator_terms)),
            None,
        )
        for h in (inv_hit, cmp_hit):
            if h is not None and h not in arm_anchors:
                arm_anchors.append(h)

    prioritized = arm_anchors + [i for i in ranked if i not in arm_anchors]

    if mode == "bm25l_recite":
        # Compact ~60-token Title/Abstract/arm anchor first, then relevance-ordered evidence
        prefix: list[int] = []
        used_tok = 0
        for c in chunks:
            if c.zone == "title_abstract" or c.index in arm_anchors:
                t_len = count_pair_tokens(tokenizer, c.text, "")
                if used_tok + t_len <= anchor_budget_tokens or not prefix:
                    prefix.append(c.index)
                    used_tok += t_len
                if used_tok >= anchor_budget_tokens:
                    break
        win_txt, sel_idx, pair_toks = _pack_chunks_in_budget(
            chunks, prioritized, claim_text, tokenizer, max_pair_tokens, natural_order=False, prefix_indices=prefix
        )
    else:
        win_txt, sel_idx, pair_toks = _pack_chunks_in_budget(
            chunks, prioritized, claim_text, tokenizer, max_pair_tokens, natural_order=True
        )

    suff, dual_app, dual_cov, unm = _compute_slot_coverage(win_txt, pico)
    return BM25LWindowResult(
        mode=mode,
        window_text=win_txt,
        selected_indices=sel_idx,
        n_total_chunks=len(chunks),
        pair_token_count=pair_toks,
        doc_token_count=doc_toks,
        passthrough_applied=False,
        slot_sufficiency=suff,
        dual_arm_applicable=dual_app,
        dual_arm_covered=dual_cov,
        unmatched_terms=unm,
        pass_count=1,
        pass2_triggered=False,
    )


def should_trigger_pass2(
    pass1_result: BM25LWindowResult,
    *,
    p_pass: float | None = None,
    max_pair_tokens: int = 512,
    suff_threshold: float = 0.65,
    unc_band: tuple[float, float] = (0.35, 0.65),
) -> bool:
    """Strictly gate Pass-2: only on >512-tok docs with low slot sufficiency or tight uncertainty."""
    if pass1_result.passthrough_applied or pass1_result.doc_token_count <= max_pair_tokens:
        return False
    if pass1_result.slot_sufficiency < suff_threshold:
        return True
    if p_pass is not None and unc_band[0] <= p_pass <= unc_band[1]:
        return True
    return False


def retrieve_bm25l_pass2(
    reference_text: str,
    claim_text: str,
    tokenizer: Any,
    pass1_result: BM25LWindowResult,
    *,
    max_pair_tokens: int = 512,
    natural_order: bool = True,
) -> BM25LWindowResult:
    """Single Pass-2 augmentation querying strictly unmatched terms + clinical synonyms."""
    if pass1_result.passthrough_applied or pass1_result.doc_token_count <= max_pair_tokens:
        return pass1_result
    chunks = chunk_document_with_zones(reference_text)
    if not chunks:
        return pass1_result
    sel_set = set(pass1_result.selected_indices)
    unread_idx = [c.index for c in chunks if c.index not in sel_set]
    if not unread_idx:
        return pass1_result

    # Expand unmatched terms with static clinical synonym map + polarity cues
    expanded_q: list[str] = list(pass1_result.unmatched_terms)
    for t in pass1_result.unmatched_terms:
        for syn in _CLINICAL_SYNONYMS.get(t.lower(), ()):
            expanded_q.extend(_toks(syn))
    if _NEG_POLARITY_RE.search(claim_text):
        expanded_q.extend(["no", "not", "significant", "difference"])
    if not expanded_q:
        return pass1_result

    unread_toks = [_toks(chunks[i].text) for i in unread_idx]
    p2_scores = _bm25l_scores(unread_toks, expanded_q)
    # Boost unread sentences containing polarity cues matching claim polarity
    scored_unread = sorted(
        (
            (p2_scores[k] * chunks[idx].zone_boost, idx)
            for k, idx in enumerate(unread_idx)
            if p2_scores[k] > 0.0
        ),
        key=lambda x: (-x[0], x[1]),
    )
    if not scored_unread:
        return pass1_result

    # Replace up to 2 lowest-priority Pass-1 filler sentences with top Pass-2 hits
    top_new = [idx for _, idx in scored_unread[:2]]
    keep = list(pass1_result.selected_indices[:-2]) if len(pass1_result.selected_indices) > 2 else list(pass1_result.selected_indices)
    combined = top_new + [i for i in keep if i not in top_new]
    win_txt, sel_idx, pair_toks = _pack_chunks_in_budget(
        chunks, combined, claim_text, tokenizer, max_pair_tokens, natural_order=natural_order
    )
    pico = compile_pico_query(claim_text)
    suff, dual_app, dual_cov, unm = _compute_slot_coverage(win_txt, pico)
    return BM25LWindowResult(
        mode="bm25l_pass2",
        window_text=win_txt,
        selected_indices=sel_idx,
        n_total_chunks=len(chunks),
        pair_token_count=pair_toks,
        doc_token_count=pass1_result.doc_token_count,
        passthrough_applied=False,
        slot_sufficiency=suff,
        dual_arm_applicable=dual_app,
        dual_arm_covered=dual_cov,
        unmatched_terms=unm,
        pass_count=2,
        pass2_triggered=True,
    )


def retrieve_v05_hybrid(
    reference_text: str,
    claim_text: str,
    tokenizer: Any,
    *,
    stratum: str = "ei",
    max_pair_tokens: int = 512,
    top_k_baseline: int = 6,
) -> tuple[str, str]:
    """Single-pass v0.5.0 length-gated hybrid retriever (1.0000x compute, zero torch).

    Policy (validated on d_tau_v03_2 in Phase 6B, alpha_spent=0.0):
      - stratum == "ei":       A0 natural order on <= 1,024 tok; bm25l_recite on > 1,024 tok.
      - stratum == "ragtruth": A0 natural order on <= 512 tok;   bm25l_recite on > 512 tok.
      - other/auto:            conservative A0 natural order on <= 1,024 tok; bm25l_recite on > 1,024 tok.

    Returns:
        (window_text, retriever_mode_used)
    """
    if not reference_text.strip():
        return "", "empty_reference"
    doc_toks = count_pair_tokens(tokenizer, reference_text, claim_text)
    if doc_toks <= max_pair_tokens:
        return reference_text, "passthrough_le_512"

    cutoff = 512 if stratum.lower().strip() == "ragtruth" else 1024
    if doc_toks > cutoff:
        res = retrieve_bm25l_window(
            reference_text,
            claim_text,
            tokenizer,
            mode="bm25l_recite",
            max_pair_tokens=max_pair_tokens,
        )
        return res.window_text, f"bm25l_recite_gt_{cutoff}"

    from medjudge.windowing.decomposer import decompose_clinical_claims  # noqa: PLC0415
    from medjudge.windowing.retriever import retrieve_evidence_window  # noqa: PLC0415

    claims = decompose_clinical_claims(claim_text, max_claims=6)
    query = claims[0].text if claims else claim_text
    win = retrieve_evidence_window(
        reference_text,
        query,
        tokenizer,
        top_k=top_k_baseline,
        max_pair_tokens=max_pair_tokens,
        passthrough_if_fits=True,
    )
    return win.window_text, f"a0_natural_le_{cutoff}"
