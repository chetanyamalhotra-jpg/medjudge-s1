"""Deterministic clinical-safe atomic claim decomposition (zero PyTorch)."""

from __future__ import annotations

import re

from pydantic import BaseModel

_ABBREV_RE = re.compile(
    r"(?:\b(?:Dr|Mr|Mrs|Ms|Prof|vs|Fig|No|approx|St|al)|"
    r"\b(?:e\.g|i\.e|U\.S|p\.o|q\.d|b\.i\.d|t\.i\.d|i\.v))\.$",
    flags=re.IGNORECASE,
)

_ABSTENTION_RE = re.compile(
    r"(?:\bdoes\s+not\s+(?:report|mention|specify|provide|state|include|contain)\b|"
    r"\bdo\s+not\s+(?:report|mention|specify|provide|state|include|contain)\b|"
    r"\bnot\s+(?:reported|mentioned|specified|provided|stated|available|included|described)\b|"
    r"\bcannot\s+be\s+(?:determined|assessed|established|concluded|verified)\b|"
    r"\bunable\s+to\s+(?:determine|assess|establish|conclude|verify)\b|"
    r"\binsufficient\s+(?:evidence|information|data|detail)\b|"
    r"\bno\s+(?:data|information|evidence|mention)\b|"
    r"\babsent\s+from\s+(?:the\s+)?(?:abstract|text|context|passage|study)\b|"
    r"\bmissing\s+from\s+(?:the\s+)?(?:abstract|text|context|passage|study)\b)",
    flags=re.IGNORECASE,
)

_CLAUSE_SPLIT_RE = re.compile(
    r"(?:;\s+|,\s+(?:whereas|while|however,|although|but)\s+)",
    flags=re.IGNORECASE,
)

_PREDICATE_HINT_RE = re.compile(
    r"(?:\d|%|\bp\s*[<>=]\s*0?\.\d+|\b(?:is|are|was|were|be|been|has|have|had|"
    r"did|does|reduced|lowered|increased|decreased|improved|worsened|showed|"
    r"demonstrated|achieved|associated|caused|prevented|compared|exceeded|"
    r"remained|differed|led|produced|had|resulted|occurred|experienced)\b)",
    flags=re.IGNORECASE,
)


class AtomicClaim(BaseModel):
    """Single atomic clinical claim with exact character offsets in candidate_text."""

    claim_id: str
    text: str
    start_char: int
    end_char: int
    is_abstention: bool = False


def is_abstention_claim(text: str) -> bool:
    """Return True when text expresses explicit clinical abstention/missing-evidence refusal."""
    return bool(_ABSTENTION_RE.search(text))


def split_clinical_sentences(text: str) -> list[tuple[str, int, int]]:
    """Split text into (sentence, start_char, end_char) protecting decimals, stats, and abbreviations."""
    n = len(text)
    if not text.strip():
        return []

    spans: list[tuple[int, int]] = []
    paren_depth = 0
    bracket_depth = 0
    seg_start = 0

    i = 0
    while i < n:
        ch = text[i]
        if ch == "(":
            paren_depth += 1
        elif ch == ")" and paren_depth > 0:
            paren_depth -= 1
        elif ch == "[":
            bracket_depth += 1
        elif ch == "]" and bracket_depth > 0:
            bracket_depth -= 1
        elif ch in ".!?" and paren_depth == 0 and bracket_depth == 0:
            is_boundary = True
            if ch == ".":
                # Decimal number (e.g. 0.05, 3.1)
                prev_ch = text[i - 1] if i > 0 else ""
                next_ch = text[i + 1] if i + 1 < n else ""
                if prev_ch.isdigit() and next_ch.isdigit():
                    is_boundary = False
                elif next_ch and not next_ch.isspace() and next_ch not in '"\')]}':
                    is_boundary = False
                else:
                    prefix = text[seg_start : i + 1]
                    if _ABBREV_RE.search(prefix):
                        is_boundary = False
                    # Handle "et al." where "al." follows "et "
                    if prefix.lower().endswith("et al."):
                        is_boundary = False
            if is_boundary:
                # Advance past closing quotes/parens if immediately attached
                end_idx = i + 1
                while end_idx < n and text[end_idx] in '"\')]':
                    end_idx += 1
                # Require end of string or whitespace after boundary
                if end_idx == n or text[end_idx].isspace():
                    spans.append((seg_start, end_idx))
                    seg_start = end_idx
                    while seg_start < n and text[seg_start].isspace():
                        seg_start += 1
                    i = seg_start
                    continue
        i += 1

    if seg_start < n:
        spans.append((seg_start, n))

    out: list[tuple[str, int, int]] = []
    for s, e in spans:
        sub = text[s:e]
        stripped = sub.strip()
        if not stripped:
            continue
        lead_ws = len(sub) - len(sub.lstrip())
        trail_ws = len(sub) - len(sub.rstrip())
        cs = s + lead_ws
        ce = e - trail_ws
        out.append((text[cs:ce], cs, ce))
    return out


def _has_factual_predicate(clause: str) -> bool:
    words = re.findall(r"\S+", clause)
    return len(words) >= 4 and bool(_PREDICATE_HINT_RE.search(clause))


def _split_compound_clause(text: str, base_start: int, base_end: int) -> list[tuple[int, int]]:
    """Split a sentence on contrastive/semicolon boundaries outside parens if both sides are factual."""
    sent = text[base_start:base_end]
    # Find candidate split positions outside parens/brackets
    paren = 0
    bracket = 0
    in_parens_mask = [False] * len(sent)
    for idx, ch in enumerate(sent):
        if ch == "(":
            paren += 1
        elif ch == ")" and paren > 0:
            paren -= 1
        elif ch == "[":
            bracket += 1
        elif ch == "]" and bracket > 0:
            bracket -= 1
        in_parens_mask[idx] = (paren > 0) or (bracket > 0)

    split_points: list[tuple[int, int]] = []
    for m in _CLAUSE_SPLIT_RE.finditer(sent):
        if not in_parens_mask[m.start()]:
            split_points.append((m.start(), m.end()))

    if not split_points:
        return [(base_start, base_end)]

    raw_parts: list[tuple[int, int]] = []
    cur = 0
    for ms, me in split_points:
        raw_parts.append((cur, ms + (1 if sent[ms] == ";" else 0)))
        cur = me
    raw_parts.append((cur, len(sent)))

    # Validate each split: only keep splits where adjacent parts both have factual predicates
    merged_parts: list[tuple[int, int]] = [raw_parts[0]]
    for nxt_s, nxt_e in raw_parts[1:]:
        prev_s, prev_e = merged_parts[-1]
        left_txt = sent[prev_s:prev_e].strip()
        right_txt = sent[nxt_s:nxt_e].strip()
        if _has_factual_predicate(left_txt) and _has_factual_predicate(right_txt):
            merged_parts.append((nxt_s, nxt_e))
        else:
            merged_parts[-1] = (prev_s, nxt_e)

    final: list[tuple[int, int]] = []
    for ps, pe in merged_parts:
        sub = sent[ps:pe]
        if not sub.strip():
            continue
        lead = len(sub) - len(sub.lstrip())
        trail = len(sub) - len(sub.rstrip())
        final.append((base_start + ps + lead, base_start + pe - trail))
    return final or [(base_start, base_end)]


def decompose_clinical_claims(candidate_text: str, max_claims: int = 6) -> list[AtomicClaim]:
    """Decompose candidate_text into deterministic atomic clinical claims with exact offsets."""
    if not candidate_text or not candidate_text.strip():
        return []

    sentences = split_clinical_sentences(candidate_text)
    if not sentences:
        return []

    # Preserve abstention/refusal intent as a single unfragmented claim
    if is_abstention_claim(candidate_text) and len(sentences) <= 2:
        cs = sentences[0][1]
        ce = sentences[-1][2]
        return [
            AtomicClaim(
                claim_id="c0",
                text=candidate_text[cs:ce],
                start_char=cs,
                end_char=ce,
                is_abstention=True,
            )
        ]

    spans: list[tuple[int, int, bool]] = []
    for sent_txt, s_start, s_end in sentences:
        if is_abstention_claim(sent_txt):
            spans.append((s_start, s_end, True))
        else:
            for cs, ce in _split_compound_clause(candidate_text, s_start, s_end):
                spans.append((cs, ce, is_abstention_claim(candidate_text[cs:ce])))

    if max_claims > 0 and len(spans) > max_claims:
        head = spans[: max_claims - 1]
        tail_start = spans[max_claims - 1][0]
        tail_end = spans[-1][1]
        tail_abs = any(x[2] for x in spans[max_claims - 1 :])
        spans = [*head, (tail_start, tail_end, tail_abs)]

    return [
        AtomicClaim(
            claim_id=f"c{idx}",
            text=candidate_text[cs:ce],
            start_char=cs,
            end_char=ce,
            is_abstention=is_abs,
        )
        for idx, (cs, ce, is_abs) in enumerate(spans)
    ]
