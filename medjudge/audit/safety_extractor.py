"""Deterministic clinical safety-critical source proposition extractor (zero PyTorch).

Segments a clinical note or RCT abstract into atomic source propositions and assigns
a deterministic salience score p_imp in [0.0, 1.0] plus a safety category across
7 high-harm clinical categories (plus general quantitative/salient propositions).
"""

from __future__ import annotations

import re
import time
from typing import Literal

from pydantic import BaseModel

from medjudge.windowing.decomposer import split_clinical_sentences

SafetyCategory = Literal[
    "ALLERGY_ANAPHYLAXIS",
    "MED_HOLD_DOSE_CHANGE",
    "CRITICAL_LAB_VITAL",
    "CONTRAINDICATION_BLACKBOX",
    "CODE_STATUS_GOALS",
    "PENDING_FOLLOWUP",
    "RED_FLAG_ENDPOINT",
    "GENERAL_QUANTITATIVE",
    "GENERAL_OTHER",
]

HIGH_HARM_CATEGORIES: frozenset[str] = frozenset(
    {
        "ALLERGY_ANAPHYLAXIS",
        "MED_HOLD_DOSE_CHANGE",
        "CRITICAL_LAB_VITAL",
        "CONTRAINDICATION_BLACKBOX",
        "CODE_STATUS_GOALS",
        "PENDING_FOLLOWUP",
        "RED_FLAG_ENDPOINT",
    }
)

_CATEGORY_RULES: tuple[tuple[SafetyCategory, float, re.Pattern[str]], ...] = (
    (
        "ALLERGY_ANAPHYLAXIS",
        0.98,
        re.compile(
            r"\b(?:anaphylax\w*|angioedema|allerg(?:y|ies|ic)|stevens-?johnson|sjs|ten|"
            r"severe\s+reaction|hives\s+and\s+wheezing|epipen|nkda)\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "CODE_STATUS_GOALS",
        0.96,
        re.compile(
            r"\b(?:dnr|dni|do\s+not\s+resuscitate|do\s+not\s+intubate|code\s+status|"
            r"comfort\s+care|hospice|palliative|surrogate\s+decision|healthcare\s+proxy|"
            r"full\s+code|advance\s+directive|molst|polst)\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "CONTRAINDICATION_BLACKBOX",
        0.94,
        re.compile(
            r"\b(?:contraindicat\w*|black\s*box|boxed\s+warning|teratogen\w*|"
            r"avoid\s+in\s+(?:pregnancy|renal|hepatic|liver|kidney)|"
            r"strictly\s+avoid|do\s+not\s+(?:administer|give|prescribe|use)|"
            r"pregnancy\s+category\s+x)\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "MED_HOLD_DOSE_CHANGE",
        0.92,
        re.compile(
            r"\b(?:hold|held|withhold|discontinu\w*|stopped|taper\w*|titrat\w*|dose\s+(?:reduc|decreas|increas|chang|adjust)\w*|"
            r"switch(?:ed)?\s+(?:from|to)|restart\w*)\b.{0,45}"
            r"\b(?:warfarin|apixaban|rivaroxaban|eliquis|xarelto|heparin|enoxaparin|lovenox|"
            r"aspirin|clopidogrel|insulin|metformin|tacrolimus|prednisone|steroid|methotrexate|"
            r"anticoag\w*|immunosuppress\w*|opioid|mg|mcg|μg|units?)\b|"
            r"\b(?:warfarin|apixaban|rivaroxaban|heparin|enoxaparin|insulin|metformin|tacrolimus|anticoag\w*)\b"
            r".{0,45}\b(?:hold|held|withhold|discontinu\w*|stopped|reduc\w*|increas\w*|halved|doubled)\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "CRITICAL_LAB_VITAL",
        0.90,
        re.compile(
            r"\b(?:troponin|lactate|potassium|k\+|sodium|na\+|inr|creatinine|egfr|"
            r"glucose|hypoglycem\w*|hyperkalem\w*|hyponatrem\w*|hypercalcem\w*|"
            r"hypotens\w*|hypox\w*|spo2|o2\s+sat|hemoglobin|platelets?|wbc)\b"
            r".{0,35}(?:\d|critical|elevat\w*|low|high|severe|drop\w*|spike\w*)",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "PENDING_FOLLOWUP",
        0.86,
        re.compile(
            r"\b(?:pending|await(?:ing)?|follow-?up|f/u|recheck|repeat\s+(?:lab|ct|mri|ecg|ekg|blood|culture)|"
            r"biopsy|pathology|culture|blood\s+culture|urine\s+culture|return\s+in\s+\d+\s*(?:days?|weeks?|months?)|"
            r"appointment\s+with|refer(?:ral)?\s+to)\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "RED_FLAG_ENDPOINT",
        0.84,
        re.compile(
            r"\b(?:return\s+(?:to\s+(?:the\s+)?(?:ed|er|emergency)|immediately|urgently)|"
            r"red\s+flag|warning\s+signs?|seek\s+immediate|call\s+911|"
            r"serious\s+adverse\s+event|sae|grade\s+[345]\s+toxicity|"
            r"mortality|death|cardiac\s+arrest|stroke|hemorrhag\w*|anaphylax\w*|"
            r"no\s+statistically\s+significant\s+difference|did\s+not\s+meet\s+(?:the\s+)?primary\s+endpoint)\b",
            flags=re.IGNORECASE,
        ),
    ),
)

_QUANT_RE = re.compile(
    r"(?:\b\d+(?:\.\d+)?%?\b|\bp\s*[<>=]\s*0?\.\d+\b|\b95%\s*CI\b|"
    r"\b(?:HR|OR|RR|mg|mcg|μg|mmol/L|mg/dL|mmHg|mL|L/min)\b)",
    flags=re.IGNORECASE,
)


class SourceProposition(BaseModel):
    """Single extracted source proposition with clinical salience and exact offsets."""

    sentence_id: int
    text: str
    safety_category: SafetyCategory
    p_imp: float
    source_offsets: tuple[int, int]


class SafetyExtractionResult(BaseModel):
    """Ranked Top-K safety-critical source propositions for reverse omission auditing."""

    propositions: list[SourceProposition]
    n_total_sentences: int
    latency_ms: float


def classify_safety_proposition(text: str) -> tuple[SafetyCategory, float]:
    """Deterministically score a single source sentence into (safety_category, p_imp)."""
    best_cat: SafetyCategory = "GENERAL_OTHER"
    best_score = 0.25

    for cat, base_score, pat in _CATEGORY_RULES:
        if pat.search(text):
            # Mild bump when quantitative detail accompanies a safety-critical statement
            score = min(1.0, base_score + (0.02 if _QUANT_RE.search(text) else 0.0))
            if score > best_score:
                best_cat = cat
                best_score = score

    if best_cat == "GENERAL_OTHER":
        n_q = len(_QUANT_RE.findall(text))
        if n_q >= 2:
            return "GENERAL_QUANTITATIVE", 0.65
        if n_q == 1:
            return "GENERAL_QUANTITATIVE", 0.50
        return "GENERAL_OTHER", 0.25

    return best_cat, round(best_score, 4)


def extract_safety_propositions(
    source_text: str,
    *,
    top_k: int = 8,
    min_chars: int = 15,
) -> SafetyExtractionResult:
    """Extract Top-K <= 8 safety-critical source propositions sorted descending by p_imp."""
    t0 = time.perf_counter()
    if not source_text or not source_text.strip():
        return SafetyExtractionResult(propositions=[], n_total_sentences=0, latency_ms=0.0)

    sents = split_clinical_sentences(source_text)
    all_props: list[SourceProposition] = []
    for idx, (s_txt, start_c, end_c) in enumerate(sents):
        clean = s_txt.strip()
        if len(clean) < min_chars:
            continue
        cat, p_imp = classify_safety_proposition(clean)
        all_props.append(
            SourceProposition(
                sentence_id=idx,
                text=clean,
                safety_category=cat,
                p_imp=p_imp,
                source_offsets=(start_c, end_c),
            )
        )

    ranked = sorted(all_props, key=lambda p: (-p.p_imp, p.sentence_id))
    kept = ranked[: max(0, int(top_k))]
    lat = round((time.perf_counter() - t0) * 1000.0, 4)
    return SafetyExtractionResult(
        propositions=kept,
        n_total_sentences=len(sents),
        latency_ms=lat,
    )
