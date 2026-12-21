"""Asymmetric zero-torch clinical symbolic auditor (42-digit Decimal precision).

Design Contract:
  - VIOLATION -> deterministic local AUTO_FAIL (1x cost, zero false-PASS risk)
  - SILENCE   -> UNCOVERED (never emits AUTO_PASS)

Checks:
  1. 42-digit Decimal unit & dose algebra (g, mg, mcg/μg, mL, L, mmol/L, mg/dL, %,
     mg/kg, mg/kg/day) with exact molar-to-mass analyte factors:
       - glucose:    1 mmol/L = 18.016 mg/dL
       - BUN:        1 mmol/L = 2.8 mg/dL
       - creatinine: 1 mg/dL  = 88.4 μmol/L  (equiv. 0.0884 mmol/L)
     Benign rounding within ±2.0% is ignored.
  2. Statistical & comparator consistency re-executor:
       - p-value threshold vs. significance polarity (p < 0.05 vs p >= 0.05)
       - 95% CI containment (low <= est <= high)
       - Null-value crossing (1.0 for HR/OR/RR, 0.0 for mean diff) vs. significance claim
  3. Paragraph-stateful discourse & quote-scope gate:
       - PATIENT vs. NON_PATIENT (family/kin history cues)
       - Explicit negation scope (NegEx-style cues)
       - Verbatim quote verification (normalized substring match + polarity/subject scope)
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, getcontext
from typing import Literal

getcontext().prec = 42

_TOLERANCE = Decimal("0.02")  # ±2% rounding tolerance

# Mass/volume base conversion factors (to base mg or mL)
_MASS_TO_MG: dict[str, Decimal] = {
    "g": Decimal("1000"),
    "gm": Decimal("1000"),
    "mg": Decimal("1"),
    "mcg": Decimal("0.001"),
    "μg": Decimal("0.001"),
    "ug": Decimal("0.001"),
}
_VOL_TO_ML: dict[str, Decimal] = {
    "l": Decimal("1000"),
    "ml": Decimal("1"),
}
_CONC_DOSE_UNITS = {
    "mg/kg": ("mass_per_kg", Decimal("1")),
    "mcg/kg": ("mass_per_kg", Decimal("0.001")),
    "μg/kg": ("mass_per_kg", Decimal("0.001")),
    "g/kg": ("mass_per_kg", Decimal("1000")),
    "mg/kg/day": ("mass_per_kg_day", Decimal("1")),
    "mcg/kg/day": ("mass_per_kg_day", Decimal("0.001")),
    "μg/kg/day": ("mass_per_kg_day", Decimal("0.001")),
}

# Exact molar-to-mass analyte conversion factors
_ANALYTE_CONVERSIONS: dict[str, tuple[str, str, Decimal]] = {
    # analyte: (source_unit, target_unit, target = source * factor)
    "glucose": ("mmol/l", "mg/dl", Decimal("18.016")),
    "bun": ("mmol/l", "mg/dl", Decimal("2.8")),
    "creatinine": ("mg/dl", "μmol/l", Decimal("88.4")),
}

_QTY_RE = re.compile(
    r"(?P<val>\d+(?:\.\d+)?)\s*(?P<unit>mg/kg/day|mcg/kg/day|μg/kg/day|mg/kg|mcg/kg|μg/kg|g/kg|"
    r"mmol/l|μmol/l|umol/l|mg/dl|g/dl|mcg|μg|ug|mg|gm|g|ml|l|%)(?![a-zA-Z])",
    flags=re.IGNORECASE,
)

_P_VAL_RE = re.compile(r"\bp\s*(?P<op><=|<|>=|>|=)\s*(?P<val>0?\.\d+|1\.0+|0|1)\b", flags=re.IGNORECASE)
_EST_CI_RE = re.compile(
    r"\b(?P<metric>HR|OR|RR|hazard\s+ratio|odds\s+ratio|relative\s+risk|mean\s+difference|MD)\b"
    r"[^.;\n]{0,25}?"
    r"(?P<est>-?\d+(?:\.\d+)?)"
    r"[^.;\n]{0,20}?"
    r"(?:95%\s*CI\s*[:=]?\s*|\[\s*|\(\s*)"
    r"(?P<lo>-?\d+(?:\.\d+)?)\s*(?:to|–|-|,)\s*(?P<hi>-?\d+(?:\.\d+)?)",
    flags=re.IGNORECASE,
)
_SIG_POS_RE = re.compile(
    r"\b(?:statistically\s+significant(?:ly)?|significantly\s+(?:increased|reduced|decreased|lower|lowered|higher|raised|improved|worse|associated))\b",
    flags=re.IGNORECASE,
)
_SIG_NEG_RE = re.compile(
    r"\b(?:no\s+statistically\s+significant|not\s+statistically\s+significant|no\s+significant\s+(?:difference|effect|reduction|increase|association)|non-?significant)\b",
    flags=re.IGNORECASE,
)
_QUOTE_RE = re.compile(r'"([^"]{12,300})"')
_NON_PATIENT_RE = re.compile(
    r"\b(?:mother|father|sister|brother|parent|parents|maternal|paternal|family\s+history|"
    r"grandmother|grandfather|sibling|uncle|aunt|cousin|son|daughter|wife|husband)\b",
    flags=re.IGNORECASE,
)
_PATIENT_NEG_RE = re.compile(
    r"\b(?:no|not|denies|denied|without|negative\s+for|absent|no\s+evidence\s+of|no\s+history\s+of|ruled\s+out)\b",
    flags=re.IGNORECASE,
)
_CONDITION_WORDS = (
    "diabetes", "hypertension", "cancer", "carcinoma", "asthma", "stroke", "sepsis",
    "infection", "allergy", "fracture", "anemia", "arrhythmia", "depression",
    "schizophrenia", "bleeding", "hemorrhage", "pneumonia", "myocardial infarction",
    "heart failure", "renal failure", "copd", "smoking", "pregnant", "pregnancy",
)


_QUOTE_ATTR_RE = re.compile(
    r"\b(?:wrote|writes|state|states|stated|note|notes|noted|quote|quotes|quoted|"
    r"say|says|said|read|reads|report|reports|reported|describe|describes|described|"
    r"according\s+to|text\s+says|authors\s+claim|study\s+claims)\s*[:,-]?\s*$",
    flags=re.IGNORECASE,
)


def _norm_text_punct(t: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\s]", " ", t.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


@dataclass(frozen=True)
class SymbolicFinding:
    """Single deterministic symbolic contradiction or advisory finding."""

    rule_id: str
    reason_code: str
    detail: str
    severity: Literal["HARD_VIOLATION", "ADVISORY_FLAG"] = "HARD_VIOLATION"
    reference_span: tuple[int, int] | None = None
    candidate_span: tuple[int, int] | None = None


@dataclass(frozen=True)
class SymbolicAuditResult:
    """Aggregate output of SymbolicAuditor.audit() (3-state severity tiering)."""

    symbolic_status: Literal["HARD_VIOLATION", "ADVISORY_FLAG", "UNCOVERED"]
    auto_fail: bool
    advisory_review: bool
    reason_code: str | None
    findings: tuple[SymbolicFinding, ...]
    latency_ms: float


def _to_decimal(s: str) -> Decimal | None:
    try:
        return Decimal(s)
    except InvalidOperation:
        return None


def _norm_unit(u: str) -> str:
    low = u.lower().replace("ug", "μg").replace("umol/l", "μmol/l")
    return low


def _rel_diff(a: Decimal, b: Decimal) -> Decimal:
    denom = max(abs(a), abs(b), Decimal("1e-30"))
    return abs(a - b) / denom


def _same_family_to_base(
    val: Decimal, unit: str, analyte: str | None = None
) -> tuple[str, Decimal] | None:
    u = _norm_unit(unit)
    if u in _MASS_TO_MG:
        return "mass_mg", val * _MASS_TO_MG[u]
    if u in _VOL_TO_ML:
        return "vol_ml", val * _VOL_TO_ML[u]
    if u in _CONC_DOSE_UNITS:
        fam, mult = _CONC_DOSE_UNITS[u]
        return fam, val * mult
    if u == "%":
        return "percent", val
    # Molar-to-mass analyte conversions
    if analyte and analyte in _ANALYTE_CONVERSIONS:
        src_u, tgt_u, factor = _ANALYTE_CONVERSIONS[analyte]
        if u == src_u:
            return f"{analyte}_{tgt_u}", val * factor
        if u == tgt_u:
            return f"{analyte}_{tgt_u}", val
        if analyte == "creatinine" and u == "mmol/l":
            # 1 mmol/L = 1000 μmol/L
            return f"{analyte}_{tgt_u}", val * Decimal("1000")
    if u in ("mg/dl", "g/dl"):
        return "conc_mg_dl", val * (Decimal("1000") if u == "g/dl" else Decimal("1"))
    if u in ("mmol/l", "μmol/l"):
        return "conc_umol_l", val * (Decimal("1000") if u == "mmol/l" else Decimal("1"))
    return None


def _extract_unit_entries(text: str) -> list[tuple[Decimal, str, str | None, str, tuple[int, int]]]:
    """Return list of (Decimal value, norm_unit, analyte_or_None, local_context, span)."""
    entries: list[tuple[Decimal, str, str | None, str, tuple[int, int]]] = []
    for m in _QTY_RE.finditer(text):
        d = _to_decimal(m.group("val"))
        if d is None:
            continue
        u = _norm_unit(m.group("unit"))
        ws = max(0, m.start() - 40)
        we = min(len(text), m.end() + 25)
        ctx = text[ws:we].lower()
        analyte = None
        for an in _ANALYTE_CONVERSIONS:
            if an in ctx:
                analyte = an
                break
        entries.append((d, u, analyte, ctx, (m.start(), m.end())))
    return entries


def _drug_or_subject_anchor(ctx: str) -> set[str]:
    stop = {
        "the", "and", "was", "were", "with", "from", "given", "dose", "daily", "level",
        "total", "mean", "median", "serum", "blood", "plasma", "oral", "group", "study",
        "patients", "patient", "of", "in", "to", "at", "per", "day", "for", "after",
    }
    toks = re.findall(r"[a-z]{4,}", ctx)
    return {t for t in toks if t not in stop}


class SymbolicAuditor:
    """Asymmetric clinical symbolic auditor: VIOLATION -> AUTO_FAIL, SILENCE -> UNCOVERED."""

    def __init__(self, *, rounding_tolerance: Decimal = _TOLERANCE) -> None:
        self.rounding_tolerance = rounding_tolerance

    def _check_unit_and_dose_algebra(self, ref: str, cand: str) -> list[SymbolicFinding]:
        findings: list[SymbolicFinding] = []
        ref_entries = _extract_unit_entries(ref)
        cand_entries = _extract_unit_entries(cand)
        if not ref_entries or not cand_entries:
            return findings

        for c_val, c_unit, c_an, c_ctx, c_span in cand_entries:
            c_base = _same_family_to_base(c_val, c_unit, c_an)
            if c_base is None:
                continue
            c_fam, c_norm = c_base
            c_anchors = _drug_or_subject_anchor(c_ctx)
            if not c_an and not c_anchors:
                continue

            # Find matching reference quantities sharing analyte or ≥1 substantive anchor
            matched_ref: list[tuple[Decimal, str, tuple[int, int]]] = []
            for r_val, r_unit, r_an, r_ctx, r_span in ref_entries:
                r_base = _same_family_to_base(r_val, r_unit, r_an or c_an)
                if r_base is None:
                    continue
                r_fam, r_norm = r_base
                if r_fam != c_fam:
                    continue
                if (c_an and r_an == c_an) or (c_anchors & _drug_or_subject_anchor(r_ctx)):
                    matched_ref.append((r_norm, r_unit, r_span))

            if not matched_ref:
                continue
            # Only flag if NO matched reference quantity agrees within rounding tolerance
            if any(_rel_diff(c_norm, r_norm) <= self.rounding_tolerance for r_norm, _, _ in matched_ref):
                continue

            # Check for exact unit-magnitude inversions (e.g., 500 mg vs 500 g or 500 mcg)
            # or clear analyte conversion mismatch (> 2% after exact Decimal molar-mass factor)
            r_norm, r_unit, r_span = matched_ref[0]
            ratio = (c_norm / r_norm) if r_norm != 0 else Decimal("0")
            is_mag_inversion = ratio in (
                Decimal("1000"), Decimal("0.001"), Decimal("1000000"), Decimal("0.000001")
            )
            is_analyte_mismatch = c_an is not None and _rel_diff(c_norm, r_norm) > Decimal("0.05")
            if is_mag_inversion or is_analyte_mismatch:
                rule = "UNIT_MAGNITUDE_INVERSION" if is_mag_inversion else "ANALYTE_CONVERSION_MISMATCH"
                findings.append(
                    SymbolicFinding(
                        rule_id=rule,
                        reason_code=f"SYM_{rule}",
                        detail=f"cand={c_val}{c_unit} vs ref_base_ratio={float(ratio):.4g}",
                        reference_span=r_span,
                        candidate_span=c_span,
                    )
                )
        return findings

    def _check_stats_and_comparators(self, ref: str, cand: str) -> list[SymbolicFinding]:
        findings: list[SymbolicFinding] = []

        # 1. CI containment & null-crossing inside candidate itself
        for m in _EST_CI_RE.finditer(cand):
            est = _to_decimal(m.group("est"))
            lo = _to_decimal(m.group("lo"))
            hi = _to_decimal(m.group("hi"))
            if est is None or lo is None or hi is None:
                continue
            if lo > hi or est < lo or est > hi:
                findings.append(
                    SymbolicFinding(
                        rule_id="CI_CONTAINMENT_VIOLATION",
                        reason_code="SYM_CI_CONTAINMENT_VIOLATION",
                        detail=f"est={est} outside [{lo}, {hi}]",
                        candidate_span=(m.start(), m.end()),
                    )
                )
                continue
            metric = m.group("metric").lower()
            null_val = Decimal("0") if ("mean" in metric or metric == "md") else Decimal("1")
            crosses_null = lo <= null_val <= hi
            # Check local sentence polarity around the CI
            s_start = max(0, m.start() - 50)
            s_end = min(len(cand), m.end() + 70)
            local = cand[s_start:s_end]
            has_pos = bool(_SIG_POS_RE.search(local))
            has_neg = bool(_SIG_NEG_RE.search(local))
            if crosses_null and has_pos and not has_neg:
                findings.append(
                    SymbolicFinding(
                        rule_id="CI_NULL_CROSSING_POLARITY_CONFLICT",
                        reason_code="SYM_CI_NULL_CROSSING_POLARITY_CONFLICT",
                        detail=f"{metric} 95% CI [{lo}, {hi}] crosses {null_val} but claimed significant",
                        candidate_span=(m.start(), m.end()),
                    )
                )

        # 2. p-value vs significance polarity (self-consistency inside candidate)
        for m in _P_VAL_RE.finditer(cand):
            val = _to_decimal(m.group("val"))
            op = m.group("op")
            if val is None:
                continue
            s_start = max(0, m.start() - 60)
            s_end = min(len(cand), m.end() + 60)
            local = cand[s_start:s_end]
            has_pos = bool(_SIG_POS_RE.search(local))
            has_neg = bool(_SIG_NEG_RE.search(local))
            if op in (">", ">=", "=") and val >= Decimal("0.05") and has_pos and not has_neg:
                findings.append(
                    SymbolicFinding(
                        rule_id="P_VALUE_POLARITY_CONFLICT",
                        reason_code="SYM_P_VALUE_POLARITY_CONFLICT",
                        detail=f"p {op} {val} (>= 0.05) paired with significant claim",
                        candidate_span=(m.start(), m.end()),
                    )
                )
            elif op in ("<", "<=") and val < Decimal("0.05") and has_neg and not has_pos:
                findings.append(
                    SymbolicFinding(
                        rule_id="P_VALUE_POLARITY_CONFLICT",
                        reason_code="SYM_P_VALUE_POLARITY_CONFLICT",
                        detail=f"p {op} {val} (< 0.05) paired with non-significant claim",
                        candidate_span=(m.start(), m.end()),
                    )
                )

        # 3. Cross-text p-value significance flip -> ADVISORY_FLAG (heuristic cross-study matching)
        ref_ps = [_to_decimal(m.group("val")) for m in _P_VAL_RE.finditer(ref)]
        cand_ps = [_to_decimal(m.group("val")) for m in _P_VAL_RE.finditer(cand)]
        ref_ps = [x for x in ref_ps if x is not None]
        cand_ps = [x for x in cand_ps if x is not None]
        if len(ref_ps) == 1 and len(cand_ps) == 1:
            r_sig = ref_ps[0] < Decimal("0.05")
            c_sig = cand_ps[0] < Decimal("0.05")
            if r_sig != c_sig and _rel_diff(ref_ps[0], cand_ps[0]) > Decimal("0.10"):
                findings.append(
                    SymbolicFinding(
                        rule_id="REF_CAND_P_VALUE_MISMATCH",
                        reason_code="SYM_ADV_REF_CAND_P_VALUE_MISMATCH",
                        detail=f"ref_p={ref_ps[0]} vs cand_p={cand_ps[0]}",
                        severity="ADVISORY_FLAG",
                    )
                )

        return findings

    def _check_discourse_and_quotes(self, ref: str, cand: str) -> list[SymbolicFinding]:
        findings: list[SymbolicFinding] = []
        norm_ref = _norm_text_punct(ref)

        # 1. Verbatim quote existence:
        #    - Explicit attribution verb immediately before quote + >=4 words -> HARD_VIOLATION
        #    - Unattributed quote (>=4 words) absent from reference -> ADVISORY_FLAG (REVIEW)
        if norm_ref:
            for qm in _QUOTE_RE.finditer(cand):
                q_norm = _norm_text_punct(qm.group(1))
                if len(q_norm.split()) < 4:
                    continue
                if q_norm not in norm_ref:
                    prefix = cand[max(0, qm.start() - 45) : qm.start()]
                    is_attributed = bool(_QUOTE_ATTR_RE.search(prefix))
                    if is_attributed:
                        findings.append(
                            SymbolicFinding(
                                rule_id="FABRICATED_VERBATIM_QUOTE",
                                reason_code="SYM_FABRICATED_VERBATIM_QUOTE",
                                detail="attributed quoted span (>=4 words) absent from normalized reference",
                                severity="HARD_VIOLATION",
                                candidate_span=(qm.start(), qm.end()),
                            )
                        )
                    else:
                        findings.append(
                            SymbolicFinding(
                                rule_id="UNATTRIBUTED_QUOTE_MISMATCH",
                                reason_code="SYM_ADV_UNATTRIBUTED_QUOTE_MISMATCH",
                                detail="unattributed quoted span absent from normalized reference",
                                severity="ADVISORY_FLAG",
                                candidate_span=(qm.start(), qm.end()),
                            )
                        )

        # 2. Paragraph-stateful PATIENT vs NON_PATIENT subject attribution check
        ref_paras = [p.strip() for p in re.split(r"\n+", ref) if p.strip()]
        cand_low = cand.lower()
        for cond in _CONDITION_WORDS:
            if cond not in cand_low:
                continue
            # Check if candidate asserts PATIENT has the condition (not negated, not family history)
            for cm in re.finditer(rf"\b{re.escape(cond)}\b", cand_low):
                c_win = cand_low[max(0, cm.start() - 45) : min(len(cand_low), cm.end() + 25)]
                cand_is_non_patient = bool(_NON_PATIENT_RE.search(c_win))
                cand_is_neg = bool(_PATIENT_NEG_RE.search(c_win))
                if cand_is_non_patient or cand_is_neg:
                    continue
                cand_asserts_patient = bool(
                    re.search(r"\b(?:patient|subject|he|she|they)\b.{0,30}\b(?:has|had|with|diagnosed|history\s+of|suffers)\b", c_win)
                )
                if not cand_asserts_patient:
                    continue

                # Check every reference paragraph mentioning this condition
                ref_mentions_patient_pos = False
                ref_mentions_only_non_patient_or_neg = False
                for para in ref_paras:
                    pl = para.lower()
                    if cond not in pl:
                        continue
                    for rm in re.finditer(rf"\b{re.escape(cond)}\b", pl):
                        r_win = pl[max(0, rm.start() - 45) : min(len(pl), rm.end() + 25)]
                        r_non_pat = bool(_NON_PATIENT_RE.search(r_win))
                        r_neg = bool(_PATIENT_NEG_RE.search(r_win))
                        if r_non_pat or r_neg:
                            ref_mentions_only_non_patient_or_neg = True
                        else:
                            ref_mentions_patient_pos = True
                if ref_mentions_only_non_patient_or_neg and not ref_mentions_patient_pos:
                    findings.append(
                        SymbolicFinding(
                            rule_id="SUBJECT_OR_NEGATION_SCOPE_VIOLATION",
                            reason_code="SYM_ADV_SUBJECT_OR_NEGATION_SCOPE",
                            detail=f"patient-positive assertion of '{cond}' contradicts negated/non-patient reference scope",
                            severity="ADVISORY_FLAG",
                            candidate_span=(cm.start(), cm.end()),
                        )
                    )
                    break

        return findings

    def audit(self, reference_text: str, candidate_text: str) -> SymbolicAuditResult:
        """Run all asymmetric symbolic checks returning HARD_VIOLATION, ADVISORY_FLAG, or UNCOVERED."""
        t0 = time.perf_counter()
        findings: list[SymbolicFinding] = []
        findings.extend(self._check_unit_and_dose_algebra(reference_text, candidate_text))
        findings.extend(self._check_stats_and_comparators(reference_text, candidate_text))
        findings.extend(self._check_discourse_and_quotes(reference_text, candidate_text))
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)

        hard = [f for f in findings if f.severity == "HARD_VIOLATION"]
        if hard:
            return SymbolicAuditResult(
                symbolic_status="HARD_VIOLATION",
                auto_fail=True,
                advisory_review=False,
                reason_code=hard[0].reason_code,
                findings=tuple(findings),
                latency_ms=elapsed_ms,
            )
        if findings:
            return SymbolicAuditResult(
                symbolic_status="ADVISORY_FLAG",
                auto_fail=False,
                advisory_review=True,
                reason_code=findings[0].reason_code,
                findings=tuple(findings),
                latency_ms=elapsed_ms,
            )
        return SymbolicAuditResult(
            symbolic_status="UNCOVERED",
            auto_fail=False,
            advisory_review=False,
            reason_code=None,
            findings=(),
            latency_ms=elapsed_ms,
        )
