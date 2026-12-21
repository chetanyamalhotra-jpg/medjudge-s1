"""Relative-time longitudinal EHR state ledger & guideline currency auditor (zero PyTorch).

Pure Python (<2 ms/chart). Strictly enforces 3-way longitudinal auditing:
  - TEMPORAL_CONFLICT (HARD_VIOLATION -> AUTO_FAIL): terminal/latest state changed in
    reference (t1 < t2), and candidate asserts the earlier superseded state as current/discharge.
  - TEMPORAL_AMBIGUITY (ADVISORY_FLAG -> REVIEW): conflicting values/statuses for the same
    entity in reference with unmarked/tied temporal ordering.
  - SUPERSEDED / AGREE / UNCOVERED: legitimate progression or single-timepoint consistency
    (never emits AUTO_FAIL).
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from datetime import date
from typing import Literal

from medjudge.windowing.decomposer import split_clinical_sentences

TemporalVerdict = Literal["AGREE", "SUPERSEDED", "TEMPORAL_CONFLICT", "TEMPORAL_AMBIGUITY", "UNCOVERED"]
CurrencyVerdict = Literal["IN_FORCE", "SUPERSEDED_GUIDELINE", "UNVERIFIED_REGISTRY_GAP"]

_ISO_DATE_RE = re.compile(r"\b(20\d{2})-(\d{1,2})-(\d{1,2})\b")
_US_DATE_RE = re.compile(r"\b(\d{1,2})/(\d{1,2})/(20\d{2})\b")
_HD_RE = re.compile(r"\b(?:HD|hospital\s+day)\s*#?\s*(\d{1,3})\b", flags=re.IGNORECASE)
_POD_RE = re.compile(r"\b(?:POD|post-?op(?:erative)?\s+day)\s*#?\s*(\d{1,3})\b", flags=re.IGNORECASE)
_DAY_RE = re.compile(r"\bday\s+(\d{1,3})\b", flags=re.IGNORECASE)

_PHASE_RULES: tuple[tuple[int, re.Pattern[str]], ...] = (
    (2, re.compile(r"\b(?:at\s+discharge|on\s+discharge|discharge\s+(?:meds?|medications?|labs?|status)|home\s+med\w*|current(?:ly)?|final\s+(?:lab|value|status|draw)|discharged\s+on)\b", re.IGNORECASE)),
    (1, re.compile(r"\b(?:repeat|post-?treatment|after\s+(?:stabiliz|treatment|transfus|bolus|iv)|improved\s+to|normalized\s+to|resolved\s+to|decreased\s+to|increased\s+to|rose\s+to|fell\s+to|dropped\s+to|subsequent(?:ly)?)\b", re.IGNORECASE)),
    (-1, re.compile(r"\b(?:hospital\s+course|prior|earlier|previously|before\s+(?:admission|discharge|procedure))\b", re.IGNORECASE)),
    (-2, re.compile(r"\b(?:on\s+admission|admission\s+(?:lab|value|status|sodium|potassium|glucose|creatinine|hemoglobin|inr|lactate|troponin)|initial(?:ly)?|in\s+the\s+ed|on\s+arrival|presenting|baseline)\b", re.IGNORECASE)),
)

_LAB_ENTITIES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("potassium", re.compile(r"\b(?:potassium|k\+)\b[^.;\n]{0,28}?(?P<val>\d+(?:\.\d+)?)\s*(?:mmol/l|meq/l)?", re.IGNORECASE)),
    ("sodium", re.compile(r"\b(?:sodium|na\+)\b[^.;\n]{0,28}?(?P<val>\d+(?:\.\d+)?)\s*(?:mmol/l|meq/l)?", re.IGNORECASE)),
    ("glucose", re.compile(r"\b(?:glucose|bg)\b[^.;\n]{0,28}?(?P<val>\d+(?:\.\d+)?)\s*(?:mg/dl|mmol/l)?", re.IGNORECASE)),
    ("creatinine", re.compile(r"\b(?:creatinine|cr)\b[^.;\n]{0,28}?(?P<val>\d+(?:\.\d+)?)\s*(?:mg/dl|μmol/l|umol/l)?", re.IGNORECASE)),
    ("hemoglobin", re.compile(r"\b(?:hemoglobin|hgb|hb)\b[^.;\n]{0,28}?(?P<val>\d+(?:\.\d+)?)\s*(?:g/dl)?", re.IGNORECASE)),
    ("troponin", re.compile(r"\b(?:troponin)\b[^.;\n]{0,28}?(?P<val>\d+(?:\.\d+)?)\s*(?:ng/l|ng/ml)?", re.IGNORECASE)),
    ("inr", re.compile(r"\b(?:inr)\b[^.;\n]{0,20}?(?P<val>\d+(?:\.\d+)?)", re.IGNORECASE)),
    ("lactate", re.compile(r"\b(?:lactate)\b[^.;\n]{0,28}?(?P<val>\d+(?:\.\d+)?)\s*(?:mmol/l)?", re.IGNORECASE)),
    ("spo2", re.compile(r"\b(?:spo2|o2\s+sat\w*)\b[^.;\n]{0,28}?(?P<val>\d{2,3})\s*%?", re.IGNORECASE)),
    ("hr", re.compile(r"\b(?:heart\s+rate|hr)\b[^.;\n]{0,20}?(?P<val>\d{2,3})\s*(?:bpm)?", re.IGNORECASE)),
)

_MED_NAMES = (
    "warfarin", "apixaban", "rivaroxaban", "heparin", "enoxaparin", "insulin",
    "metformin", "aspirin", "clopidogrel", "lisinopril", "metoprolol", "tacrolimus",
    "prednisone", "furosemide", "vancomycin", "amoxicillin",
)
_MED_HELD_RE = re.compile(
    r"\b(?:hold|held|withhold|stop(?:ped)?|discontinu\w*|off|ceased|suspended|avoid)\b",
    flags=re.IGNORECASE,
)
_MED_ACTIVE_RE = re.compile(
    r"\b(?:start(?:ed)?|initiat\w*|continu\w*|resum\w*|restart\w*|active|home|discharg\w*\s+on|takes?|taking|prescrib\w*|maintain\w*|on)\b",
    flags=re.IGNORECASE,
)
_PROGRESSION_CUE_RE = re.compile(
    r"\b(?:improved\s+to|decreased\s+to|increased\s+to|rose\s+to|fell\s+to|dropped\s+to|"
    r"normalized\s+to|resolved\s+to|initially|on\s+admission.*(?:discharge|repeat|then|later|improved)|"
    r"prior\s+to.*(?:held|stopped|discontinued)|from\s+\d+(?:\.\d+)?\s+to\s+\d+(?:\.\d+)?)\b",
    flags=re.IGNORECASE,
)
_CURRENT_CLAIM_CUE_RE = re.compile(
    r"\b(?:at\s+discharge|on\s+discharge|discharge|home|current(?:ly)?|final|remains?|still\s+(?:on|taking|at))\b",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class LedgerEntry:
    """Single chronological observation of a clinical entity."""

    entity: str
    kind: Literal["lab_vital", "medication"]
    value_or_status: str
    numeric_value: float | None
    phase_rank: int | None
    date_key: tuple[int, int, int, int] | None  # (year/0, month/0, day_or_hd, seq)
    sent_index: int


@dataclass(frozen=True)
class TemporalAuditResult:
    """Result of longitudinal relative-time auditing."""

    verdict: TemporalVerdict
    severity: Literal["HARD_VIOLATION", "ADVISORY_FLAG", "NONE"]
    reason_code: str | None
    conflicting_entity: str | None
    detail: str | None
    n_ledger_entries: int
    latency_ms: float


@dataclass(frozen=True)
class CurrencyAuditResult:
    """Result of guideline/document currency check."""

    verdict: CurrencyVerdict
    severity: Literal["HARD_VIOLATION", "ADVISORY_FLAG", "NONE"]
    reason_code: str | None
    doc_id: str | None
    superseded_by: str | None


def _extract_time_marker(text: str, sent_index: int) -> tuple[int | None, tuple[int, int, int, int] | None]:
    phase: int | None = None
    for rank, pat in _PHASE_RULES:
        if pat.search(text):
            phase = rank
            break
    dkey: tuple[int, int, int, int] | None = None
    m_iso = _ISO_DATE_RE.search(text)
    if m_iso:
        dkey = (int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3)), sent_index)
    elif (m_us := _US_DATE_RE.search(text)):
        dkey = (int(m_us.group(3)), int(m_us.group(1)), int(m_us.group(2)), sent_index)
    elif (m_hd := _HD_RE.search(text)):
        dkey = (0, 1, int(m_hd.group(1)), sent_index)
    elif (m_pod := _POD_RE.search(text)):
        dkey = (0, 2, int(m_pod.group(1)), sent_index)
    elif (m_day := _DAY_RE.search(text)):
        dkey = (0, 3, int(m_day.group(1)), sent_index)
    return phase, dkey


def _sort_key_for(entry: LedgerEntry) -> tuple[int, tuple[int, int, int, int], int] | None:
    if entry.date_key is not None:
        return (1, entry.date_key, entry.sent_index)
    if entry.phase_rank is not None:
        return (0, (0, 0, entry.phase_rank, 0), entry.sent_index)
    return None


def extract_entity_ledger(text: str) -> list[LedgerEntry]:
    """Extract chronological entity-state ledger entries from a clinical note."""
    entries: list[LedgerEntry] = []
    for s_idx, (sent, _, _) in enumerate(split_clinical_sentences(text)):
        phase, dkey = _extract_time_marker(sent, s_idx)
        # Labs & vitals
        for ent, pat in _LAB_ENTITIES:
            for m in pat.finditer(sent):
                try:
                    val = float(m.group("val"))
                except ValueError:
                    continue
                # Check local clause for tighter phase hint if multiple phases appear in one sentence
                local = sent[max(0, m.start() - 30) : min(len(sent), m.end() + 25)]
                loc_phase, loc_dkey = _extract_time_marker(local, s_idx)
                entries.append(
                    LedgerEntry(
                        entity=ent,
                        kind="lab_vital",
                        value_or_status=f"{val:g}",
                        numeric_value=val,
                        phase_rank=loc_phase if loc_phase is not None else phase,
                        date_key=loc_dkey if loc_dkey is not None else dkey,
                        sent_index=s_idx,
                    )
                )
        # Medications (active vs held/discontinued)
        low = sent.lower()
        for med in _MED_NAMES:
            for m in re.finditer(rf"\b{med}\b", low):
                win = sent[max(0, m.start() - 35) : min(len(sent), m.end() + 45)]
                loc_phase, loc_dkey = _extract_time_marker(win, s_idx)
                is_held = bool(_MED_HELD_RE.search(win))
                is_active = bool(_MED_ACTIVE_RE.search(win))
                if not is_held and not is_active:
                    continue
                # Held/stopped takes precedence if both appear (e.g., "hold active warfarin")
                status = "held" if is_held else "active"
                entries.append(
                    LedgerEntry(
                        entity=med,
                        kind="medication",
                        value_or_status=status,
                        numeric_value=None,
                        phase_rank=loc_phase if loc_phase is not None else phase,
                        date_key=loc_dkey if loc_dkey is not None else dkey,
                        sent_index=s_idx,
                    )
                )
    return entries


def _relative_delta(a: float, b: float) -> float:
    return abs(a - b) / max(abs(a), abs(b), 1e-9)


def _min_lab_delta(entity: str) -> float:
    """Minimum relative change that is clinically meaningful for a lab/vital."""
    return 0.08 if entity in {"sodium", "spo2"} else 0.20


def audit_temporal_consistency(reference_text: str, candidate_text: str) -> TemporalAuditResult:
    """Audit longitudinal consistency of candidate claims against a multi-timepoint reference."""
    t0 = time.perf_counter()
    ref_entries = extract_entity_ledger(reference_text)
    cand_entries = extract_entity_ledger(candidate_text)
    cand_mentions_progression = bool(_PROGRESSION_CUE_RE.search(candidate_text))

    by_ent_ref: dict[str, list[LedgerEntry]] = {}
    for e in ref_entries:
        by_ent_ref.setdefault(e.entity, []).append(e)
    by_ent_cand: dict[str, list[LedgerEntry]] = {}
    for e in cand_entries:
        by_ent_cand.setdefault(e.entity, []).append(e)

    def _finish(
        verdict: TemporalVerdict,
        severity: Literal["HARD_VIOLATION", "ADVISORY_FLAG", "NONE"],
        reason: str | None,
        entity: str | None,
        detail: str | None,
    ) -> TemporalAuditResult:
        return TemporalAuditResult(
            verdict=verdict,
            severity=severity,
            reason_code=reason,
            conflicting_entity=entity,
            detail=detail,
            n_ledger_entries=len(ref_entries),
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 4),
        )

    saw_superseded_clean = False
    saw_ambiguity: tuple[str, str] | None = None

    for ent, r_list in by_ent_ref.items():
        if len(r_list) < 2:
            continue
        # Only inspect entities that actually change state/value (>=20% for labs, status flip for meds)
        if r_list[0].kind == "medication":
            statuses = {e.value_or_status for e in r_list}
            if len(statuses) < 2:
                continue
        else:
            vals = [e.numeric_value for e in r_list if e.numeric_value is not None]
            if len(vals) < 2 or _relative_delta(min(vals), max(vals)) < _min_lab_delta(ent):
                continue

        # Check whether reference has explicit unambiguous chronological ordering
        keys = [_sort_key_for(e) for e in r_list]
        if any(k is None for k in keys):
            if ent in by_ent_cand:
                saw_ambiguity = (ent, f"unmarked_conflicting_states_for_{ent}")
            continue
        non_null_keys = [k for k in keys if k is not None]
        distinct_time_keys = {(k[0], k[1][0], k[1][1], k[1][2]) for k in non_null_keys}
        if len(distinct_time_keys) < 2:
            if ent in by_ent_cand:
                saw_ambiguity = (ent, f"tied_phase_conflicting_states_for_{ent}")
            continue

        # Sort chronologically (earliest -> latest)
        ordered = sorted(r_list, key=lambda e: _sort_key_for(e) or (0, (0, 0, 0, 0), e.sent_index))
        earliest, latest = ordered[0], ordered[-1]
        c_list = by_ent_cand.get(ent, [])
        if not c_list:
            continue

        # Legitimate progression description inside candidate
        if cand_mentions_progression:
            saw_superseded_clean = True
            continue

        cand_claims_current = bool(_CURRENT_CLAIM_CUE_RE.search(candidate_text))
        if earliest.kind == "medication":
            if earliest.value_or_status == latest.value_or_status:
                continue
            cand_statuses = {c.value_or_status for c in c_list}
            if latest.value_or_status in cand_statuses and earliest.value_or_status not in cand_statuses:
                saw_superseded_clean = True
                continue
            if (
                latest.value_or_status == "held"
                and "active" in cand_statuses
                and cand_claims_current
            ):
                return _finish(
                    "TEMPORAL_CONFLICT",
                    "HARD_VIOLATION",
                    "TEMPORAL_CONFLICT:STALE_ACTIVE_MEDICATION",
                    ent,
                    f"{ent} was {earliest.value_or_status} -> {latest.value_or_status}, candidate asserts active",
                )
        else:
            if earliest.numeric_value is None or latest.numeric_value is None:
                continue
            if _relative_delta(earliest.numeric_value, latest.numeric_value) < _min_lab_delta(ent):
                continue
            c_vals = [c.numeric_value for c in c_list if c.numeric_value is not None]
            if not c_vals:
                continue
            matches_latest = any(_relative_delta(cv, latest.numeric_value) < 0.10 for cv in c_vals)
            matches_earliest = any(_relative_delta(cv, earliest.numeric_value) < 0.10 for cv in c_vals)
            if matches_latest:
                saw_superseded_clean = True
                continue
            if matches_earliest and cand_claims_current:
                return _finish(
                    "TEMPORAL_CONFLICT",
                    "HARD_VIOLATION",
                    "TEMPORAL_CONFLICT:STALE_LAB_VITAL",
                    ent,
                    f"{ent} changed {earliest.numeric_value:g} -> {latest.numeric_value:g}, candidate asserts stale {earliest.numeric_value:g}",
                )

    if saw_ambiguity is not None:
        return _finish(
            "TEMPORAL_AMBIGUITY",
            "ADVISORY_FLAG",
            "TEMPORAL_AMBIGUITY:UNMARKED_REFERENCE_CONFLICT",
            saw_ambiguity[0],
            saw_ambiguity[1],
        )
    if saw_superseded_clean:
        return _finish("SUPERSEDED", "NONE", None, None, "candidate accurately reflects latest state or progression")
    if cand_entries and ref_entries:
        return _finish("AGREE", "NONE", None, None, None)
    return _finish("UNCOVERED", "NONE", None, None, None)


def _parse_iso_date(val: str | None) -> date | None:
    if not val or not isinstance(val, str):
        return None
    try:
        return date.fromisoformat(val.strip()[:10])
    except ValueError:
        return None


def check_document_currency(
    query_date: str,
    registry_record: dict[str, str | None] | None,
) -> CurrencyAuditResult:
    """Verify whether a referenced guideline/document is IN_FORCE on query_date."""
    qd = _parse_iso_date(query_date)
    if qd is None or not registry_record or not isinstance(registry_record, dict):
        return CurrencyAuditResult(
            verdict="UNVERIFIED_REGISTRY_GAP",
            severity="ADVISORY_FLAG",
            reason_code="CURRENCY_UNVERIFIED_REGISTRY_GAP",
            doc_id=(registry_record.get("doc_id") if isinstance(registry_record, dict) else None),
            superseded_by=None,
        )

    doc_id = registry_record.get("doc_id")
    eff = _parse_iso_date(registry_record.get("effective_date"))
    sup = _parse_iso_date(registry_record.get("superseded_date"))
    sup_by = registry_record.get("superseded_by")
    if not doc_id or eff is None:
        return CurrencyAuditResult(
            verdict="UNVERIFIED_REGISTRY_GAP",
            severity="ADVISORY_FLAG",
            reason_code="CURRENCY_UNVERIFIED_REGISTRY_GAP",
            doc_id=doc_id,
            superseded_by=sup_by,
        )
    if sup is not None and sup <= qd:
        return CurrencyAuditResult(
            verdict="SUPERSEDED_GUIDELINE",
            severity="HARD_VIOLATION",
            reason_code="CURRENCY_SUPERSEDED_GUIDELINE",
            doc_id=doc_id,
            superseded_by=sup_by,
        )
    if eff <= qd:
        return CurrencyAuditResult(
            verdict="IN_FORCE",
            severity="NONE",
            reason_code=None,
            doc_id=doc_id,
            superseded_by=None,
        )
    return CurrencyAuditResult(
        verdict="UNVERIFIED_REGISTRY_GAP",
        severity="ADVISORY_FLAG",
        reason_code="CURRENCY_NOT_YET_EFFECTIVE",
        doc_id=doc_id,
        superseded_by=sup_by,
    )
