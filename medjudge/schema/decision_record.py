"""Immutable typed DecisionRecord and CertificationRecord schemas (v0.4.0)."""

from __future__ import annotations

import hashlib
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator

Verdict3Way = Literal["AUTO_PASS", "REVIEW", "AUTO_FAIL"]
SymbolicStatus = Literal["HARD_VIOLATION", "ADVISORY_FLAG", "VIOLATION", "UNCOVERED"]
CertState = Literal["CERTIFIED", "DESCRIPTIVE_FALLBACK", "REFUSED"]


def compute_code_hash(*parts: str) -> str:
    """Compute a deterministic short SHA-256 fingerprint over policy/source identifiers."""
    h = hashlib.sha256()
    for p in parts:
        h.update(p.encode("utf-8"))
        h.update(b"|")
    return h.hexdigest()[:16]


class DecisionRecord(BaseModel):
    """Immutable per-item routing decision record enforcing the 3-way asymmetric policy."""

    model_config = ConfigDict(frozen=True)

    verdict: Verdict3Way
    reason_code: str
    symbolic_status: SymbolicStatus
    stratum_id: str
    source_offsets: tuple[tuple[int, int], ...] = ()
    calibration_epoch: str
    policy_version: str = "v0.4.0"
    latency_ms: float
    # v0.6.0 backward-compatible optional fields
    temporal_status: str = "UNCOVERED"
    omission_flags: tuple[str, ...] = ()
    omission_surfacing_fraction: float | None = None
    currency_status: str | None = None

    @model_validator(mode="after")
    def _enforce_asymmetric_symbolic_contract(self) -> DecisionRecord:
        if self.symbolic_status in ("HARD_VIOLATION", "VIOLATION") and self.verdict != "AUTO_FAIL":
            raise ValueError(
                "Asymmetric contract violated: symbolic HARD_VIOLATION must emit AUTO_FAIL."
            )
        if self.symbolic_status == "ADVISORY_FLAG" and self.verdict == "AUTO_PASS":
            raise ValueError(
                "Asymmetric contract violated: symbolic ADVISORY_FLAG must never emit AUTO_PASS."
            )
        return self


class CertificationRecord(BaseModel):
    """Immutable calibration/certification ledger record.

    Enforces: no recall metric may be serialized without its measured prevalence.
    """

    model_config = ConfigDict(frozen=True)

    stratum: str
    method: str
    alpha: float
    delta: float
    n_cal: int
    n_fail_cal: int
    prevalence_measured: float | None = None
    recall_measured: float | None = None
    p_fire: float | None = None
    state: CertState
    min_n_required: int
    refusal_reason: str | None = None
    code_hash: str

    @model_validator(mode="after")
    def _enforce_prevalence_with_recall(self) -> CertificationRecord:
        if self.recall_measured is not None and self.prevalence_measured is None:
            raise ValueError(
                "CertificationRecord invariant violated: recall_measured requires prevalence_measured."
            )
        if self.state == "REFUSED" and not self.refusal_reason:
            raise ValueError("REFUSED CertificationRecord must specify refusal_reason.")
        return self
