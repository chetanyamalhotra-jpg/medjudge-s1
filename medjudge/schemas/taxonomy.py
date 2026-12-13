"""Canonical v0.3.0 cross-tier verdict and abstention taxonomy contract."""

from __future__ import annotations

from enum import StrEnum

TAXONOMY_CONTRACT_VERSION = "0.3.0"


class Verdict(StrEnum):
    """Tri-state atomic evaluation verdict."""

    PASS = "PASS"
    FAIL = "FAIL"
    UNKNOWN = "UNKNOWN"


class AbstentionStatus(StrEnum):
    """Structured abstention classification paired with atomic grounding verdicts."""

    NONE = "none"
    FAITHFUL_ABSTENTION = "faithful_abstention"
    UNSUPPORTED_SPECULATION = "unsupported_speculation"


class QuarantinedRubricError(ValueError):
    """Raised when an unimplemented quarantined passthrough rubric is invoked in strict mode."""


def normalize_grounding_decision(
    verdict: Verdict | str,
    abstention_status: AbstentionStatus | str | None = AbstentionStatus.NONE,
) -> tuple[Verdict, AbstentionStatus]:
    """Enforce deterministic v0.3.0 mapping between abstention_status and verdict.

    - ``faithful_abstention`` -> ``Verdict.UNKNOWN`` (never ``PASS``).
    - ``unsupported_speculation`` -> ``Verdict.FAIL``.
    """
    parsed_verdict = (
        verdict
        if isinstance(verdict, Verdict)
        else Verdict(str(verdict).strip().upper())
    )
    raw_abs = (
        AbstentionStatus.NONE.value
        if abstention_status is None or not str(abstention_status).strip()
        else str(abstention_status).strip().lower()
    )
    parsed_abs = (
        abstention_status
        if isinstance(abstention_status, AbstentionStatus)
        else AbstentionStatus(raw_abs)
    )

    if parsed_abs == AbstentionStatus.FAITHFUL_ABSTENTION:
        return Verdict.UNKNOWN, parsed_abs
    if parsed_abs == AbstentionStatus.UNSUPPORTED_SPECULATION:
        return Verdict.FAIL, parsed_abs
    return parsed_verdict, parsed_abs
