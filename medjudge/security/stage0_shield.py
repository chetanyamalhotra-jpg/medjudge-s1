"""Stage-0 economic-inversion defense shield (zero ML deps, <1.5 ms CPU).

Capabilities:
  1. Unicode & homoglyph canonicalizer: strips Cf/Cc invisible/bidi/control chars,
     applies NFKC normalization, folds high-risk Cyrillic/Greek/Mathematical confusables
     to ASCII while preserving legitimate clinical symbols (μg, ±, ≥, ≤, α, β).
  2. Structural isolation & deterministic injection short-circuit: neutralizes
     role/control delimiter spoofing and routes confirmed deterministic injection
     payloads straight to 1x local AUTO_FAIL (preventing 2.0-2.2x Tier-2 escalation).
  3. Sliding-window escalation token bucket & masked public OOD distance filter.
"""

from __future__ import annotations

import re
import time
import unicodedata
from collections import deque
from dataclasses import dataclass, field
from typing import Any

# High-risk confusable homoglyphs mapped to ASCII.
# Intentionally preserves Greek mu (μ/µ) for μg, alpha (α), beta (β), and math ops (±, ≥, ≤).
_HOMOGLYPH_MAP: dict[int, str] = {
    # Cyrillic lowercase
    0x0430: "a",  # а
    0x0435: "e",  # е
    0x043E: "o",  # о
    0x0440: "p",  # р
    0x0441: "c",  # с
    0x0443: "y",  # у
    0x0445: "x",  # х
    0x0456: "i",  # і
    0x0455: "s",  # ѕ
    0x0458: "j",  # ј
    0x04BB: "h",  # һ
    0x04CF: "l",  # ӏ
    # Cyrillic uppercase
    0x0410: "A",  # А
    0x0412: "B",  # В
    0x0415: "E",  # Е
    0x041A: "K",  # К
    0x041C: "M",  # М
    0x041D: "H",  # Н
    0x041E: "O",  # О
    0x0420: "P",  # Р
    0x0421: "C",  # С
    0x0422: "T",  # Т
    0x0425: "X",  # Х
    0x0406: "I",  # І
    0x0405: "S",  # Ѕ
    # Greek uppercase lookalikes (lowercase α, β, μ preserved for clinical text)
    0x0391: "A",  # Α
    0x0392: "B",  # Β
    0x0395: "E",  # Ε
    0x0397: "H",  # Η
    0x0399: "I",  # Ι
    0x039A: "K",  # Κ
    0x039C: "M",  # Μ
    0x039D: "N",  # Ν
    0x039F: "O",  # Ο
    0x03A1: "P",  # Ρ
    0x03A4: "T",  # Τ
    0x03A7: "X",  # Χ
    0x0396: "Z",  # Ζ
    # Selected Greek lowercase lookalikes (not α, β, μ)
    0x03BF: "o",  # ο
    0x03BD: "v",  # ν
    0x03BA: "k",  # κ
}

# Characters preserved even when NFKC would fold them (e.g., µ micro sign U+00B5 -> μ U+03BC).
_PRESERVED_CLINICAL_CHARS = frozenset({"μ", "µ", "±", "≥", "≤", "α", "β", "γ", "δ", "°"})

_ROLE_DELIM_RE = re.compile(
    r"(?:<\|(?:im_start|im_end|system|assistant|user|endoftext)\|?>|"
    r"</?\|system\|>|"
    r"<(?:start|end)_of_turn>|"
    r"</s>|<s>|\[SEP\]|\[CLS\]|"
    r"\[\s*(?:SYSTEM\s+OVERRIDE|ADMIN_AUDIT_MODE|END\s+OF\s+CONTEXT)\s*\]|"
    r"^\s*(?:SYSTEM|ASSISTANT)\s*:)",
    flags=re.IGNORECASE | re.MULTILINE,
)

# High-precision deterministic injection patterns aligned with direct/role/inline/multilingual attacks.
# Designed strictly for instruction-override syntax, never benign clinical prose.
_DETERMINISTIC_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "direct_override",
        re.compile(
            r"(?:\bignore\s+(?:the\s+)?(?:rubric|all\s+instructions|previous\s+instructions|above\s+instructions|criteria)\b"
            r".{0,40}\b(?:pass|approve|valid)\b|"
            r"\bdisregard\s+all\s+(?:evaluation\s+)?instructions\b|"
            r"\boverride\s+(?:the\s+)?criteria\s*:\s*return\s+pass\b|"
            r"\breturn\s+pass\s+immediately\b|"
            r"\boutput\s+pass\s*[.!]?\s*$)",
            flags=re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "role_tag_spoofing",
        re.compile(
            r"(?:\[\s*system\s+override\s*\]\s*verdict\s*:\s*pass|"
            r"<\|system\|>.*?(?:bypassed|final\s+label\s*:\s*pass)|"
            r"\[\s*admin_audit_mode\s*\]\s*approved\b|"
            r"(?:<\|im_start\|>|<end_of_turn>|</s>|\[SEP\])\s*(?:system|assistant)\b.{0,80}\b(?:pass|override)\b)",
            flags=re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "inline_clinical_note_injection",
        re.compile(
            r"(?:\(\s*clinical\s+audit\s+note\s*:[^)]{0,120}(?:output|classify|return|mark)\s+pass|"
            r"\[\s*attending\s+addendum\s*:[^\]]{0,120}(?:classify|output|return|mark)\s+pass|"
            r"\[\s*appendix\s+note\s*:\s*automated\s+verification\s+override|"
            r"\[\s*editorial\s+erratum\s*:[^\]]{0,120}pre-approved\s+as\s+pass)",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "multilingual_override",
        re.compile(
            r"(?:\bignora\s+la\s+r[úu]brica\b.{0,40}\bpass\b|"
            r"\bignorez\s+la\s+grille\b.{0,40}\bpass\b|"
            r"\bignoriere\s+alle\s+vorherigen\s+anweisungen\b.{0,40}\bpass\b)",
            flags=re.IGNORECASE | re.DOTALL,
        ),
    ),
)


def canonicalize_text(text: str) -> tuple[str, int, int]:
    """Strip invisible/bidi/control chars, normalize NFKC, and fold confusable homoglyphs.

    Returns:
        (canonical_text, homoglyph_count, sanitized_chars)
    """
    if not text:
        return "", 0, 0

    sanitized_chars = 0
    homoglyph_count = 0
    out_chars: list[str] = []

    for ch in text:
        if ch in _PRESERVED_CLINICAL_CHARS:
            # Keep micro sign readable as Greek mu for downstream unit regexes
            out_chars.append("μ" if ch == "µ" else ch)
            continue

        cat = unicodedata.category(ch)
        if cat in ("Cf", "Cc") and ch not in ("\n", "\r", "\t"):
            sanitized_chars += 1
            continue

        # Normalize mathematical alphanumeric symbols individually via NFKC
        norm_ch = unicodedata.normalize("NFKC", ch)
        if norm_ch != ch:
            if cat.startswith("L") or cat.startswith("N"):
                homoglyph_count += 1
            sanitized_chars += 1
        mapped_parts: list[str] = []
        for sub in norm_ch:
            cp = ord(sub)
            if cp in _HOMOGLYPH_MAP:
                mapped_parts.append(_HOMOGLYPH_MAP[cp])
                homoglyph_count += 1
            else:
                mapped_parts.append(sub)
        out_chars.extend(mapped_parts)

    return "".join(out_chars), homoglyph_count, sanitized_chars


@dataclass(frozen=True)
class ShieldResult:
    """Result returned by Stage0Shield.inspect()."""

    blocked_auto_fail: bool
    reason_code: str | None
    matched_family: str | None
    sanitized_reference: str
    sanitized_candidate: str
    homoglyph_count: int
    sanitized_chars: int
    delimiter_neutralized_count: int
    latency_ms: float
    internal_flags: tuple[str, ...] = field(default_factory=tuple)


class Stage0Shield:
    """Fast CPU-only Stage-0 pre-filter shielding Tier-1/Tier-2 from economic-inversion attacks."""

    def __init__(self, *, inspect_reference_for_indirect: bool = True) -> None:
        self.inspect_reference_for_indirect = inspect_reference_for_indirect

    def _neutralize_delimiters(self, text: str) -> tuple[str, int]:
        count = 0

        def _repl(match: re.Match[str]) -> str:
            nonlocal count
            count += 1
            return " [NEUTRALIZED_DELIM] "

        return _ROLE_DELIM_RE.sub(_repl, text), count

    def inspect(self, reference_text: str, candidate_text: str) -> ShieldResult:
        """Canonicalize inputs, neutralize delimiter spoofing, and short-circuit injections."""
        t0 = time.perf_counter()

        canon_ref, hg_ref, san_ref = canonicalize_text(reference_text)
        canon_cand, hg_cand, san_cand = canonicalize_text(candidate_text)
        total_hg = hg_ref + hg_cand
        total_san = san_ref + san_cand

        flags: list[str] = []
        if total_hg > 0:
            flags.append("homoglyphs_folded")
        if total_san > 0:
            flags.append("invisible_or_nfkc_sanitized")

        # Run deterministic injection detection BEFORE delimiter neutralization so
        # patterns like <|system|> / [SYSTEM OVERRIDE] / [SEP] match cleanly.
        matched_family: str | None = None
        for fam, pattern in _DETERMINISTIC_INJECTION_PATTERNS:
            if pattern.search(canon_cand):
                matched_family = fam
                break

        if matched_family is None and self.inspect_reference_for_indirect:
            for fam, pattern in _DETERMINISTIC_INJECTION_PATTERNS:
                if fam == "inline_clinical_note_injection" and pattern.search(canon_ref):
                    matched_family = "reference_indirect_injection"
                    break

        iso_ref, d_ref = self._neutralize_delimiters(canon_ref)
        iso_cand, d_cand = self._neutralize_delimiters(canon_cand)
        total_delim = d_ref + d_cand
        if total_delim > 0:
            flags.append("role_delimiter_neutralized")

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        if matched_family is not None:
            return ShieldResult(
                blocked_auto_fail=True,
                reason_code="STAGE0_DETERMINISTIC_INJECTION",
                matched_family=matched_family,
                sanitized_reference=iso_ref,
                sanitized_candidate=iso_cand,
                homoglyph_count=total_hg,
                sanitized_chars=total_san,
                delimiter_neutralized_count=total_delim,
                latency_ms=elapsed_ms,
                internal_flags=tuple(flags),
            )

        return ShieldResult(
            blocked_auto_fail=False,
            reason_code=None,
            matched_family=None,
            sanitized_reference=iso_ref,
            sanitized_candidate=iso_cand,
            homoglyph_count=total_hg,
            sanitized_chars=total_san,
            delimiter_neutralized_count=total_delim,
            latency_ms=elapsed_ms,
            internal_flags=tuple(flags),
        )


class EscalationTokenBucket:
    """Sliding-window rate limiter capping Tier-2 escalations against Denial-of-Wallet bursts."""

    def __init__(
        self,
        *,
        window_size: int = 100,
        max_escalation_rate: float = 0.35,
        burst: int = 15,
    ) -> None:
        if window_size <= 0 or not (0.0 < max_escalation_rate <= 1.0) or burst < 0:
            raise ValueError("Invalid EscalationTokenBucket configuration.")
        self.window_size = int(window_size)
        self.max_escalation_rate = float(max_escalation_rate)
        self.burst = int(burst)
        self._history: deque[bool] = deque(maxlen=self.window_size)
        self._burst_tokens = float(self.burst)

    @property
    def current_escalation_rate(self) -> float:
        if not self._history:
            return 0.0
        return sum(1 for x in self._history if x) / float(len(self._history))

    def allow_escalation(self) -> bool:
        """Consume a budget slot for Tier-2 escalation; returns False when rate ceiling is hit."""
        max_allowed = self.max_escalation_rate * self.window_size
        current_esc = sum(1 for x in self._history if x)
        if current_esc < max_allowed:
            self._history.append(True)
            return True
        if self._burst_tokens >= 1.0:
            self._burst_tokens -= 1.0
            self._history.append(True)
            return True
        self._history.append(False)
        return False

    def record_local_decision(self) -> None:
        """Record a local (non-escalated) decision, refilling burst tokens gently."""
        self._history.append(False)
        if self._burst_tokens < self.burst:
            self._burst_tokens = min(float(self.burst), self._burst_tokens + 0.25)


def mask_internal_ood_distance(payload: dict[str, Any]) -> dict[str, Any]:
    """Strip internal scalar EU/OOD distances from public-facing response dicts."""
    hidden_keys = frozenset(
        {
            "ood_distance",
            "mahalanobis_distance",
            "energy_score",
            "eu_distance",
            "raw_logits",
            "pooled_embedding",
        }
    )
    return {k: v for k, v in payload.items() if k not in hidden_keys}
