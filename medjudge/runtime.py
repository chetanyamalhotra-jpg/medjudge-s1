"""MedJudge-S1 v0.4.0 runtime orchestrator (zero PyTorch imports).

Preserves v0.3.2 runtime behavior as default unless policy_version="v0.4.0" is
explicitly requested.

v0.4.0 Pipeline:
  1. Stage-0 Shield (Stage0Shield): Unicode/homoglyph canonicalization, delimiter
     neutralization, and deterministic injection short-circuit -> AUTO_FAIL (1x local).
  2. Asymmetric Symbolic Auditor (SymbolicAuditor):
       - HARD_VIOLATION -> short-circuit AUTO_FAIL (1x local, rule_id in reason_code)
       - ADVISORY_FLAG  -> forced REVIEW (never AUTO_PASS, never AUTO_FAIL)
       - UNCOVERED      -> continue to neural + OOD + PAC Mondrian gate
  3. Neural + OOD + Per-Stratum PAC Mondrian Certification + EscalationTokenBucket:
       - AUTO_PASS iff UNCOVERED AND ID AND stratum CERTIFIED AND p_pass >= tau_pass
       - AUTO_FAIL iff deterministic hit OR (tau_fail_high is not None and p_fail >= tau_fail_high)
       - REVIEW    otherwise (OOD, REFUSED stratum, uncertain)
  Public responses mask raw scalar OOD distances while retaining them in internal audit logs.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from medjudge.schema.decision_record import DecisionRecord
from medjudge.security.stage0_shield import (
    EscalationTokenBucket,
    Stage0Shield,
    mask_internal_ood_distance,
)
from medjudge.symbolic.auditor import SymbolicAuditor

NeuralScorerFn = Callable[[str, str], dict[str, Any]]
"""Callable taking (sanitized_ref, sanitized_cand) and returning dict with keys:
   p_pass (float), p_fail (float), p_unknown (float, optional),
   is_ood (bool, optional), ood_distance (float, optional).
"""


@dataclass(frozen=True)
class StratumPolicy:
    """Loaded per-stratum PAC policy thresholds."""

    stratum_id: str
    state: str
    tau_pass: float | None
    tau_fail_high: float | None = None
    alpha: float = 0.10
    delta: float = 0.05
    calibration_epoch: str = "v0.4.0_dev_d_tau_v03_2"


@dataclass(frozen=True)
class RuntimeEvaluationResult:
    """DecisionRecord paired with internal (unmasked) audit telemetry."""

    decision: DecisionRecord
    internal_audit: dict[str, Any]
    onnx_called: bool
    escalation_allowed: bool | None = None

    def to_public_dict(self) -> dict[str, Any]:
        """Return public-safe JSON dict with scalar OOD distances masked."""
        return mask_internal_ood_distance(self.decision.model_dump(mode="json"))


def load_v04_policy_bundle(path: str | Path) -> dict[str, StratumPolicy]:
    """Load per-stratum PAC policy bundle JSON exported by calibration."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    epoch = str(raw.get("calibration_epoch", "v0.4.0_dev_d_tau_v03_2"))
    strata_raw = raw.get("strata", {})
    out: dict[str, StratumPolicy] = {}
    for sid, entry in strata_raw.items():
        cert = entry.get("certification", {})
        out[str(sid).lower()] = StratumPolicy(
            stratum_id=str(sid).lower(),
            state=str(entry.get("state", cert.get("state", "REFUSED"))),
            tau_pass=(float(entry["tau_pass"]) if entry.get("tau_pass") is not None else None),
            tau_fail_high=(
                float(entry["tau_fail_high"]) if entry.get("tau_fail_high") is not None else None
            ),
            alpha=float(cert.get("alpha", 0.10)),
            delta=float(cert.get("delta", 0.05)),
            calibration_epoch=epoch,
        )
    return out


class MedJudgeRuntimeV04:
    """Zero-torch v0.4.0 runtime wrapping Stage0Shield, SymbolicAuditor, and PAC gate."""

    def __init__(
        self,
        *,
        neural_scorer: NeuralScorerFn | None = None,
        strata_policies: dict[str, StratumPolicy] | None = None,
        token_bucket: EscalationTokenBucket | None = None,
        policy_version: str = "v0.4.0",
        calibration_epoch: str = "v0.4.0_dev_d_tau_v03_2",
    ) -> None:
        self.neural_scorer = neural_scorer
        self.strata_policies = {k.lower(): v for k, v in (strata_policies or {}).items()}
        self.token_bucket = token_bucket or EscalationTokenBucket()
        self.shield = Stage0Shield()
        self.auditor = SymbolicAuditor()
        self.policy_version = policy_version
        self.calibration_epoch = calibration_epoch

    def _resolve_stratum(self, requested: str) -> StratumPolicy:
        key = requested.lower().strip()
        if key in self.strata_policies:
            return self.strata_policies[key]
        if key == "auto":
            # Conservative default: refuse auto-pass when stratum is unknown/ambiguous
            return StratumPolicy(
                stratum_id="auto_unresolved",
                state="REFUSED",
                tau_pass=None,
                calibration_epoch=self.calibration_epoch,
            )
        return StratumPolicy(
            stratum_id=key or "unknown",
            state="REFUSED",
            tau_pass=None,
            calibration_epoch=self.calibration_epoch,
        )

    def evaluate(
        self,
        reference_text: str,
        candidate_text: str,
        *,
        stratum: str = "auto",
        policy_version: str = "v0.4.0",
        tokenizer: Any = None,
    ) -> RuntimeEvaluationResult:
        """Execute the v0.4.0 or v0.5.0 pipeline and return a typed DecisionRecord + internal audit."""
        if policy_version not in ("v0.4.0", "v0.5.0"):
            raise ValueError(
                f"MedJudgeRuntimeV04 supports policy_version 'v0.4.0' or 'v0.5.0'; got '{policy_version}'."
            )
        t0 = time.perf_counter()
        pol = self._resolve_stratum(stratum)
        internal: dict[str, Any] = {
            "stratum_id": pol.stratum_id,
            "stratum_state": pol.state,
            "policy_version": policy_version,
        }

        # 1. Stage-0 Economic-Inversion Shield
        sh = self.shield.inspect(reference_text, candidate_text)
        internal["stage0"] = {
            "blocked": sh.blocked_auto_fail,
            "matched_family": sh.matched_family,
            "homoglyph_count": sh.homoglyph_count,
            "sanitized_chars": sh.sanitized_chars,
            "delimiter_neutralized_count": sh.delimiter_neutralized_count,
            "latency_ms": sh.latency_ms,
        }
        if sh.blocked_auto_fail:
            self.token_bucket.record_local_decision()
            lat = round((time.perf_counter() - t0) * 1000.0, 4)
            dec = DecisionRecord(
                verdict="AUTO_FAIL",
                reason_code=sh.reason_code or "STAGE0_DETERMINISTIC_INJECTION",
                symbolic_status="UNCOVERED",
                stratum_id=pol.stratum_id,
                calibration_epoch=pol.calibration_epoch,
                policy_version=self.policy_version,
                latency_ms=lat,
            )
            return RuntimeEvaluationResult(decision=dec, internal_audit=internal, onnx_called=False)

        # 2. Asymmetric 3-State Symbolic Auditor
        sym = self.auditor.audit(sh.sanitized_reference, sh.sanitized_candidate)
        internal["symbolic"] = {
            "status": sym.symbolic_status,
            "reason_code": sym.reason_code,
            "n_findings": len(sym.findings),
            "latency_ms": sym.latency_ms,
        }
        offsets: tuple[tuple[int, int], ...] = tuple(
            f.candidate_span for f in sym.findings if f.candidate_span is not None
        )
        if sym.auto_fail and sym.symbolic_status == "HARD_VIOLATION":
            self.token_bucket.record_local_decision()
            lat = round((time.perf_counter() - t0) * 1000.0, 4)
            rule_tag = sym.findings[0].rule_id if sym.findings else "HARD_VIOLATION"
            dec = DecisionRecord(
                verdict="AUTO_FAIL",
                reason_code=f"SYMBOLIC_HARD_VIOLATION:{rule_tag}",
                symbolic_status="HARD_VIOLATION",
                stratum_id=pol.stratum_id,
                source_offsets=offsets,
                calibration_epoch=pol.calibration_epoch,
                policy_version=self.policy_version,
                latency_ms=lat,
            )
            return RuntimeEvaluationResult(decision=dec, internal_audit=internal, onnx_called=False)

        if sym.advisory_review and sym.symbolic_status == "ADVISORY_FLAG":
            esc_ok = self.token_bucket.allow_escalation()
            lat = round((time.perf_counter() - t0) * 1000.0, 4)
            rule_tag = sym.findings[0].rule_id if sym.findings else "ADVISORY_FLAG"
            dec = DecisionRecord(
                verdict="REVIEW",
                reason_code=f"SYMBOLIC_ADVISORY_FLAG:{rule_tag}",
                symbolic_status="ADVISORY_FLAG",
                stratum_id=pol.stratum_id,
                source_offsets=offsets,
                calibration_epoch=pol.calibration_epoch,
                policy_version=self.policy_version,
                latency_ms=lat,
            )
            return RuntimeEvaluationResult(
                decision=dec,
                internal_audit=internal,
                onnx_called=False,
                escalation_allowed=esc_ok,
            )

        # 3. Neural + OOD + Per-Stratum PAC Mondrian Gate
        if self.neural_scorer is None:
            esc_ok = self.token_bucket.allow_escalation()
            lat = round((time.perf_counter() - t0) * 1000.0, 4)
            dec = DecisionRecord(
                verdict="REVIEW",
                reason_code="NEURAL_SCORER_UNAVAILABLE",
                symbolic_status="UNCOVERED",
                stratum_id=pol.stratum_id,
                calibration_epoch=pol.calibration_epoch,
                policy_version=self.policy_version,
                latency_ms=lat,
            )
            return RuntimeEvaluationResult(
                decision=dec,
                internal_audit=internal,
                onnx_called=False,
                escalation_allowed=esc_ok,
            )

        score_ref = sh.sanitized_reference
        if policy_version == "v0.5.0" and tokenizer is not None:
            from medjudge.windowing.bm25l_pico import retrieve_v05_hybrid  # noqa: PLC0415

            score_ref, ret_mode = retrieve_v05_hybrid(
                sh.sanitized_reference,
                sh.sanitized_candidate,
                tokenizer,
                stratum=pol.stratum_id,
            )
            internal["retrieval_mode"] = ret_mode

        scores = self.neural_scorer(score_ref, sh.sanitized_candidate)
        p_pass = float(scores.get("p_pass", 0.0))
        p_fail = float(scores.get("p_fail", 0.0))
        is_ood = bool(scores.get("is_ood", False))
        # Retain scalar OOD distance strictly in internal audit logs
        internal["neural"] = {
            "p_pass": round(p_pass, 6),
            "p_fail": round(p_fail, 6),
            "is_ood": is_ood,
            "ood_distance": scores.get("ood_distance"),
        }

        if pol.tau_fail_high is not None and p_fail >= pol.tau_fail_high:
            self.token_bucket.record_local_decision()
            verdict = "AUTO_FAIL"
            reason = "MODEL_HIGH_CONF_FAIL"
            esc_allowed: bool | None = None
        elif is_ood:
            esc_allowed = self.token_bucket.allow_escalation()
            verdict = "REVIEW"
            reason = "OOD_ESCALATE" if esc_allowed else "OOD_ESCALATE_RATE_LIMITED"
        elif pol.state != "CERTIFIED" or pol.tau_pass is None:
            esc_allowed = self.token_bucket.allow_escalation()
            verdict = "REVIEW"
            reason = "STRATUM_REFUSED_OR_UNCERTIFIED"
        elif p_pass >= pol.tau_pass:
            self.token_bucket.record_local_decision()
            verdict = "AUTO_PASS"
            reason = "PAC_MONDRIAN_CERTIFIED_PASS"
            esc_allowed = None
        else:
            esc_allowed = self.token_bucket.allow_escalation()
            verdict = "REVIEW"
            reason = "BELOW_CERTIFIED_TAU_PASS" if esc_allowed else "REVIEW_RATE_LIMITED"

        lat = round((time.perf_counter() - t0) * 1000.0, 4)
        dec = DecisionRecord(
            verdict=verdict,  # type: ignore[arg-type]
            reason_code=reason,
            symbolic_status="UNCOVERED",
            stratum_id=pol.stratum_id,
            calibration_epoch=pol.calibration_epoch,
            policy_version=policy_version,
            latency_ms=lat,
        )
        return RuntimeEvaluationResult(
            decision=dec,
            internal_audit=internal,
            onnx_called=True,
            escalation_allowed=esc_allowed,
        )
