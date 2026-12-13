"""Model-agnostic judge adapters for local ONNX, BYOK Tier 2, cascade, and dry-run audits."""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from collections.abc import Callable, Sequence
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field

from medjudge.rubrics.loader import load_default_rubrics
from medjudge.schemas.models import (
    AbstentionStatus,
    ClinicalArtifact,
    RubricCriterion,
    Verdict,
)
from medjudge.slicers.pinned_header import PinnedHeaderSlicer
from medjudge.tier2.client import Tier2Protocol, Tier2ResponseError
from medjudge.tier2.prompts import TIER2_PROMPT_VERSION


class AuditItem(BaseModel):
    """Canonical model-agnostic evaluation item for v0.3 audit suites."""

    item_id: str
    criterion_id: str = "s2_medhallu_grounding"
    reference_context: str = ""
    clinical_question: str = ""
    candidate_response: str = ""
    clinical_note: str = ""
    label: Verdict | None = None
    entity_id: str | None = None
    corpus: str = "unknown"
    source_tag: str = "default"
    metadata: dict[str, Any] = Field(default_factory=dict)


class AuditPrediction(BaseModel):
    """Structured prediction and routing telemetry returned by any JudgeAdapter."""

    item_id: str
    verdict: Verdict
    abstention_status: AbstentionStatus = AbstentionStatus.NONE
    route_state: Literal[
        "local_accepted",
        "escalated_confidence",
        "escalated_length",
        "tier2_direct",
        "dry_run_escalated",
    ] = "local_accepted"
    accepted_local: bool = True
    escalation_reason: str | None = None
    raw_logits: list[float] | None = None
    probabilities: dict[str, float] | None = None
    latency_ms: float = 0.0
    served_model: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_usd: float = 0.0
    json_valid: bool = True


class JudgeAdapter(Protocol):
    """Uniform synchronous batch interface implemented by all audit judge adapters."""

    name: str

    def fingerprint(self) -> str:
        ...

    def predict_batch(self, items: Sequence[AuditItem]) -> list[AuditPrediction]:
        ...


def _artifact_from_item(item: AuditItem) -> ClinicalArtifact:
    turns = (
        [{"role": "user", "content": item.clinical_question}]
        if item.clinical_question
        else []
    )
    return ClinicalArtifact(
        artifact_id=item.item_id,
        turns=turns,
        reference_context=item.reference_context,
        clinical_note=item.clinical_note,
        candidate_response=item.candidate_response,
    )


class LocalOnnxAdapter:
    """Tier 1 local CPU ONNX adapter with length guard and asymmetric thresholds."""

    def __init__(
        self,
        classifier: Any,
        *,
        name: str = "local_onnx_tier1",
        tau_pass: float = 0.977,
        tau_fail: float = 0.978,
        max_length: int = 1024,
        criterion: RubricCriterion | None = None,
    ) -> None:
        self.classifier = classifier
        self.name = name
        self.tau_pass = float(tau_pass)
        self.tau_fail = float(tau_fail)
        self.max_length = int(max_length)
        self.criterion = criterion or load_default_rubrics().get("s2_medhallu_grounding")
        self.slicer = PinnedHeaderSlicer()

    def fingerprint(self) -> str:
        model_path = getattr(self.classifier, "onnx_model_path", "custom_tier1")
        manifest = getattr(self.classifier, "manifest", None)
        temp = getattr(manifest, "temperature", 1.0)
        payload = json.dumps(
            {
                "name": self.name,
                "model_path": str(model_path),
                "tau_pass": self.tau_pass,
                "tau_fail": self.tau_fail,
                "max_length": self.max_length,
                "temperature": float(temp),
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def predict_batch(self, items: Sequence[AuditItem]) -> list[AuditPrediction]:
        preds: list[AuditPrediction] = []
        count_fn = getattr(self.classifier, "count_input_tokens", None)
        for item in items:
            art = _artifact_from_item(item)
            sliced = self.slicer.slice(self.criterion, art)
            t0 = time.perf_counter()
            tok_count = count_fn(self.criterion, art, sliced) if callable(count_fn) else None
            tok_ms = (time.perf_counter() - t0) * 1000.0

            if tok_count is not None and int(tok_count) > self.max_length:
                preds.append(
                    AuditPrediction(
                        item_id=item.item_id,
                        verdict=Verdict.UNKNOWN,
                        route_state="escalated_length",
                        accepted_local=False,
                        escalation_reason="context_exceeds_1024_tokens",
                        probabilities={"PASS": 0.0, "FAIL": 0.0, "UNKNOWN": 1.0},
                        latency_ms=round(tok_ms, 3),
                        served_model="local_onnx",
                    )
                )
                continue

            dec = self.classifier.predict(self.criterion, art, sliced)
            probs = dict(dec.probabilities)
            p_pass = float(probs.get("PASS", 0.0))
            p_fail = float(probs.get("FAIL", 0.0))
            acc_pass = p_pass >= self.tau_pass and p_fail < self.tau_fail
            acc_fail = p_fail >= self.tau_fail and p_pass < self.tau_pass
            accepted = acc_pass or acc_fail

            raw_logits: list[float] | None = None
            raw_fn = getattr(self.classifier, "predict_logits", None)
            if callable(raw_fn) and hasattr(self.classifier, "last_raw_logits"):
                raw_logits = list(self.classifier.last_raw_logits)

            preds.append(
                AuditPrediction(
                    item_id=item.item_id,
                    verdict=dec.verdict,
                    abstention_status=dec.abstention_status,
                    route_state="local_accepted" if accepted else "escalated_confidence",
                    accepted_local=accepted,
                    escalation_reason=None if accepted else "below_asymmetric_threshold",
                    raw_logits=raw_logits,
                    probabilities=probs,
                    latency_ms=round(tok_ms + float(dec.latency_ms), 3),
                    served_model="local_onnx",
                )
            )
        return preds


class Tier2Adapter:
    """Synchronous JudgeAdapter wrapper around any async Tier2Protocol BYOK client."""

    def __init__(
        self,
        client: Tier2Protocol,
        *,
        name: str = "tier2_byok",
        criterion: RubricCriterion | None = None,
        catch_parse_errors: bool = True,
        miss_usd_per_1m: float = 0.15,
        hit_usd_per_1m: float = 0.003,
        out_usd_per_1m: float = 0.60,
    ) -> None:
        self.client = client
        self.name = name
        self.criterion = criterion or load_default_rubrics().get("s2_medhallu_grounding")
        self.catch_parse_errors = catch_parse_errors
        self.miss_usd_per_1m = miss_usd_per_1m
        self.hit_usd_per_1m = hit_usd_per_1m
        self.out_usd_per_1m = out_usd_per_1m

    def fingerprint(self) -> str:
        cfg = getattr(self.client, "config", None)
        payload = json.dumps(
            {
                "name": self.name,
                "model": getattr(cfg, "model", "unknown"),
                "thinking_mode": getattr(cfg, "thinking_mode", None),
                "reasoning_effort": getattr(cfg, "reasoning_effort", None),
                "prompt_version": TIER2_PROMPT_VERSION,
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    async def _eval_one(self, item: AuditItem) -> AuditPrediction:
        art = _artifact_from_item(item)
        try:
            dec = await self.client.evaluate(self.criterion, art)
        except (Tier2ResponseError, ValueError, json.JSONDecodeError):
            if not self.catch_parse_errors:
                raise
            return AuditPrediction(
                item_id=item.item_id,
                verdict=Verdict.UNKNOWN,
                route_state="tier2_direct",
                accepted_local=False,
                json_valid=False,
            )

        telem = dec.tier2_telemetry or {}
        p_tok = int(telem.get("prompt_tokens") or 0)
        h_tok = int(telem.get("prompt_cache_hit_tokens") or 0)
        m_tok = int(telem.get("prompt_cache_miss_tokens") or max(0, p_tok - h_tok))
        c_tok = int(telem.get("completion_tokens") or 0)
        cost = (
            m_tok * self.miss_usd_per_1m
            + h_tok * self.hit_usd_per_1m
            + c_tok * self.out_usd_per_1m
        ) / 1_000_000.0
        return AuditPrediction(
            item_id=item.item_id,
            verdict=dec.verdict,
            abstention_status=dec.abstention_status,
            route_state="tier2_direct",
            accepted_local=False,
            probabilities=dict(dec.probabilities),
            latency_ms=round(float(dec.latency_ms), 3),
            served_model=str(telem.get("served_model") or getattr(getattr(self.client, "config", None), "model", "tier2")),
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            estimated_cost_usd=round(cost, 8),
            json_valid=True,
        )

    def predict_batch(self, items: Sequence[AuditItem]) -> list[AuditPrediction]:
        async def _run() -> list[AuditPrediction]:
            return [await self._eval_one(item) for item in items]

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise RuntimeError(
                "Tier2Adapter.predict_batch cannot run inside an active event loop; "
                "use await Tier2Adapter.predict_batch_async(...) instead."
            )
        return asyncio.run(_run())

    async def predict_batch_async(self, items: Sequence[AuditItem]) -> list[AuditPrediction]:
        return [await self._eval_one(item) for item in items]


class CascadeAdapter:
    """Tier 1 -> Tier 2 cascade adapter with first-class tier2=None dry-run tracking."""

    def __init__(
        self,
        tier1: JudgeAdapter,
        tier2: JudgeAdapter | None = None,
        *,
        name: str | None = None,
    ) -> None:
        self.tier1 = tier1
        self.tier2 = tier2
        self.name = name or (
            f"{tier1.name}_cascade_{tier2.name}" if tier2 else f"{tier1.name}_dry_run"
        )
        self.last_routing_counts: dict[str, int] = {
            "local_accepted": 0,
            "escalated_confidence": 0,
            "escalated_length": 0,
            "total_escalated": 0,
        }

    def fingerprint(self) -> str:
        t2_fp = self.tier2.fingerprint() if self.tier2 is not None else "dry_run_none"
        payload = f"{self.tier1.fingerprint()}|{t2_fp}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def predict_batch(self, items: Sequence[AuditItem]) -> list[AuditPrediction]:
        t1_preds = self.tier1.predict_batch(items)
        esc_indices = [i for i, p in enumerate(t1_preds) if not p.accepted_local]

        counts = {
            "local_accepted": len(items) - len(esc_indices),
            "escalated_confidence": sum(
                1 for i in esc_indices if t1_preds[i].route_state == "escalated_confidence"
            ),
            "escalated_length": sum(
                1 for i in esc_indices if t1_preds[i].route_state == "escalated_length"
            ),
            "total_escalated": len(esc_indices),
        }
        self.last_routing_counts = counts

        if not esc_indices:
            return t1_preds

        if self.tier2 is None:
            out = list(t1_preds)
            for idx in esc_indices:
                p = out[idx]
                out[idx] = p.model_copy(
                    update={
                        "verdict": Verdict.UNKNOWN,
                        "accepted_local": False,
                        "route_state": p.route_state
                        if p.route_state in ("escalated_confidence", "escalated_length")
                        else "dry_run_escalated",
                        "escalation_reason": p.escalation_reason or "dry_run_tier2_unconfigured",
                    }
                )
            return out

        esc_items = [items[i] for i in esc_indices]
        t2_preds = self.tier2.predict_batch(esc_items)
        out = list(t1_preds)
        for idx, t2_p in zip(esc_indices, t2_preds, strict=True):
            t1_p = out[idx]
            out[idx] = t2_p.model_copy(
                update={
                    "route_state": t1_p.route_state,
                    "accepted_local": False,
                    "escalation_reason": t1_p.escalation_reason,
                    "latency_ms": round(t1_p.latency_ms + t2_p.latency_ms, 3),
                }
            )
        return out


class CallableJudgeAdapter:
    """Lightweight adapter wrapping a deterministic Python callable for tests/custom judges."""

    def __init__(
        self,
        fn: Callable[[AuditItem], AuditPrediction],
        *,
        name: str = "callable_judge",
    ) -> None:
        self._fn = fn
        self.name = name

    def fingerprint(self) -> str:
        return hashlib.sha256(self.name.encode("utf-8")).hexdigest()[:16]

    def predict_batch(self, items: Sequence[AuditItem]) -> list[AuditPrediction]:
        return [self._fn(item) for item in items]
