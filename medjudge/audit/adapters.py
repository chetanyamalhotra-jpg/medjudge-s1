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
    raw_verdict: Verdict | None = None
    routed_verdict: Literal["auto_PASS", "auto_FAIL", "ESCALATE", "PASS", "FAIL", "UNKNOWN"] | None = None
    abstention_status: AbstentionStatus = AbstentionStatus.NONE
    route_state: Literal[
        "local_accepted",
        "escalated_confidence",
        "escalated_length",
        "escalated_ood",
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
    prompt_cache_hit_tokens: int = 0
    prompt_cache_miss_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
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
        tau_pass: float | None = 0.977,
        tau_fail: float | None = 0.978,
        max_length: int = 1024,
        criterion: RubricCriterion | None = None,
        ood_gate: Any = None,
    ) -> None:
        self.classifier = classifier
        self.name = name
        self.tau_pass = float(tau_pass) if tau_pass is not None else None
        self.tau_fail = float(tau_fail) if tau_fail is not None else None
        self.max_length = int(max_length)
        self.criterion = criterion or load_default_rubrics().get("s2_medhallu_grounding")
        self.slicer = PinnedHeaderSlicer()
        self.ood_gate = ood_gate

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
                        raw_verdict=None,
                        routed_verdict="ESCALATE",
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

            raw_logits: list[float] | None = None
            raw_fn = getattr(self.classifier, "predict_logits", None)
            if callable(raw_fn) and hasattr(self.classifier, "last_raw_logits"):
                raw_logits = list(self.classifier.last_raw_logits)

            is_ood = False
            if self.ood_gate is not None and raw_logits is not None:
                is_ood, _ = self.ood_gate.is_ood(raw_logits)

            if is_ood:
                route_state: Literal[
                    "local_accepted",
                    "escalated_confidence",
                    "escalated_length",
                    "escalated_ood",
                    "tier2_direct",
                    "dry_run_escalated",
                ] = "escalated_ood"
                accepted = False
                esc_reason: str | None = "ood_energy_gate"
            else:
                acc_pass = (
                    self.tau_pass is not None
                    and p_pass >= self.tau_pass
                    and (self.tau_fail is None or p_fail < self.tau_fail)
                )
                acc_fail = (
                    self.tau_fail is not None
                    and p_fail >= self.tau_fail
                    and (self.tau_pass is None or p_pass < self.tau_pass)
                )
                accepted = acc_pass or acc_fail
                route_state = "local_accepted" if accepted else "escalated_confidence"
                esc_reason = None if accepted else "below_asymmetric_threshold"

            routed_v: Literal["auto_PASS", "auto_FAIL", "ESCALATE"]
            if accepted and dec.verdict == Verdict.PASS:
                routed_v = "auto_PASS"
            elif accepted and dec.verdict == Verdict.FAIL:
                routed_v = "auto_FAIL"
            else:
                routed_v = "ESCALATE"

            preds.append(
                AuditPrediction(
                    item_id=item.item_id,
                    verdict=dec.verdict,
                    raw_verdict=dec.verdict,
                    routed_verdict=routed_v,
                    abstention_status=dec.abstention_status,
                    route_state=route_state,
                    accepted_local=accepted,
                    escalation_reason=esc_reason,
                    raw_logits=raw_logits,
                    probabilities=probs,
                    latency_ms=round(tok_ms + float(dec.latency_ms), 3),
                    served_model="local_onnx",
                )
            )
        return preds


class WindowedOnnxAdapter:
    """Atomic-claim + <= 256-token windowed batched ONNX adapter."""

    def __init__(
        self,
        classifier: Any,
        *,
        name: str = "windowed_onnx_tier1",
        top_k: int = 3,
        max_pair_tokens: int = 256,
        max_claims: int = 6,
        batch_size: int = 8,
        tau_pass: float | None = 0.977,
        tau_fail: float | None = 0.978,
        vector_calibrator: Any = None,
        ood_gate: Any = None,
    ) -> None:
        self.classifier = classifier
        self.name = name
        self.top_k = int(top_k)
        self.max_pair_tokens = int(max_pair_tokens)
        self.max_claims = int(max_claims)
        self.batch_size = max(1, int(batch_size))
        self.tau_pass = float(tau_pass) if tau_pass is not None else None
        self.tau_fail = float(tau_fail) if tau_fail is not None else None
        self.vector_calibrator = vector_calibrator
        self.ood_gate = ood_gate

    def fingerprint(self) -> str:
        model_path = getattr(self.classifier, "onnx_model_path", "custom_tier1")
        manifest = getattr(self.classifier, "manifest", None)
        temp = getattr(manifest, "temperature", 1.0)
        payload = json.dumps(
            {
                "name": self.name,
                "model_path": str(model_path),
                "top_k": self.top_k,
                "max_pair_tokens": self.max_pair_tokens,
                "max_claims": self.max_claims,
                "tau_pass": self.tau_pass,
                "tau_fail": self.tau_fail,
                "temperature": float(temp),
                "has_vector_cal": self.vector_calibrator is not None,
                "has_ood_gate": self.ood_gate is not None,
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def predict_batch(self, items: Sequence[AuditItem]) -> list[AuditPrediction]:
        import numpy as np  # noqa: PLC0415

        from medjudge.tier1.calibration import apply_temperature  # noqa: PLC0415
        from medjudge.windowing.aggregator import (  # noqa: PLC0415
            ClaimPrediction,
            aggregate_claim_predictions,
        )
        from medjudge.windowing.decomposer import decompose_clinical_claims  # noqa: PLC0415
        from medjudge.windowing.retriever import retrieve_evidence_window  # noqa: PLC0415

        if not items:
            return []

        tok = self.classifier.tokenizer
        temp = float(getattr(getattr(self.classifier, "manifest", None), "temperature", 1.0))

        # 1. Decompose + retrieve <= max_pair_tokens windows for all items
        t_prep0 = time.perf_counter()
        item_claims: list[list[tuple[Any, Any]]] = []
        all_pairs: list[tuple[str, str]] = []
        for item in items:
            cand = item.candidate_response or item.clinical_note
            claims = decompose_clinical_claims(cand, max_claims=self.max_claims)
            if not claims:
                item_claims.append([])
                continue
            pairs_for_item: list[tuple[Any, Any]] = []
            for claim in claims:
                win = retrieve_evidence_window(
                    item.reference_context,
                    claim.text,
                    tok,
                    top_k=self.top_k,
                    max_pair_tokens=self.max_pair_tokens,
                    claim_id=claim.claim_id,
                )
                pairs_for_item.append((claim, win))
                all_pairs.append((win.window_text, claim.text))
            item_claims.append(pairs_for_item)
        prep_ms = (time.perf_counter() - t_prep0) * 1000.0

        # 2. Chunked batched forward pass across all claims (bounds CPU/GPU memory)
        t_inf0 = time.perf_counter()
        dual_fn = getattr(self.classifier, "predict_logits_and_embeddings_batch", None)
        embs_mat: np.ndarray | None = None
        if all_pairs:
            logits_chunks: list[np.ndarray] = []
            embs_chunks: list[np.ndarray] = []
            for start in range(0, len(all_pairs), self.batch_size):
                chunk = all_pairs[start : start + self.batch_size]
                if callable(dual_fn):
                    lg_c, emb_c = dual_fn(chunk, max_length=self.max_pair_tokens)
                else:
                    lg_c = self.classifier.predict_logits_batch(
                        chunk, max_length=self.max_pair_tokens
                    )
                    emb_c = None
                logits_chunks.append(lg_c)
                if emb_c is not None:
                    embs_chunks.append(emb_c)
            logits_mat = np.vstack(logits_chunks)
            embs_mat = np.vstack(embs_chunks) if len(embs_chunks) == len(logits_chunks) else None
        else:
            logits_mat = np.zeros((0, 3), dtype=np.float64)
        inf_ms = (time.perf_counter() - t_inf0) * 1000.0
        per_item_ms = (prep_ms + inf_ms) / max(1, len(items))

        # 3. Calibrate, aggregate, and apply OOD + asymmetric gates
        out: list[AuditPrediction] = []
        cursor = 0
        for item, pairs_for_item in zip(items, item_claims, strict=True):
            if not pairs_for_item:
                out.append(
                    AuditPrediction(
                        item_id=item.item_id,
                        verdict=Verdict.UNKNOWN,
                        raw_verdict=Verdict.UNKNOWN,
                        routed_verdict="ESCALATE",
                        route_state="escalated_confidence",
                        accepted_local=False,
                        escalation_reason="empty_candidate_claims",
                        probabilities={"PASS": 0.0, "FAIL": 0.0, "UNKNOWN": 1.0},
                        latency_ms=round(per_item_ms, 3),
                        served_model="local_onnx_windowed",
                    )
                )
                continue

            claim_preds: list[ClaimPrediction] = []
            claim_embs: list[np.ndarray] = []
            for claim, win in pairs_for_item:
                raw_1d = np.asarray(logits_mat[cursor], dtype=np.float64)
                if embs_mat is not None:
                    claim_embs.append(np.asarray(embs_mat[cursor], dtype=np.float64))
                cursor += 1
                if self.vector_calibrator is not None:
                    probs_1d = self.vector_calibrator.predict_proba(raw_1d)
                else:
                    probs_1d = apply_temperature(raw_1d, temp)
                probs = {
                    "PASS": float(probs_1d[0]),
                    "FAIL": float(probs_1d[1]),
                    "UNKNOWN": float(probs_1d[2]),
                }
                if claim.is_abstention:
                    verdict = Verdict.UNKNOWN
                    abst = AbstentionStatus.FAITHFUL_ABSTENTION
                else:
                    best_idx = int(np.argmax(probs_1d))
                    verdict = (Verdict.PASS, Verdict.FAIL, Verdict.UNKNOWN)[best_idx]
                    abst = AbstentionStatus.NONE
                claim_preds.append(
                    ClaimPrediction(
                        claim_id=claim.claim_id,
                        verdict=verdict,
                        abstention_status=abst,
                        is_abstention=claim.is_abstention,
                        probabilities=probs,
                        raw_logits=[float(x) for x in raw_1d],
                        evidence_sentence_indices=list(win.sentence_indices),
                        pair_token_count=win.pair_token_count,
                    )
                )

            agg = aggregate_claim_predictions(claim_preds)
            is_ood = False
            ood_reason = "ood_energy_gate"
            if self.ood_gate is not None:
                if hasattr(self.ood_gate, "check_ood") and claim_embs:
                    mean_emb = np.mean(np.vstack(claim_embs), axis=0)
                    is_ood, _, custom_reason = self.ood_gate.check_ood(
                        mean_emb,
                        item.reference_context,
                        item.candidate_response or item.clinical_note,
                    )
                    if custom_reason:
                        ood_reason = custom_reason
                elif hasattr(self.ood_gate, "mahalanobis") and claim_embs:
                    mean_emb = np.mean(np.vstack(claim_embs), axis=0)
                    is_ood, _ = self.ood_gate.is_ood(
                        mean_emb,
                        item.reference_context,
                        item.candidate_response or item.clinical_note,
                    )
                elif hasattr(self.ood_gate, "centroids") and claim_embs:
                    mean_emb = np.mean(np.vstack(claim_embs), axis=0)
                    is_ood, _ = self.ood_gate.is_ood(mean_emb)
                elif agg.raw_logits is not None and not hasattr(self.ood_gate, "centroids"):
                    is_ood, _ = self.ood_gate.is_ood(agg.raw_logits)

            if is_ood:
                route_state: Literal[
                    "local_accepted",
                    "escalated_confidence",
                    "escalated_length",
                    "escalated_ood",
                    "tier2_direct",
                    "dry_run_escalated",
                ] = "escalated_ood"
                accepted = False
                esc_reason: str | None = ood_reason
            elif agg.verdict == Verdict.UNKNOWN:
                route_state = "escalated_confidence"
                accepted = False
                esc_reason = "windowed_verdict_unknown"
            else:
                p_pass = float(agg.probabilities.get("PASS", 0.0))
                p_fail = float(agg.probabilities.get("FAIL", 0.0))
                acc_pass = (
                    agg.verdict == Verdict.PASS
                    and self.tau_pass is not None
                    and p_pass >= self.tau_pass
                    and (self.tau_fail is None or p_fail < self.tau_fail)
                )
                acc_fail = (
                    agg.verdict == Verdict.FAIL
                    and self.tau_fail is not None
                    and p_fail >= self.tau_fail
                    and (self.tau_pass is None or p_pass < self.tau_pass)
                )
                accepted = acc_pass or acc_fail
                route_state = "local_accepted" if accepted else "escalated_confidence"
                esc_reason = None if accepted else "below_asymmetric_threshold"

            win_routed: Literal["auto_PASS", "auto_FAIL", "ESCALATE"]
            if accepted and agg.verdict == Verdict.PASS:
                win_routed = "auto_PASS"
            elif accepted and agg.verdict == Verdict.FAIL:
                win_routed = "auto_FAIL"
            else:
                win_routed = "ESCALATE"

            out.append(
                AuditPrediction(
                    item_id=item.item_id,
                    verdict=agg.verdict,
                    raw_verdict=agg.verdict,
                    routed_verdict=win_routed,
                    abstention_status=agg.abstention_status,
                    route_state=route_state,
                    accepted_local=accepted,
                    escalation_reason=esc_reason,
                    raw_logits=agg.raw_logits,
                    probabilities=agg.probabilities,
                    latency_ms=round(per_item_ms, 3),
                    served_model="local_onnx_windowed",
                )
            )
        return out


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
                raw_verdict=Verdict.UNKNOWN,
                routed_verdict="UNKNOWN",
                route_state="tier2_direct",
                accepted_local=False,
                json_valid=False,
            )

        telem = dec.tier2_telemetry or {}
        p_tok = int(telem.get("prompt_tokens") or 0)
        h_tok = int(telem.get("prompt_cache_hit_tokens") or 0)
        m_tok = int(telem.get("prompt_cache_miss_tokens") or max(0, p_tok - h_tok))
        c_tok = int(telem.get("completion_tokens") or 0)
        r_tok = int(telem.get("reasoning_tokens") or 0)
        cost = (
            m_tok * self.miss_usd_per_1m
            + h_tok * self.hit_usd_per_1m
            + c_tok * self.out_usd_per_1m
        ) / 1_000_000.0
        return AuditPrediction(
            item_id=item.item_id,
            verdict=dec.verdict,
            raw_verdict=dec.verdict,
            routed_verdict=dec.verdict.value,
            abstention_status=dec.abstention_status,
            route_state="tier2_direct",
            accepted_local=False,
            probabilities=dict(dec.probabilities),
            latency_ms=round(float(dec.latency_ms), 3),
            served_model=str(telem.get("served_model") or getattr(getattr(self.client, "config", None), "model", "tier2")),
            prompt_tokens=p_tok,
            prompt_cache_hit_tokens=h_tok,
            prompt_cache_miss_tokens=m_tok,
            completion_tokens=c_tok,
            reasoning_tokens=r_tok,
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
            "escalated_ood": 0,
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
            "escalated_ood": sum(
                1 for i in esc_indices if t1_preds[i].route_state == "escalated_ood"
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
                preserved_raw = (
                    p.raw_verdict
                    if p.raw_verdict is not None
                    else (None if p.route_state == "escalated_length" else p.verdict)
                )
                out[idx] = p.model_copy(
                    update={
                        "verdict": Verdict.UNKNOWN,
                        "raw_verdict": preserved_raw,
                        "routed_verdict": "ESCALATE",
                        "accepted_local": False,
                        "route_state": p.route_state
                        if p.route_state in ("escalated_confidence", "escalated_length", "escalated_ood")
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
                    "raw_verdict": t2_p.raw_verdict or t2_p.verdict,
                    "routed_verdict": t2_p.verdict.value,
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
