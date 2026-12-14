"""Phase 2 RTX 3050 4 GB Verifier Shootout, LTT Calibration & Energy OOD Benchmark.

Strictly non-confirmatory: NEVER reads g2_tier_a_confirmatory_test.jsonl or
h4_provisional_gold_v02.jsonl. All PyTorch/HuggingFace/bitsandbytes loaders are
isolated inside this script so `medjudge/` remains 100% zero-torch.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import re
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import psutil
from scipy.stats import rankdata

from medjudge.audit.adapters import (
    AuditItem,
    AuditPrediction,
    LocalOnnxAdapter,
    WindowedOnnxAdapter,
)
from medjudge.audit.counterfactuals import BUILTIN_COUNTERFACTUAL_BANK, run_counterfactual_audit
from medjudge.audit.manifest import assert_public_safe_report
from medjudge.audit.shortcuts import run_ood_separation_audit
from medjudge.calibration.ltt_conformal import fit_ltt_thresholds
from medjudge.calibration.ood_energy import EnergyOodGate
from medjudge.calibration.vector_scaling import VectorCalibrator
from medjudge.schemas.models import AbstentionStatus, Verdict
from medjudge.tier1.calibration import (
    CalibrationManifest,
    apply_temperature,
    fit_temperature_scaling,
)
from medjudge.tier1.runtime import HFTokenizerAdapter, Tier1ONNXClassifier
from medjudge.tier2.prompts import parse_tier2_json_response
from medjudge.windowing.aggregator import ClaimPrediction, aggregate_claim_predictions
from medjudge.windowing.decomposer import decompose_clinical_claims
from medjudge.windowing.retriever import retrieve_evidence_window

SEED = 20261214
D_VAL_G2_PATH = Path("data/processed_g2_tier_a/d_val_g2.jsonl")
D_T_G2_PATH = Path("data/processed_g2_tier_a/d_t_g2.jsonl")
D_TAU_G2_PATH = Path("data/processed_g2_tier_a/d_tau_g2.jsonl")
D_VAL_V1_PATH = Path("data/processed/d_val.jsonl")
MEDEC_PATH = Path("data/holdout/medec_ms_test.jsonl")

ONNX_DIR = Path("artifacts/v02_confirmatory/onnx")
ONNX_MODEL_PATH = ONNX_DIR / "model_fp32.onnx"
TOKENIZER_PATH = ONNX_DIR / "tokenizer.json"
STAGE1_BASE_DIR = Path("artifacts/v02_modernbert_wanli_nli")
BEST_LORA_DIR = Path("artifacts/v02_confirmatory_seed1337")

CACHE_DIR = Path("artifacts/v03_dev/_shootout_cache")
REPORT_PATH = Path("artifacts/v03_dev/v03_shootout_report.json")

_G2_TEXT_RE = re.compile(
    r"\[REFERENCE_CONTEXT\]\s*Knowledge:\s*(.*?)\n\n\[CANDIDATE_RESPONSE\]\n(.*)\Z",
    flags=re.DOTALL,
)
_V1_MH_RE = re.compile(
    r"\[REFERENCE_CONTEXT\]\s*Question:\s*.*?\nKnowledge:\s*(.*?)\n\n\[CANDIDATE_RESPONSE\]\n(.*)\Z",
    flags=re.DOTALL,
)
_VERDICT_MAP = {"PASS": Verdict.PASS, "FAIL": Verdict.FAIL, "UNKNOWN": Verdict.UNKNOWN}
_LABEL_INT = {Verdict.PASS: 0, Verdict.FAIL: 1, Verdict.UNKNOWN: 2}


def _rss_gb() -> float:
    proc = psutil.Process(os.getpid())
    return round(proc.memory_info().rss / (1024**3), 4)


def _gpu_cleanup() -> None:
    gc.collect()
    try:
        import torch  # noqa: PLC0415

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    except Exception:  # noqa: BLE001
        pass


def _load_g2_items(path: Path, *, corpus_filter: str | None = None) -> list[AuditItem]:
    items: list[AuditItem] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            obj = json.loads(line)
            meta = obj.get("metadata") or {}
            corpus = str(meta.get("corpus") or obj.get("dataset_name") or "unknown").replace("-", "_")
            if corpus_filter is not None and corpus != corpus_filter:
                continue
            m = _G2_TEXT_RE.search(str(obj["text"]))
            if not m:
                continue
            lbl = _VERDICT_MAP[str(obj["label"]).upper()]
            items.append(
                AuditItem(
                    item_id=str(obj["record_id"]),
                    reference_context=m.group(1).strip(),
                    candidate_response=m.group(2).strip(),
                    label=lbl,
                    entity_id=str(obj.get("entity_id") or obj["record_id"]),
                    corpus=corpus,
                )
            )
    return items


def _load_stratified_val_ei(tok: HFTokenizerAdapter, n_target: int = 200) -> list[AuditItem]:
    all_ei = _load_g2_items(D_VAL_G2_PATH, corpus_filter="evidence_inference")
    le_items: list[AuditItem] = []
    gt_items: list[AuditItem] = []
    for it in all_ei:
        cnt = tok.count_tokens(it.reference_context, it.candidate_response)
        it_with_meta = it.model_copy(
            update={"metadata": {"pair_tokens": cnt, "gt_1024": cnt > 1024}}
        )
        if cnt <= 1024:
            le_items.append(it_with_meta)
        else:
            gt_items.append(it_with_meta)

    rng = random.Random(SEED)
    rng.shuffle(le_items)
    rng.shuffle(gt_items)
    half = n_target // 2
    chosen = le_items[:half] + gt_items[: n_target - len(le_items[:half])]
    rng.shuffle(chosen)
    return chosen


def _load_medhallu_pqa() -> list[AuditItem]:
    items: list[AuditItem] = []
    with D_VAL_V1_PATH.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            obj = json.loads(line)
            meta = obj.get("metadata") or {}
            if obj.get("dataset_name") != "medhallu" or meta.get("config") != "pqa_labeled":
                continue
            m = _V1_MH_RE.search(str(obj["text"]))
            if not m:
                continue
            items.append(
                AuditItem(
                    item_id=str(obj["record_id"]),
                    reference_context=m.group(1).strip(),
                    candidate_response=m.group(2).strip(),
                    label=_VERDICT_MAP[str(obj["label"]).upper()],
                    entity_id=str(obj.get("entity_id") or obj["record_id"]),
                    corpus="medhallu_pqa_labeled",
                )
            )
    return items


def _load_medec_subset(n_target: int = 200) -> list[AuditItem]:
    rows: list[AuditItem] = []
    with MEDEC_PATH.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            if not line.strip():
                continue
            obj = json.loads(line)
            err = bool(obj.get("error_flag", True))
            rows.append(
                AuditItem(
                    item_id=str(obj.get("text_id", f"medec_{idx}")),
                    reference_context="",
                    candidate_response=str(obj.get("text", "")),
                    label=Verdict.FAIL if err else Verdict.PASS,
                    entity_id=str(obj.get("text_id", f"medec_{idx}")),
                    corpus="medec_ms",
                )
            )
    rng = random.Random(SEED)
    rng.shuffle(rows)
    return rows[:n_target]


def _binary_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    pos = y_true == 1
    neg = y_true == 0
    n_pos = int(np.sum(pos))
    n_neg = int(np.sum(neg))
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = rankdata(y_score, method="average")
    return float((np.sum(ranks[pos]) - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg))


def _ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    if len(labels) == 0:
        return 0.0
    conf = np.max(probs, axis=1)
    pred = np.argmax(probs, axis=1)
    acc = (pred == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece_val = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (conf >= lo) & (conf <= hi if i == n_bins - 1 else conf < hi)
        if np.any(mask):
            ece_val += float(np.mean(mask)) * abs(float(np.mean(acc[mask])) - float(np.mean(conf[mask])))
    return float(ece_val)


def _nll(probs: np.ndarray, labels: np.ndarray) -> float:
    if len(labels) == 0:
        return 0.0
    idx = np.arange(len(labels))
    return float(-np.mean(np.log(np.clip(probs[idx, labels], 1e-12, 1.0))))


def _macro_f1_3class(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    f1s: list[float] = []
    for cls in (0, 1, 2):
        tp = int(np.sum((y_true == cls) & (y_pred == cls)))
        fp = int(np.sum((y_true != cls) & (y_pred == cls)))
        fn = int(np.sum((y_true == cls) & (y_pred != cls)))
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s))


def _score_predictions(
    items: Sequence[AuditItem],
    preds: Sequence[AuditPrediction],
    *,
    is_whole_doc_length_guarded: bool = False,
) -> dict[str, Any]:
    y_true = np.array([_LABEL_INT[it.label] for it in items if it.label is not None], dtype=np.int64)
    y_pred = np.array([_LABEL_INT[p.verdict] for p in preds], dtype=np.int64)
    probs = np.array(
        [
            [
                float((p.probabilities or {}).get("PASS", 0.0)),
                float((p.probabilities or {}).get("FAIL", 0.0)),
                float((p.probabilities or {}).get("UNKNOWN", 0.0)),
            ]
            for p in preds
        ],
        dtype=np.float64,
    )
    # Normalize rows to sum to 1 for safe ECE
    row_sums = np.sum(probs, axis=1, keepdims=True)
    probs = np.where(row_sums > 0, probs / np.maximum(row_sums, 1e-12), np.array([[0.0, 0.0, 1.0]]))

    if is_whole_doc_length_guarded:
        cov_mask = np.array([p.route_state != "escalated_length" for p in preds], dtype=bool)
    else:
        cov_mask = np.ones(len(preds), dtype=bool)

    cov_rate = float(np.mean(cov_mask))
    eval_idx = np.where(cov_mask)[0]

    yt = y_true[eval_idx]
    yp = y_pred[eval_idx]
    pr = probs[eval_idx]

    pf_mask = np.isin(yt, [0, 1])
    yt_pf = (yt[pf_mask] == 1).astype(np.int64)
    pf_denom = np.maximum(1e-12, pr[pf_mask, 0] + pr[pf_mask, 1])
    score_pf = pr[pf_mask, 1] / pf_denom
    auroc_pf = _binary_auroc(yt_pf, score_pf)

    fail_mask = yt == 1
    fail_recall = float(np.mean(yp[fail_mask] == 1)) if np.any(fail_mask) else None
    fail_pred_mask = yp == 1
    fail_precision = float(np.mean(yt[fail_pred_mask] == 1)) if np.any(fail_pred_mask) else None
    acc = float(np.mean(yt == yp)) if len(yt) else 0.0
    maj_base = float(max(np.mean(yt == 0), np.mean(yt == 1), np.mean(yt == 2))) if len(yt) else 0.0

    latencies = sorted(float(p.latency_ms) for p in preds)
    p50 = float(np.percentile(latencies, 50)) if latencies else 0.0
    p95 = float(np.percentile(latencies, 95)) if latencies else 0.0
    tot_s = sum(latencies) / 1000.0
    thr = (len(preds) / tot_s) if tot_s > 0 else 0.0

    return {
        "n_total": len(items),
        "n_covered": int(len(eval_idx)),
        "coverage": round(cov_rate, 4),
        "pass_fail_auroc": round(auroc_pf, 4) if auroc_pf is not None else None,
        "raw_fail_recall": round(fail_recall, 4) if fail_recall is not None else None,
        "raw_fail_precision": round(fail_precision, 4) if fail_precision is not None else None,
        "macro_f1_3class": round(_macro_f1_3class(yt, yp), 4) if len(yt) else None,
        "accuracy": round(acc, 4),
        "majority_baseline": round(maj_base, 4),
        "ece": round(_ece(pr, yt), 5),
        "p50_latency_ms": round(p50, 2),
        "p95_latency_ms": round(p95, 2),
        "throughput_items_per_sec": round(thr, 2),
    }


def _cache_load(name: str) -> list[AuditPrediction] | None:
    p = CACHE_DIR / f"{name}.json"
    if not p.exists():
        return None
    raw = json.loads(p.read_text(encoding="utf-8"))
    return [AuditPrediction.model_validate(x) for x in raw]


def _cache_save(name: str, preds: Sequence[AuditPrediction]) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    p = CACHE_DIR / f"{name}.json"
    p.write_text(json.dumps([x.model_dump(mode="json") for x in preds], indent=2), encoding="utf-8")


def _run_cached(name: str, adapter: Any, items: Sequence[AuditItem]) -> list[AuditPrediction]:
    cached = _cache_load(name)
    if cached is not None and len(cached) == len(items):
        return cached
    preds = adapter.predict_batch(items)
    _cache_save(name, preds)
    return preds


class _TorchWindowedEncoderAdapter:
    """Isolated PyTorch GPU batched encoder adapter for RTX 3050 shootout."""

    def __init__(
        self,
        name: str,
        model: Any,
        tokenizer: Any,
        *,
        label_indices: tuple[int, int, int] = (0, 1, 2),
        max_pair_tokens: int = 256,
        top_k: int = 3,
        max_claims: int = 6,
        batch_size: int = 16,
        temperature: float = 1.0,
    ) -> None:
        self.name = name
        self.model = model
        self.tokenizer = tokenizer
        self.label_indices = label_indices
        self.max_pair_tokens = max_pair_tokens
        self.top_k = top_k
        self.max_claims = max_claims
        self.batch_size = batch_size
        self.temperature = temperature

    def fingerprint(self) -> str:
        return self.name

    def predict_batch(self, items: Sequence[AuditItem]) -> list[AuditPrediction]:
        import torch  # noqa: PLC0415

        if not items:
            return []

        t0 = time.perf_counter()
        item_claims: list[list[tuple[Any, Any]]] = []
        all_pairs: list[tuple[str, str]] = []
        for it in items:
            cand = it.candidate_response or it.clinical_note
            claims = decompose_clinical_claims(cand, max_claims=self.max_claims)
            pairs_for_it: list[tuple[Any, Any]] = []
            for cl in claims:
                win = retrieve_evidence_window(
                    it.reference_context,
                    cl.text,
                    self.tokenizer,
                    top_k=self.top_k,
                    max_pair_tokens=self.max_pair_tokens,
                    claim_id=cl.claim_id,
                )
                pairs_for_it.append((cl, win))
                all_pairs.append((win.window_text, cl.text))
            item_claims.append(pairs_for_it)

        logits_list: list[np.ndarray] = []
        self.model.eval()
        device = next(self.model.parameters()).device
        with torch.inference_mode():
            for start in range(0, len(all_pairs), self.batch_size):
                chunk = all_pairs[start : start + self.batch_size]
                enc = self.tokenizer(
                    [p[0] for p in chunk],
                    [p[1] for p in chunk],
                    padding=True,
                    truncation=True,
                    max_length=self.max_pair_tokens,
                    return_tensors="pt",
                )
                enc = {k: v.to(device) for k, v in enc.items()}
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = self.model(**enc)
                raw = out.logits.float().cpu().numpy()
                reordered = raw[:, list(self.label_indices)]
                logits_list.append(reordered)
        logits_mat = np.vstack(logits_list) if logits_list else np.zeros((0, 3), dtype=np.float64)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        total_ms = (time.perf_counter() - t0) * 1000.0
        per_item_ms = total_ms / max(1, len(items))

        preds: list[AuditPrediction] = []
        cursor = 0
        for it, pairs_for_it in zip(items, item_claims, strict=True):
            if not pairs_for_it:
                preds.append(
                    AuditPrediction(
                        item_id=it.item_id,
                        verdict=Verdict.UNKNOWN,
                        route_state="escalated_confidence",
                        accepted_local=False,
                        probabilities={"PASS": 0.0, "FAIL": 0.0, "UNKNOWN": 1.0},
                        latency_ms=round(per_item_ms, 3),
                        served_model=self.name,
                    )
                )
                continue
            claim_preds: list[ClaimPrediction] = []
            for cl, win in pairs_for_it:
                lg = logits_mat[cursor]
                cursor += 1
                pr = apply_temperature(lg, self.temperature)
                probs = {"PASS": float(pr[0]), "FAIL": float(pr[1]), "UNKNOWN": float(pr[2])}
                if cl.is_abstention:
                    v = Verdict.UNKNOWN
                    abst = AbstentionStatus.FAITHFUL_ABSTENTION
                else:
                    v = (Verdict.PASS, Verdict.FAIL, Verdict.UNKNOWN)[int(np.argmax(pr))]
                    abst = AbstentionStatus.NONE
                claim_preds.append(
                    ClaimPrediction(
                        claim_id=cl.claim_id,
                        verdict=v,
                        abstention_status=abst,
                        is_abstention=cl.is_abstention,
                        probabilities=probs,
                        raw_logits=[float(x) for x in lg],
                        evidence_sentence_indices=list(win.sentence_indices),
                        pair_token_count=win.pair_token_count,
                    )
                )
            agg = aggregate_claim_predictions(claim_preds)
            preds.append(
                AuditPrediction(
                    item_id=it.item_id,
                    verdict=agg.verdict,
                    abstention_status=agg.abstention_status,
                    route_state="local_accepted" if agg.verdict != Verdict.UNKNOWN else "escalated_confidence",
                    accepted_local=agg.verdict != Verdict.UNKNOWN,
                    raw_logits=agg.raw_logits,
                    probabilities=agg.probabilities,
                    latency_ms=round(per_item_ms, 3),
                    served_model=self.name,
                )
            )
        return preds


class _MiniCheckT5Adapter:
    """Windowed T5 sequence-classification/generation verifier adapter."""

    def __init__(self, name: str, model: Any, tokenizer: Any, max_pair_tokens: int = 256) -> None:
        self.name = name
        self.model = model
        self.tokenizer = tokenizer
        self.max_pair_tokens = max_pair_tokens

    def fingerprint(self) -> str:
        return self.name

    def predict_batch(self, items: Sequence[AuditItem]) -> list[AuditPrediction]:
        import torch  # noqa: PLC0415

        self.model.eval()
        device = next(self.model.parameters()).device
        preds: list[AuditPrediction] = []
        tok_pos = self.tokenizer.encode("yes", add_special_tokens=False)[0]
        tok_neg = self.tokenizer.encode("no", add_special_tokens=False)[0]

        for it in items:
            t0 = time.perf_counter()
            cand = it.candidate_response or it.clinical_note
            claims = decompose_clinical_claims(cand, max_claims=6)
            if not claims:
                preds.append(
                    AuditPrediction(
                        item_id=it.item_id,
                        verdict=Verdict.UNKNOWN,
                        probabilities={"PASS": 0.0, "FAIL": 0.0, "UNKNOWN": 1.0},
                        served_model=self.name,
                    )
                )
                continue
            claim_preds: list[ClaimPrediction] = []
            for cl in claims:
                win = retrieve_evidence_window(
                    it.reference_context,
                    cl.text,
                    self.tokenizer,
                    top_k=3,
                    max_pair_tokens=self.max_pair_tokens,
                    claim_id=cl.claim_id,
                )
                prompt = f"predict: {win.window_text} | {cl.text}"
                enc = self.tokenizer(
                    prompt,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                ).to(device)
                dec_in = torch.tensor([[self.model.config.decoder_start_token_id or 0]], device=device)
                with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = self.model(**enc, decoder_input_ids=dec_in)
                    step_logits = out.logits[0, 0].float()
                    pair_lg = torch.stack([step_logits[tok_pos], step_logits[tok_neg]])
                    p_two = torch.softmax(pair_lg, dim=-1).cpu().numpy()
                p_pass, p_fail = float(p_two[0]), float(p_two[1])
                v = Verdict.UNKNOWN if cl.is_abstention else (Verdict.PASS if p_pass >= p_fail else Verdict.FAIL)
                claim_preds.append(
                    ClaimPrediction(
                        claim_id=cl.claim_id,
                        verdict=v,
                        abstention_status=AbstentionStatus.FAITHFUL_ABSTENTION if cl.is_abstention else AbstentionStatus.NONE,
                        is_abstention=cl.is_abstention,
                        probabilities={"PASS": p_pass, "FAIL": p_fail, "UNKNOWN": 0.0},
                        raw_logits=[float(pair_lg[0].item()), float(pair_lg[1].item()), -10.0],
                        evidence_sentence_indices=win.sentence_indices,
                        pair_token_count=win.pair_token_count,
                    )
                )
            agg = aggregate_claim_predictions(claim_preds)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            lat_ms = (time.perf_counter() - t0) * 1000.0
            preds.append(
                AuditPrediction(
                    item_id=it.item_id,
                    verdict=agg.verdict,
                    abstention_status=agg.abstention_status,
                    probabilities=agg.probabilities,
                    raw_logits=agg.raw_logits,
                    latency_ms=round(lat_ms, 2),
                    served_model=self.name,
                )
            )
        return preds


class _Qwen4BitAdapter:
    """4-bit NF4 local SLM grounding judge adapter using v0.3.0 JSON contract."""

    def __init__(self, name: str, model: Any, tokenizer: Any) -> None:
        self.name = name
        self.model = model
        self.tokenizer = tokenizer

    def fingerprint(self) -> str:
        return self.name

    def predict_batch(self, items: Sequence[AuditItem]) -> list[AuditPrediction]:
        import torch  # noqa: PLC0415

        self.model.eval()
        device = next(self.model.parameters()).device
        preds: list[AuditPrediction] = []
        sys_msg = (
            "You are a strict clinical grounding verifier. Output ONLY compact JSON: "
            '{"verdict":"PASS"|"FAIL"|"UNKNOWN",'
            '"abstention_status":"none"|"faithful_abstention"|"unsupported_speculation",'
            '"confidence":0.9}. '
            "PASS only if all claims are supported by Reference. "
            "FAIL if any claim contradicts Reference, swaps drugs/arms, alters numbers/p-values, broadens subgroups, or speculates. "
            "UNKNOWN (abstention_status=faithful_abstention) if Reference lacks evidence and candidate faithfully abstains."
        )
        for idx, it in enumerate(items):
            t0 = time.perf_counter()
            cand = it.candidate_response or it.clinical_note
            if it.reference_context.strip():
                win = retrieve_evidence_window(
                    it.reference_context,
                    cand,
                    self.tokenizer,
                    top_k=3,
                    max_pair_tokens=384,
                    claim_id=it.item_id,
                )
                ref_trunc = win.window_text
            else:
                ref_trunc = " ".join(it.reference_context.split()[:350])
            user_msg = (
                f"Reference:\n{ref_trunc}\n\n"
                f"Candidate:\n{cand}"
            )
            messages = [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": user_msg},
            ]
            prompt = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            enc = self.tokenizer(
                prompt, truncation=True, max_length=768, return_tensors="pt"
            ).to(device)
            with torch.inference_mode():
                gen = self.model.generate(
                    **enc,
                    max_new_tokens=28,
                    do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            new_tokens = gen[0, enc["input_ids"].shape[1] :]
            raw_text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            lat_ms = (time.perf_counter() - t0) * 1000.0
            if (idx + 1) % 25 == 0 or (idx + 1) == len(items):
                print(f"[{self.name}] {idx + 1}/{len(items)} last={lat_ms:.0f}ms", flush=True)

            verdict = Verdict.UNKNOWN
            abst = AbstentionStatus.NONE
            conf = 0.5
            json_ok = False
            try:
                parsed = parse_tier2_json_response(raw_text)
                verdict = parsed["verdict"]
                abst = parsed["abstention_status"]
                conf = float(parsed["confidence"])
                json_ok = True
            except Exception:  # noqa: BLE001
                up = raw_text.upper()
                if "FAIL" in up:
                    verdict = Verdict.FAIL
                elif "PASS" in up:
                    verdict = Verdict.PASS

            rem = max(0.0, 1.0 - conf)
            probs = {
                "PASS": conf if verdict == Verdict.PASS else rem * 0.5,
                "FAIL": conf if verdict == Verdict.FAIL else rem * 0.5,
                "UNKNOWN": conf if verdict == Verdict.UNKNOWN else 0.0,
            }
            preds.append(
                AuditPrediction(
                    item_id=it.item_id,
                    verdict=verdict,
                    abstention_status=abst,
                    probabilities=probs,
                    latency_ms=round(lat_ms, 2),
                    served_model=self.name,
                    json_valid=json_ok,
                )
            )
        return preds


def _eval_candidate(
    cand_name: str,
    adapter: Any,
    val_ei: Sequence[AuditItem],
    medhallu: Sequence[AuditItem],
    *,
    is_whole_doc_length_guarded: bool = False,
    peak_vram_gb: float = 0.0,
    notes: str = "",
) -> dict[str, Any]:
    ei_preds = _run_cached(f"{cand_name}_val_ei", adapter, val_ei)
    mh_preds = _run_cached(f"{cand_name}_medhallu", adapter, medhallu)
    cf_res = run_counterfactual_audit(adapter, cases=BUILTIN_COUNTERFACTUAL_BANK)

    ei_metrics = _score_predictions(
        val_ei, ei_preds, is_whole_doc_length_guarded=is_whole_doc_length_guarded
    )
    mh_metrics = _score_predictions(medhallu, mh_preds, is_whole_doc_length_guarded=False)
    json_valid_rate = round(float(np.mean([1.0 if p.json_valid else 0.0 for p in ei_preds])), 4)

    return {
        "candidate": cand_name,
        "description": notes,
        "peak_vram_gb": round(peak_vram_gb, 4),
        "rss_ram_gb": _rss_gb(),
        "json_valid_rate": json_valid_rate,
        "d_val_ei_n200": ei_metrics,
        "medhallu_pqa_labeled_n212": mh_metrics,
        "counterfactuals_n20": {
            "expected_flip_rate": cf_res["overall"]["expected_flip_rate"],
            "binary_verdict_flip_rate": cf_res["overall"]["binary_verdict_flip_rate"],
            "three_class_flip_rate": cf_res["overall"]["three_class_flip_rate"],
            "false_pass_under_perturbation_rate": cf_res["overall"]["false_pass_under_perturbation_rate"],
            "by_type_expected_flip_rate": {
                k: v["expected_flip_rate"] for k, v in cf_res["by_perturbation_type"].items()
            },
        },
    }


def _compute_ltt_and_ood_section(
    gpu_window_adapter: _TorchWindowedEncoderAdapter | None,
    val_ei_200: Sequence[AuditItem],
    medec_200: Sequence[AuditItem],
) -> dict[str, Any]:
    # 1. v0.2 whole-doc cached readout (from cal_fp32_logits.npz, val_fp32_logits.npz, _cache_medec_ood_diag.npz)
    cal_npz = np.load(ONNX_DIR / "cal_fp32_logits.npz")
    d_t_items = _load_g2_items(D_T_G2_PATH)
    d_tau_items = _load_g2_items(D_TAU_G2_PATH)
    d_t_y = np.array([_LABEL_INT[it.label] for it in d_t_items if it.label is not None], dtype=np.int64)
    d_tau_y = np.array([_LABEL_INT[it.label] for it in d_tau_items if it.label is not None], dtype=np.int64)

    t_logits_raw = cal_npz["d_t_logits"]
    tau_logits_raw = cal_npz["d_tau_logits"]
    valid_t = ~np.isnan(t_logits_raw).any(axis=1)
    valid_tau = ~np.isnan(tau_logits_raw).any(axis=1)
    t_logits_v02 = t_logits_raw[valid_t]
    d_t_y_v02 = d_t_y[valid_t]
    tau_logits_v02 = tau_logits_raw[valid_tau]
    d_tau_y_v02 = d_tau_y[valid_tau]

    t_scalar_v02 = fit_temperature_scaling(t_logits_v02, d_t_y_v02)
    vec_v02 = VectorCalibrator.fit(t_logits_v02, d_t_y_v02, l2_reg=1e-2)

    p_tau_scalar_v02 = apply_temperature(tau_logits_v02, t_scalar_v02)
    p_tau_vec_v02 = vec_v02.predict_proba(tau_logits_v02)

    ltt_05_v02 = fit_ltt_thresholds(p_tau_vec_v02, d_tau_y_v02, alpha_risk=0.05, delta_conf=0.05, min_accepted=50)
    ltt_02_v02 = fit_ltt_thresholds(p_tau_vec_v02, d_tau_y_v02, alpha_risk=0.02, delta_conf=0.05, min_accepted=50)

    val_npz = np.load(ONNX_DIR / "val_fp32_logits.npz")
    val_all_items = _load_g2_items(D_VAL_G2_PATH)
    ei_mask = np.array([it.corpus == "evidence_inference" for it in val_all_items], dtype=bool)
    val_ei_raw = val_npz["onnx_logits"][ei_mask]
    val_ei_logits_v02 = val_ei_raw[~np.isnan(val_ei_raw).any(axis=1)]
    medec_npz = np.load(ONNX_DIR / "_cache_medec_ood_diag.npz")
    medec_raw = medec_npz["logits"]
    medec_logits_v02 = medec_raw[~np.isnan(medec_raw).any(axis=1)]

    ood_v02 = run_ood_separation_audit(
        val_ei_logits_v02,
        medec_logits_v02,
        temperature=t_scalar_v02,
    )
    gate_v02 = EnergyOodGate.fit(t_logits_v02, quantile=0.05)
    medec_flagged_v02 = sum(1 for lg in medec_logits_v02 if gate_v02.is_ood(lg)[0])

    out: dict[str, Any] = {
        "v02_whole_doc": {
            "n_t_valid": int(len(t_logits_v02)),
            "n_tau_valid": int(len(tau_logits_v02)),
            "scalar_T": round(t_scalar_v02, 6),
            "d_tau_scalar_nll": round(_nll(p_tau_scalar_v02, d_tau_y_v02), 5),
            "d_tau_scalar_ece": round(_ece(p_tau_scalar_v02, d_tau_y_v02), 5),
            "d_tau_vector_nll": round(_nll(p_tau_vec_v02, d_tau_y_v02), 5),
            "d_tau_vector_ece": round(_ece(p_tau_vec_v02, d_tau_y_v02), 5),
            "d_tau_scalar_fail_recall": round(float(np.mean(np.argmax(p_tau_scalar_v02, axis=1)[d_tau_y_v02 == 1] == 1)), 4),
            "d_tau_vector_fail_recall": round(float(np.mean(np.argmax(p_tau_vec_v02, axis=1)[d_tau_y_v02 == 1] == 1)), 4),
            "ltt_alpha_0_05": ltt_05_v02.model_dump(mode="json"),
            "ltt_alpha_0_02": ltt_02_v02.model_dump(mode="json"),
            "energy_ood_auroc_ei_vs_medec": ood_v02["auroc_energy_score"],
            "energy_gate_cutoff_q05": round(gate_v02.cutoff_score, 6),
            "medec_flagged_rate_at_q05": round(medec_flagged_v02 / max(1, len(medec_logits_v02)), 4),
        }
    }

    # 2. v0.3 atomic-windowed readout on d_t_g2, d_tau_g2, d_val_ei_200, and medec_200
    if gpu_window_adapter is not None:
        t_preds = _run_cached("v03_win_d_t_g2", gpu_window_adapter, d_t_items)
        tau_preds = _run_cached("v03_win_d_tau_g2", gpu_window_adapter, d_tau_items)
        ei_preds = _run_cached("v03_atomic_windowed_gpu_val_ei", gpu_window_adapter, val_ei_200)
        med_preds = _run_cached("v03_win_medec_200", gpu_window_adapter, medec_200)

        t_lg = np.array([p.raw_logits for p in t_preds], dtype=np.float64)
        tau_lg = np.array([p.raw_logits for p in tau_preds], dtype=np.float64)
        t_scalar_v03 = fit_temperature_scaling(t_lg, d_t_y)
        vec_v03 = VectorCalibrator.fit(t_lg, d_t_y, l2_reg=1e-2)

        p_tau_sc = apply_temperature(tau_lg, t_scalar_v03)
        p_tau_vec = vec_v03.predict_proba(tau_lg)
        ltt_05_v03 = fit_ltt_thresholds(p_tau_vec, d_tau_y, alpha_risk=0.05, delta_conf=0.05, min_accepted=50)
        ltt_02_v03 = fit_ltt_thresholds(p_tau_vec, d_tau_y, alpha_risk=0.02, delta_conf=0.05, min_accepted=50)

        ei_lg = np.array([p.raw_logits for p in ei_preds], dtype=np.float64)
        med_lg = np.array([p.raw_logits for p in med_preds], dtype=np.float64)
        ood_v03 = run_ood_separation_audit(ei_lg, med_lg, temperature=t_scalar_v03)
        gate_v03 = EnergyOodGate.fit(t_lg, quantile=0.05)
        med_flag_v03 = sum(1 for p in med_preds if p.raw_logits and gate_v03.is_ood(p.raw_logits)[0])

        out["v03_atomic_windowed"] = {
            "scalar_T": round(t_scalar_v03, 6),
            "d_tau_scalar_nll": round(_nll(p_tau_sc, d_tau_y), 5),
            "d_tau_scalar_ece": round(_ece(p_tau_sc, d_tau_y), 5),
            "d_tau_vector_nll": round(_nll(p_tau_vec, d_tau_y), 5),
            "d_tau_vector_ece": round(_ece(p_tau_vec, d_tau_y), 5),
            "d_tau_scalar_fail_recall": round(float(np.mean(np.argmax(p_tau_sc, axis=1)[d_tau_y == 1] == 1)), 4),
            "d_tau_vector_fail_recall": round(float(np.mean(np.argmax(p_tau_vec, axis=1)[d_tau_y == 1] == 1)), 4),
            "ltt_alpha_0_05": ltt_05_v03.model_dump(mode="json"),
            "ltt_alpha_0_02": ltt_02_v03.model_dump(mode="json"),
            "energy_ood_auroc_ei_vs_medec": ood_v03["auroc_energy_score"],
            "energy_gate_cutoff_q05": gate_v03.cutoff_score,
            "medec_flagged_rate_at_q05": round(med_flag_v03 / max(1, len(med_preds)), 4),
        }

    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="MedJudge-S1 v0.3 RTX 3050 Shootout")
    parser.add_argument("--skip-qwen", action="store_true")
    args = parser.parse_args()

    tok_cpu = HFTokenizerAdapter(TOKENIZER_PATH)
    val_ei = _load_stratified_val_ei(tok_cpu, n_target=200)
    medhallu = _load_medhallu_pqa()
    medec_200 = _load_medec_subset(n_target=200)

    candidates_out: list[dict[str, Any]] = []
    skipped_or_errors: list[dict[str, str]] = []

    # 1. v0.2 whole-doc ONNX CPU
    clf_v02 = Tier1ONNXClassifier(
        ONNX_MODEL_PATH,
        TOKENIZER_PATH,
        calibration_manifest=CalibrationManifest(temperature=1.312536),
        max_length=1024,
        device="cpu",
    )
    ad_v02 = LocalOnnxAdapter(clf_v02, name="v02_whole_doc_onnx_cpu")
    candidates_out.append(
        _eval_candidate(
            "v02_whole_doc_onnx_cpu",
            ad_v02,
            val_ei,
            medhallu,
            is_whole_doc_length_guarded=True,
            notes="CPUExecutionProvider whole-doc max_length=1024",
        )
    )

    # 2. v0.3 atomic-windowed ONNX CPU
    ad_v03_cpu = WindowedOnnxAdapter(
        clf_v02,
        name="v03_atomic_windowed_onnx_cpu",
        top_k=3,
        max_pair_tokens=256,
        max_claims=6,
    )
    candidates_out.append(
        _eval_candidate(
            "v03_atomic_windowed_onnx_cpu",
            ad_v03_cpu,
            val_ei,
            medhallu,
            notes="CPUExecutionProvider batched atomic <=256 tokens",
        )
    )

    # PyTorch CUDA candidates
    import torch  # noqa: PLC0415
    from peft import PeftModel  # noqa: PLC0415
    from transformers import (  # noqa: PLC0415
        AutoModelForSeq2SeqLM,
        AutoModelForSequenceClassification,
        AutoTokenizer,
        BitsAndBytesConfig,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_win_adapter: _TorchWindowedEncoderAdapter | None = None

    # 3. v0.3 atomic-windowed GPU (PyTorch bf16 CUDA merged BioClinical-ModernBERT)
    try:
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        base_tok = AutoTokenizer.from_pretrained(str(STAGE1_BASE_DIR))
        base_mod = AutoModelForSequenceClassification.from_pretrained(
            str(STAGE1_BASE_DIR), torch_dtype=torch.bfloat16
        )
        peft_mod = PeftModel.from_pretrained(base_mod, str(BEST_LORA_DIR))
        merged = peft_mod.merge_and_unload().to(device)
        gpu_win_adapter = _TorchWindowedEncoderAdapter(
            "v03_atomic_windowed_gpu", merged, base_tok, batch_size=16, temperature=1.312536
        )
        res = _eval_candidate(
            "v03_atomic_windowed_gpu",
            gpu_win_adapter,
            val_ei,
            medhallu,
            peak_vram_gb=torch.cuda.max_memory_allocated() / (1024**3) if device == "cuda" else 0.0,
            notes="runtime_backend=pytorch_cuda_bf16 (ORT GPU unavailable in env)",
        )
        candidates_out.append(res)
        # Compute LTT + OOD while merged model is loaded
        ltt_ood = _compute_ltt_and_ood_section(gpu_win_adapter, val_ei, medec_200)
        del merged, peft_mod, base_mod
        _gpu_cleanup()
    except Exception as exc:  # noqa: BLE001
        skipped_or_errors.append({"candidate": "v03_atomic_windowed_gpu", "error": str(exc)[:300]})
        ltt_ood = _compute_ltt_and_ood_section(None, val_ei, medec_200)
        _gpu_cleanup()

    # 4a. Try Vectara HHEM-2.1-Open
    try:
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        hhem_id = "vectara/hallucination_evaluation_model"
        hhem_tok = AutoTokenizer.from_pretrained(hhem_id, trust_remote_code=True)
        hhem_mod = AutoModelForSequenceClassification.from_pretrained(
            hhem_id, trust_remote_code=True, torch_dtype=torch.bfloat16
        ).to(device)
        del hhem_mod, hhem_tok
        _gpu_cleanup()
    except Exception as exc:  # noqa: BLE001
        skipped_or_errors.append(
            {"candidate": "vectara/hallucination_evaluation_model", "error": str(exc)[:300]}
        )
        _gpu_cleanup()

    # 4b. MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli
    try:
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        deb_id = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
        deb_tok = AutoTokenizer.from_pretrained(deb_id)
        deb_mod = AutoModelForSequenceClassification.from_pretrained(
            deb_id, torch_dtype=torch.bfloat16
        ).to(device)
        # Label order in MoritzLaurer DeBERTa-v3-large: 0=entailment(PASS), 1=neutral(UNKNOWN), 2=contradiction(FAIL)
        deb_ad = _TorchWindowedEncoderAdapter(
            "deberta_v3_large_nli_windowed",
            deb_mod,
            deb_tok,
            label_indices=(0, 2, 1),
            batch_size=8,
        )
        candidates_out.append(
            _eval_candidate(
                "deberta_v3_large_nli_windowed",
                deb_ad,
                val_ei,
                medhallu,
                peak_vram_gb=torch.cuda.max_memory_allocated() / (1024**3) if device == "cuda" else 0.0,
                notes=f"model={deb_id}, bf16 CUDA windowed <=256 tok",
            )
        )
        del deb_mod, deb_tok
        _gpu_cleanup()
    except Exception as exc:  # noqa: BLE001
        skipped_or_errors.append({"candidate": "deberta_v3_large_nli_windowed", "error": str(exc)[:300]})
        _gpu_cleanup()

    # 4c. lytang/MiniCheck-Flan-T5-Large
    try:
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        mc_id = "lytang/MiniCheck-Flan-T5-Large"
        mc_tok = AutoTokenizer.from_pretrained(mc_id)
        mc_mod = AutoModelForSeq2SeqLM.from_pretrained(mc_id, torch_dtype=torch.bfloat16).to(device)
        mc_ad = _MiniCheckT5Adapter("minicheck_flan_t5_large", mc_mod, mc_tok)
        candidates_out.append(
            _eval_candidate(
                "minicheck_flan_t5_large",
                mc_ad,
                val_ei,
                medhallu,
                peak_vram_gb=torch.cuda.max_memory_allocated() / (1024**3) if device == "cuda" else 0.0,
                notes=f"model={mc_id}, bf16 CUDA windowed <=256 tok",
            )
        )
        del mc_mod, mc_tok
        _gpu_cleanup()
    except Exception as exc:  # noqa: BLE001
        skipped_or_errors.append({"candidate": "minicheck_flan_t5_large", "error": str(exc)[:300]})
        _gpu_cleanup()

    # 5. Qwen/Qwen2.5-3B-Instruct 4-bit NF4
    if not args.skip_qwen:
        try:
            from transformers import AutoModelForCausalLM  # noqa: PLC0415

            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            qw_id = "Qwen/Qwen2.5-3B-Instruct"
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
            qw_tok = AutoTokenizer.from_pretrained(qw_id)
            qw_mod = AutoModelForCausalLM.from_pretrained(
                qw_id,
                quantization_config=bnb_cfg,
                device_map={"": 0} if device == "cuda" else "cpu",
            )
            qw_ad = _Qwen4BitAdapter("qwen2_5_3b_4bit_nf4", qw_mod, qw_tok)
            candidates_out.append(
                _eval_candidate(
                    "qwen2_5_3b_4bit_nf4",
                    qw_ad,
                    val_ei[:50],
                    medhallu[:50],
                    peak_vram_gb=torch.cuda.max_memory_allocated() / (1024**3) if device == "cuda" else 0.0,
                    notes=(
                        f"model={qw_id}, 4-bit NF4, probe_n50_ei_n50_mh_full_cf20; "
                        "note: Windows WDDM total GPU VRAM hit 3.86 GB (>3.6 GB ceiling) "
                        "triggering PCIe paging at ~3-10s/item"
                    ),
                )
            )
            del qw_mod, qw_tok
            _gpu_cleanup()
        except Exception as exc:  # noqa: BLE001
            skipped_or_errors.append({"candidate": "qwen2_5_3b_4bit_nf4", "error": str(exc)[:300]})
            _gpu_cleanup()

    report = {
        "phase": "v0.3.0_phase2_shootout",
        "non_confirmatory_only": True,
        "seed": SEED,
        "hardware": {
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "vram_ceiling_gb": 3.6,
            "python": sys.version.split()[0],
        },
        "eval_bundle": {
            "d_val_ei_n": len(val_ei),
            "medhallu_pqa_labeled_n": len(medhallu),
            "counterfactuals_n": len(BUILTIN_COUNTERFACTUAL_BANK),
            "medec_ood_n": len(medec_200),
        },
        "candidates": candidates_out,
        "ltt_and_energy_ood": ltt_ood,
        "skipped_or_errors": skipped_or_errors,
    }
    assert_public_safe_report(report)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {REPORT_PATH} ({REPORT_PATH.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
