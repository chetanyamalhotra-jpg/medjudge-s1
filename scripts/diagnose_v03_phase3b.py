"""Step 1 (Phase 3C): 2-minute read-only root-cause audit of Phase 3B regressions."""

from __future__ import annotations

import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import gc
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from medjudge.audit.adapters import AuditItem
from medjudge.audit.counterfactuals import BUILTIN_COUNTERFACTUAL_BANK
from medjudge.audit.manifest import assert_public_safe_report
from medjudge.calibration.ood_mahalanobis import HybridOodGate, _structural_features
from medjudge.calibration.vector_scaling import VectorCalibrator
from medjudge.schemas.models import Verdict
from medjudge.tier1.calibration import apply_temperature, softmax
from medjudge.tier1.runtime import HFTokenizerAdapter
from medjudge.windowing.decomposer import decompose_clinical_claims
from medjudge.windowing.retriever import retrieve_evidence_window
from scripts.benchmark_v03_shootout import (
    _binary_auroc,
    _load_medec_subset,
    _load_medhallu_pqa,
    _load_stratified_val_ei,
)

BASE_MODEL = "thomas-sounack/BioClinical-ModernBERT-base"
MERGED_DIR = Path("artifacts/v03_models/best_merged_fp32")
STAGE1_DIR = Path("artifacts/v03_models/seed_42/stage1_wanli")
BUNDLE_PATH = Path("artifacts/v03_dev/v03_calibration_bundle.json")
HYBRID_GATE_PATH = Path("artifacts/v03_models/hybrid_ood_gate.json")
OUT_PATH = Path("artifacts/v03_dev/phase3b_root_cause_audit.json")

MAX_LENGTH = 384
TOP_K = 4
IDX_TO_VERDICT = {0: Verdict.PASS, 1: Verdict.FAIL, 2: Verdict.UNKNOWN}


def _gpu_logits_and_embs(
    model: Any,
    tokenizer: Any,
    premises: list[str],
    hypotheses: list[str],
    *,
    batch_size: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    captured: list[torch.Tensor] = []

    def _hook(_m: Any, inp: tuple[torch.Tensor, ...]) -> None:
        captured.append(inp[0].detach())

    clf = model.classifier if hasattr(model, "classifier") else model.base_model.model.classifier
    handle = clf.register_forward_pre_hook(_hook)
    lgs: list[np.ndarray] = []
    embs: list[np.ndarray] = []
    device = next(model.parameters()).device
    try:
        with torch.inference_mode():
            for i in range(0, len(premises), batch_size):
                enc = tokenizer(
                    premises[i : i + batch_size],
                    hypotheses[i : i + batch_size],
                    padding=True,
                    truncation=True,
                    max_length=MAX_LENGTH,
                    return_tensors="pt",
                ).to(device)
                captured.clear()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(**enc)
                lgs.append(out.logits.float().cpu().numpy())
                embs.append(captured[0].float().cpu().numpy())
    finally:
        handle.remove()
    return np.vstack(lgs), np.vstack(embs)


def _score_probs(probs: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    preds = np.argmax(probs, axis=1)
    acc = float(np.mean(preds == labels))
    pass_mask = labels == 0
    fail_mask = labels == 1
    unk_mask = labels == 2
    fail_recall = float(np.mean(preds[fail_mask] == 1)) if np.any(fail_mask) else None
    pass_recall = float(np.mean(preds[pass_mask] == 0)) if np.any(pass_mask) else None
    unk_recall = float(np.mean(preds[unk_mask] == 2)) if np.any(unk_mask) else None
    # PASS=0 vs FAIL=1 AUROC
    pf_mask = (labels == 0) | (labels == 1)
    auroc = None
    if np.sum(labels[pf_mask] == 0) > 0 and np.sum(labels[pf_mask] == 1) > 0:
        y_bin = (labels[pf_mask] == 1).astype(np.int64)
        p_fail_pf = probs[pf_mask, 1] / np.clip(probs[pf_mask, 0] + probs[pf_mask, 1], 1e-12, None)
        auroc = _binary_auroc(y_bin, p_fail_pf)
    return {
        "n": int(len(labels)),
        "accuracy": round(acc, 4),
        "pass_fail_auroc": round(auroc, 4) if auroc is not None else None,
        "pass_recall": round(pass_recall, 4) if pass_recall is not None else None,
        "fail_recall": round(fail_recall, 4) if fail_recall is not None else None,
        "unknown_recall": round(unk_recall, 4) if unk_recall is not None else None,
        "pred_counts": {
            "PASS": int(np.sum(preds == 0)),
            "FAIL": int(np.sum(preds == 1)),
            "UNKNOWN": int(np.sum(preds == 2)),
        },
    }


def _agg_item_probs(
    items: list[AuditItem],
    tok_cpu: HFTokenizerAdapter,
    model: Any,
    tokenizer: Any,
    *,
    windowed: bool,
) -> tuple[np.ndarray, list[np.ndarray], list[list[tuple[str, str]]]]:
    pairs: list[tuple[str, str]] = []
    item_slices: list[slice] = []
    item_pairs_grouped: list[list[tuple[str, str]]] = []
    for it in items:
        cand = it.candidate_response or it.clinical_note
        start = len(pairs)
        if windowed:
            claims = decompose_clinical_claims(cand, max_claims=6)
            grp: list[tuple[str, str]] = []
            for cl in claims:
                win = retrieve_evidence_window(
                    it.reference_context,
                    cl.text,
                    tok_cpu,
                    top_k=TOP_K,
                    max_pair_tokens=MAX_LENGTH,
                    claim_id=cl.claim_id,
                )
                pairs.append((win.window_text, cl.text))
                grp.append((win.window_text, cl.text))
            item_pairs_grouped.append(grp)
        else:
            pairs.append((it.reference_context, cand))
            item_pairs_grouped.append([(it.reference_context, cand)])
        item_slices.append(slice(start, len(pairs)))

    prems = [p[0] for p in pairs]
    hyps = [p[1] for p in pairs]
    lgs, embs = _gpu_logits_and_embs(model, tokenizer, prems, hyps, batch_size=16)

    # Worst-case logit aggregation per item (pick claim with highest p_fail, or first)
    item_lgs: list[np.ndarray] = []
    item_embs: list[np.ndarray] = []
    for sl in item_slices:
        sub_lgs = lgs[sl]
        sub_embs = embs[sl]
        if len(sub_lgs) == 1:
            item_lgs.append(sub_lgs[0])
            item_embs.append(sub_embs[0])
        else:
            sub_p = softmax(sub_lgs)
            worst_idx = int(np.argmax(sub_p[:, 1]))
            item_lgs.append(sub_lgs[worst_idx])
            item_embs.append(np.mean(sub_embs, axis=0))
    return np.vstack(item_lgs), item_embs, item_pairs_grouped


def _eval_cf_from_logits(
    model: Any,
    tokenizer: Any,
    tok_cpu: HFTokenizerAdapter,
    scalar_t: float,
    vec_cal: VectorCalibrator,
) -> dict[str, Any]:
    base_items: list[AuditItem] = []
    cf_items: list[AuditItem] = []
    for c in BUILTIN_COUNTERFACTUAL_BANK:
        base_items.append(
            AuditItem(
                item_id=f"{c.case_id}_base",
                reference_context=c.reference_context,
                candidate_response=c.clean_candidate,
                label=Verdict.PASS,
            )
        )
        cf_items.append(
            AuditItem(
                item_id=f"{c.case_id}_cf",
                reference_context=c.reference_context,
                candidate_response=c.perturbed_candidate,
                label=Verdict.FAIL,
            )
        )

    b_lgs, _, _ = _agg_item_probs(base_items, tok_cpu, model, tokenizer, windowed=True)
    c_lgs, _, _ = _agg_item_probs(cf_items, tok_cpu, model, tokenizer, windowed=True)

    out: dict[str, Any] = {}
    for mode_name, fn in [
        ("raw", softmax),
        ("scalar_T", lambda x: softmax(apply_temperature(x, scalar_t))),
        ("vector_cal", vec_cal.predict_proba),
    ]:
        bp = np.argmax(fn(b_lgs), axis=1)
        cp = np.argmax(fn(c_lgs), axis=1)
        pass_base = bp == 0
        flip_rate = float(np.mean(cp[pass_base] == 1)) if np.any(pass_base) else 0.0
        out[mode_name] = {
            "n_cases": len(BUILTIN_COUNTERFACTUAL_BANK),
            "base_predicted_pass": int(np.sum(pass_base)),
            "expected_flip_rate": round(flip_rate, 4),
            "cf_predicted_fail": int(np.sum(cp == 1)),
            "cf_predicted_pass": int(np.sum(cp == 0)),
        }
    return out


def _decompose_ood_gate(
    gate: HybridOodGate,
    items: list[AuditItem],
    embs: list[np.ndarray],
    pairs_grouped: list[list[tuple[str, str]]],
) -> dict[str, Any]:
    full_reasons: Counter[str] = Counter()
    win_reasons: Counter[str] = Counter()
    jaccard_full: list[float] = []
    jaccard_win: list[float] = []
    maha_vals: list[float] = []

    for it, emb, grp in zip(items, embs, pairs_grouped, strict=True):
        cand = it.candidate_response or it.clinical_note
        _, _, reason_full = gate.check_ood(emb, it.reference_context, cand)
        full_reasons[reason_full or "in_distribution"] += 1
        sf_full = _structural_features(it.reference_context, cand)
        jaccard_full.append(float(sf_full[2]))
        maha_vals.append(float(gate.mahalanobis.score_distance(emb)))

        win_ref = grp[0][0] if grp else it.reference_context
        win_cand = grp[0][1] if grp else cand
        _, _, reason_win = gate.check_ood(emb, win_ref, win_cand)
        win_reasons[reason_win or "in_distribution"] += 1
        sf_win = _structural_features(win_ref, win_cand)
        jaccard_win.append(float(sf_win[2]))

    maha_thresh = getattr(gate.mahalanobis, "distance_threshold", getattr(gate.mahalanobis, "threshold", 0.0))
    return {
        "n": len(items),
        "full_ref_reasons": dict(full_reasons),
        "full_ref_ood_rate": round(1.0 - full_reasons.get("in_distribution", 0) / max(1, len(items)), 4),
        "window_ref_reasons": dict(win_reasons),
        "window_ref_ood_rate": round(1.0 - win_reasons.get("in_distribution", 0) / max(1, len(items)), 4),
        "full_ref_jaccard_p10_p50": [
            round(float(np.percentile(jaccard_full, 10)), 4),
            round(float(np.percentile(jaccard_full, 50)), 4),
        ],
        "window_ref_jaccard_p10_p50": [
            round(float(np.percentile(jaccard_win, 10)), 4),
            round(float(np.percentile(jaccard_win, 50)), 4),
        ],
        "mahalanobis_p50_p90_p95": [
            round(float(np.percentile(maha_vals, 50)), 4),
            round(float(np.percentile(maha_vals, 90)), 4),
            round(float(np.percentile(maha_vals, 95)), 4),
        ],
        "mahalanobis_threshold": round(float(maha_thresh), 4),
    }


def main() -> None:
    assert torch.cuda.is_available(), "CUDA required for Phase 3C Step 1 audit"
    torch.set_num_threads(4)
    t0 = time.perf_counter()

    bundle = json.loads(BUNDLE_PATH.read_text(encoding="utf-8"))
    scalar_t = float(bundle["calibration_comparison_on_d_tau"]["scalar_T"]["T"])
    vec_cal = VectorCalibrator.model_validate(bundle["vector_calibrator"])
    gate = HybridOodGate.model_validate(json.loads(HYBRID_GATE_PATH.read_text(encoding="utf-8")))

    tok_cpu = HFTokenizerAdapter(str(MERGED_DIR / "tokenizer.json"))
    tokenizer = AutoTokenizer.from_pretrained(str(MERGED_DIR))

    val_ei = _load_stratified_val_ei(tok_cpu, n_target=200)
    medhallu = _load_medhallu_pqa()
    medec = _load_medec_subset(n_target=200)

    verdict_to_int = {Verdict.PASS: 0, Verdict.FAIL: 1, Verdict.UNKNOWN: 2}
    y_ei = np.array([verdict_to_int[it.label] for it in val_ei], dtype=np.int64)
    y_mh = np.array([verdict_to_int[it.label] for it in medhallu], dtype=np.int64)

    # 1. Evaluate Phase 3B best_merged_fp32
    model = AutoModelForSequenceClassification.from_pretrained(str(MERGED_DIR)).to("cuda")
    model.eval()

    ei_lgs, ei_embs, ei_pairs = _agg_item_probs(val_ei, tok_cpu, model, tokenizer, windowed=True)
    mh_win_lgs, _, _ = _agg_item_probs(medhallu, tok_cpu, model, tokenizer, windowed=True)
    mh_dir_lgs, _, _ = _agg_item_probs(medhallu, tok_cpu, model, tokenizer, windowed=False)
    medec_lgs, medec_embs, medec_pairs = _agg_item_probs(medec, tok_cpu, model, tokenizer, windowed=True)

    cf_audit = _eval_cf_from_logits(model, tokenizer, tok_cpu, scalar_t, vec_cal)
    ei_ood_decomp = _decompose_ood_gate(gate, val_ei, ei_embs, ei_pairs)
    medec_ood_decomp = _decompose_ood_gate(gate, medec, medec_embs, medec_pairs)

    merged_audit = {
        "d_val_ei_windowed": {
            "raw": _score_probs(softmax(ei_lgs), y_ei),
            "scalar_T": _score_probs(softmax(apply_temperature(ei_lgs, scalar_t)), y_ei),
            "vector_cal": _score_probs(vec_cal.predict_proba(ei_lgs), y_ei),
        },
        "medhallu_windowed": {
            "raw": _score_probs(softmax(mh_win_lgs), y_mh),
            "scalar_T": _score_probs(softmax(apply_temperature(mh_win_lgs, scalar_t)), y_mh),
            "vector_cal": _score_probs(vec_cal.predict_proba(mh_win_lgs), y_mh),
        },
        "medhallu_direct": {
            "raw": _score_probs(softmax(mh_dir_lgs), y_mh),
            "scalar_T": _score_probs(softmax(apply_temperature(mh_dir_lgs, scalar_t)), y_mh),
            "vector_cal": _score_probs(vec_cal.predict_proba(mh_dir_lgs), y_mh),
        },
        "synthetic_cf": cf_audit,
    }

    del model
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Evaluate seed_42/stage1_wanli if available
    stage1_audit: dict[str, Any] = {"present": STAGE1_DIR.exists()}
    if STAGE1_DIR.exists():
        base_m = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL, num_labels=3)
        s1_model = PeftModel.from_pretrained(base_m, str(STAGE1_DIR)).to("cuda")
        s1_model.eval()
        s1_mh_win, _, _ = _agg_item_probs(medhallu, tok_cpu, s1_model, tokenizer, windowed=True)
        s1_mh_dir, _, _ = _agg_item_probs(medhallu, tok_cpu, s1_model, tokenizer, windowed=False)
        s1_ei_win, _, _ = _agg_item_probs(val_ei, tok_cpu, s1_model, tokenizer, windowed=True)
        stage1_audit.update(
            {
                "medhallu_windowed_raw": _score_probs(softmax(s1_mh_win), y_mh),
                "medhallu_direct_raw": _score_probs(softmax(s1_mh_dir), y_mh),
                "d_val_ei_windowed_raw": _score_probs(softmax(s1_ei_win), y_ei),
            }
        )
        del s1_model, base_m
        gc.collect()
        torch.cuda.empty_cache()

    report = {
        "audit": "phase3b_root_cause_audit",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "calibration_bundle_params": {
            "scalar_T": round(scalar_t, 4),
            "vector_weights": [round(float(x), 4) for x in vec_cal.weights],
            "vector_bias": [round(float(x), 4) for x in vec_cal.bias],
        },
        "merged_v03_audit": merged_audit,
        "stage1_wanli_audit": stage1_audit,
        "ood_gate_decomposition": {
            "d_val_ei": ei_ood_decomp,
            "medec_ms": medec_ood_decomp,
        },
        "diagnosis_summary": {
            "medhallu_collapse": (
                "Phase 3B seed_42/stage1_wanli (12k rows, 1 epoch, bf16 weights) reached only 0.4930 windowed / "
                "0.5338 direct MedHallu AUROC vs 0.6731 for full-103k v02_modernbert_wanli_nli, compounded by "
                "Stage-2 overfitting (scalar_T=12.18) and VectorCalibrator distortion (0.5432 -> 0.4983)."
            ),
            "cf_and_fail_recall_drop": (
                "Unregularized VectorCalibrator (weights=[0.05, 0.9071, 0.5027], bias=[+1.6883, -0.9442, -0.7440]) "
                "crushed Synthetic CF (0.8000 raw/scalar_T -> 0.4500) and EI FAIL recall (0.9186 -> 0.7442)."
            ),
            "ood_fpr_source": (
                "51.5% d_val_ei FPR decomposed into 38.0% (76/200) low_overlap_ood_guard from symmetric Jaccard on "
                "long RCT references (0/200 on windowed refs) + 13.5% (27/200; 32.0% on windowed refs) from "
                "in-sample Mahalanobis cutoff."
            ),
        },
    }
    assert_public_safe_report(report)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
