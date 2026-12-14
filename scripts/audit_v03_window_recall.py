"""Step 2: Audit BM25 window retrieval recall & latency/AUROC Pareto across (256/384, top_k=3..5).

Strictly non-confirmatory: reads ONLY d_val_g2.jsonl, d_val.jsonl (MedHallu pqa_labeled),
and data/raw/evidence_inference/master.zip.
"""

from __future__ import annotations

import csv
import gc
import io
import json
import re
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from medjudge.audit.adapters import AuditItem, WindowedOnnxAdapter
from medjudge.audit.manifest import assert_public_safe_report
from medjudge.tier1.calibration import CalibrationManifest
from medjudge.tier1.runtime import HFTokenizerAdapter, Tier1ONNXClassifier
from medjudge.windowing.decomposer import decompose_clinical_claims
from medjudge.windowing.retriever import retrieve_evidence_window
from scripts.benchmark_v03_shootout import (
    BEST_LORA_DIR,
    ONNX_MODEL_PATH,
    STAGE1_BASE_DIR,
    TOKENIZER_PATH,
    _load_medhallu_pqa,
    _load_stratified_val_ei,
    _score_predictions,
    _TorchWindowedEncoderAdapter,
)

EI_ZIP_PATH = Path("data/raw/evidence_inference/master.zip")
D_VAL_G2_PATH = Path("data/processed_g2_tier_a/d_val_g2.jsonl")
OUT_PATH = Path("artifacts/v03_dev/window_recall_audit.json")

CONFIGS: tuple[tuple[int, int], ...] = (
    (256, 3),
    (256, 4),
    (384, 4),
    (384, 5),
)


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9.\-%<>=]+", " ", s.lower())).strip()


def _load_prompt_id_map() -> dict[str, str]:
    out: dict[str, str] = {}
    with D_VAL_G2_PATH.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            obj = json.loads(line)
            meta = obj.get("metadata") or {}
            if meta.get("corpus") == "evidence_inference":
                out[str(obj["record_id"])] = str(meta.get("prompt_id", "")).strip()
    return out


def _load_gold_annotations_by_prompt() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    with zipfile.ZipFile(EI_ZIP_PATH) as zf:
        with zf.open("evidence-inference-master/annotations/annotations_merged.csv") as fh:
            for row in csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8")):
                pid = str(row.get("PromptID", "")).strip()
                ann = str(row.get("Annotations", "") or "").strip()
                if pid and ann:
                    out.setdefault(pid, []).append(ann)
    return out


def _measure_gold_recall(
    ei_items: list[AuditItem],
    pid_map: dict[str, str],
    gold_anns: dict[str, list[str]],
    tok: HFTokenizerAdapter,
    *,
    max_pair_tokens: int,
    top_k: int,
) -> dict[str, Any]:
    sub_hits_all: list[bool] = []
    ov_hits_all: list[bool] = []
    sub_hits_le: list[bool] = []
    ov_hits_le: list[bool] = []
    sub_hits_gt: list[bool] = []
    ov_hits_gt: list[bool] = []
    tok_counts: list[int] = []

    for it in ei_items:
        pid = pid_map.get(it.item_id, "")
        spans = gold_anns.get(pid, [])
        if not spans:
            continue
        claims = decompose_clinical_claims(it.candidate_response, max_claims=6)
        windows = [
            retrieve_evidence_window(
                it.reference_context,
                cl.text,
                tok,
                top_k=top_k,
                max_pair_tokens=max_pair_tokens,
                claim_id=cl.claim_id,
            )
            for cl in claims
        ]
        combined_win = " ".join(w.window_text for w in windows)
        if windows:
            tok_counts.extend(w.pair_token_count for w in windows)
        norm_win = _norm_text(combined_win)
        win_tokens = set(norm_win.split())

        sub_hit = False
        ov_hit = False
        for sp in spans:
            norm_sp = _norm_text(sp)
            if not norm_sp:
                continue
            if norm_sp in norm_win:
                sub_hit = True
            sp_toks = set(norm_sp.split())
            if sp_toks and (len(sp_toks & win_tokens) / len(sp_toks)) >= 0.50:
                ov_hit = True

        sub_hits_all.append(sub_hit)
        ov_hits_all.append(ov_hit)
        if bool((it.metadata or {}).get("gt_1024")):
            sub_hits_gt.append(sub_hit)
            ov_hits_gt.append(ov_hit)
        else:
            sub_hits_le.append(sub_hit)
            ov_hits_le.append(ov_hit)

    return {
        "n_items": len(sub_hits_all),
        "substring_recall_overall": round(float(np.mean(sub_hits_all)), 4) if sub_hits_all else 0.0,
        "token_overlap_50_recall_overall": round(float(np.mean(ov_hits_all)), 4) if ov_hits_all else 0.0,
        "substring_recall_le_1024": round(float(np.mean(sub_hits_le)), 4) if sub_hits_le else 0.0,
        "token_overlap_50_recall_le_1024": round(float(np.mean(ov_hits_le)), 4) if ov_hits_le else 0.0,
        "substring_recall_gt_1024": round(float(np.mean(sub_hits_gt)), 4) if sub_hits_gt else 0.0,
        "token_overlap_50_recall_gt_1024": round(float(np.mean(ov_hits_gt)), 4) if ov_hits_gt else 0.0,
        "mean_pair_tokens": round(float(np.mean(tok_counts)), 1) if tok_counts else 0.0,
        "max_pair_tokens_observed": int(max(tok_counts)) if tok_counts else 0,
    }


def main() -> int:
    tok = HFTokenizerAdapter(TOKENIZER_PATH)
    ei_items = _load_stratified_val_ei(tok, n_target=200)
    mh_items = _load_medhallu_pqa()
    pid_map = _load_prompt_id_map()
    gold_anns = _load_gold_annotations_by_prompt()

    clf_cpu = Tier1ONNXClassifier(
        ONNX_MODEL_PATH,
        TOKENIZER_PATH,
        calibration_manifest=CalibrationManifest(temperature=1.312536),
        max_length=1024,
        device="cpu",
    )

    import torch  # noqa: PLC0415
    from peft import PeftModel  # noqa: PLC0415
    from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: PLC0415

    device = "cuda" if torch.cuda.is_available() else "cpu"
    base_tok = AutoTokenizer.from_pretrained(str(STAGE1_BASE_DIR))
    base_mod = AutoModelForSequenceClassification.from_pretrained(
        str(STAGE1_BASE_DIR), torch_dtype=torch.bfloat16
    )
    gpu_mod = PeftModel.from_pretrained(base_mod, str(BEST_LORA_DIR)).merge_and_unload().to(device)

    results: list[dict[str, Any]] = []
    for max_tok, top_k in CONFIGS:
        recall_stats = _measure_gold_recall(
            ei_items, pid_map, gold_anns, tok, max_pair_tokens=max_tok, top_k=top_k
        )

        # CPU batched ONNX
        ad_cpu = WindowedOnnxAdapter(
            clf_cpu,
            name=f"win_cpu_{max_tok}_k{top_k}",
            top_k=top_k,
            max_pair_tokens=max_tok,
        )
        t0 = time.perf_counter()
        ei_preds_cpu = ad_cpu.predict_batch(ei_items)
        cpu_ms_ei = ((time.perf_counter() - t0) * 1000.0) / len(ei_items)
        mh_preds_cpu = ad_cpu.predict_batch(mh_items)

        ei_metrics = _score_predictions(ei_items, ei_preds_cpu)
        mh_metrics = _score_predictions(mh_items, mh_preds_cpu)

        # GPU bf16 CUDA latency check
        ad_gpu = _TorchWindowedEncoderAdapter(
            f"win_gpu_{max_tok}_k{top_k}",
            gpu_mod,
            base_tok,
            max_pair_tokens=max_tok,
            top_k=top_k,
            batch_size=16,
            temperature=1.312536,
        )
        t1 = time.perf_counter()
        _ = ad_gpu.predict_batch(ei_items)
        gpu_ms_ei = ((time.perf_counter() - t1) * 1000.0) / len(ei_items)
        print(
            f"[config max_tok={max_tok} k={top_k}] ov_rec={recall_stats['token_overlap_50_recall_overall']} "
            f"cpu_ms={cpu_ms_ei:.1f} gpu_ms={gpu_ms_ei:.1f} ei_auroc={ei_metrics['pass_fail_auroc']}",
            flush=True,
        )

        results.append(
            {
                "max_pair_tokens": max_tok,
                "top_k": top_k,
                "gold_evidence_recall": recall_stats,
                "cpu_onnx_ms_per_item": round(cpu_ms_ei, 2),
                "gpu_bf16_ms_per_item": round(gpu_ms_ei, 2),
                "d_val_ei_n200": {
                    "pass_fail_auroc": ei_metrics["pass_fail_auroc"],
                    "raw_fail_recall": ei_metrics["raw_fail_recall"],
                    "macro_f1_3class": ei_metrics["macro_f1_3class"],
                },
                "medhallu_pqa_labeled_n212": {
                    "pass_fail_auroc": mh_metrics["pass_fail_auroc"],
                    "raw_fail_recall": mh_metrics["raw_fail_recall"],
                    "macro_f1_3class": mh_metrics["macro_f1_3class"],
                },
            }
        )

    del gpu_mod, base_mod
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Select Pareto winner: highest token_overlap_50_recall meeting gpu<=60ms and cpu<=550ms
    eligible = [
        r
        for r in results
        if r["gpu_bf16_ms_per_item"] <= 60.0 and r["cpu_onnx_ms_per_item"] <= 550.0
    ]
    pool = eligible if eligible else results
    best = max(
        pool,
        key=lambda r: (
            r["gold_evidence_recall"]["token_overlap_50_recall_overall"],
            r["d_val_ei_n200"]["pass_fail_auroc"] or 0.0,
        ),
    )

    report = {
        "phase": "v0.3.0_phase3a_window_recall_audit",
        "non_confirmatory_only": True,
        "configs": results,
        "recommended_pareto_config": {
            "max_pair_tokens": best["max_pair_tokens"],
            "top_k": best["top_k"],
            "token_overlap_50_recall_overall": best["gold_evidence_recall"][
                "token_overlap_50_recall_overall"
            ],
            "substring_recall_overall": best["gold_evidence_recall"]["substring_recall_overall"],
            "cpu_onnx_ms_per_item": best["cpu_onnx_ms_per_item"],
            "gpu_bf16_ms_per_item": best["gpu_bf16_ms_per_item"],
        },
    }
    assert_public_safe_report(report)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"Saved {OUT_PATH}; recommended=({best['max_pair_tokens']}, k={best['top_k']}) "
        f"ov_recall={best['gold_evidence_recall']['token_overlap_50_recall_overall']} "
        f"cpu_ms={best['cpu_onnx_ms_per_item']} gpu_ms={best['gpu_bf16_ms_per_item']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
