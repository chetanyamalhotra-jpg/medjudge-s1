"""Merge best v0.2 LoRA seed, export FP32 ONNX (opset>=17), selective mlp.Wi INT8 quantize, & 1,000-sample parity."""

from __future__ import annotations

import json
import random
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
from tokenizers import Tokenizer

from medjudge.training.export_onnx import (
    merge_and_export_fp32_onnx,
    select_ffn_quantization_nodes,
    selective_dynamic_int8_quantize,
)

LORA_DIR = Path("artifacts/v02_bioclinical_lora")
OUT_DIR = Path("artifacts/v02_bioclinical_int8")
D_VAL_V2 = Path("data/processed_v2/d_val_v2.jsonl")
PARITY_REPORT_PATH = OUT_DIR / "parity_1000_report.json"


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def _unpadded_single_item_logits(
    onnx_path: Path,
    tokenizer: Tokenizer,
    texts: list[str],
    max_length: int = 1024,
) -> tuple[np.ndarray, np.ndarray]:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    tokenizer.enable_truncation(max_length=max_length)
    tokenizer.no_padding()

    logits = np.zeros((len(texts), 3), dtype=np.float64)
    tok_lens = np.zeros(len(texts), dtype=np.int64)
    for idx, text in enumerate(texts):
        enc = tokenizer.encode(text)
        tok_lens[idx] = len(enc.ids)
        feeds = {
            "input_ids": np.array([enc.ids], dtype=np.int64),
            "attention_mask": np.array([enc.attention_mask], dtype=np.int64),
        }
        logits[idx] = np.asarray(sess.run(None, feeds)[0][0], dtype=np.float64)
    return logits, tok_lens


def _benchmark_cpu_latency(
    onnx_path: Path, seq_lens: tuple[int, ...] = (256, 512, 1024)
) -> dict[str, dict[str, float]]:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    results: dict[str, dict[str, float]] = {}
    for seq_len in seq_lens:
        ids = np.ones((1, seq_len), dtype=np.int64)
        mask = np.ones((1, seq_len), dtype=np.int64)
        feeds = {"input_ids": ids, "attention_mask": mask}
        for _ in range(5):
            sess.run(None, feeds)
        times_ms: list[float] = []
        for _ in range(20):
            t0 = time.perf_counter()
            sess.run(None, feeds)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        arr = np.array(times_ms, dtype=np.float64)
        results[str(seq_len)] = {
            "p50_ms": round(float(np.percentile(arr, 50)), 2),
            "p95_ms": round(float(np.percentile(arr, 95)), 2),
        }
    return results


def _select_1000_parity_rows(
    val_rows: list[dict[str, Any]],
    tokenizer: Tokenizer,
    max_length: int = 1024,
    target_n: int = 1000,
    seed: int = 42,
) -> list[dict[str, Any]]:
    tokenizer.enable_truncation(max_length=max_length)
    tokenizer.no_padding()

    priority: list[dict[str, Any]] = []
    remainder: list[dict[str, Any]] = []
    for row in val_rows:
        domain = str((row.get("metadata") or {}).get("domain", ""))
        tok_len = len(tokenizer.encode(str(row["text"])).ids)
        enriched = {**row, "_tok_len": tok_len, "_domain": domain}
        if tok_len >= 512 or domain in {"s2_hedging_uncertainty", "s3_context_seeking"}:
            priority.append(enriched)
        else:
            remainder.append(enriched)

    if len(priority) >= target_n:
        return priority[:target_n]

    need = min(target_n - len(priority), len(remainder))
    rng = random.Random(seed)
    chosen_rem = rng.sample(remainder, need)
    combined = priority + chosen_rem
    return combined


def _bucket_parity(
    fp32_probs: np.ndarray,
    int8_probs: np.ndarray,
    mask: np.ndarray,
) -> dict[str, Any]:
    if not np.any(mask):
        return {"n": 0}
    p_fp32 = fp32_probs[mask]
    p_int8 = int8_probs[mask]
    agree = np.argmax(p_fp32, axis=-1) == np.argmax(p_int8, axis=-1)
    abs_diff = np.abs(p_fp32 - p_int8)
    return {
        "n": int(np.sum(mask)),
        "argmax_agreement_count": int(np.sum(agree)),
        "argmax_agreement_pct": round(100.0 * float(np.mean(agree)), 2),
        "mean_abs_prob_drift": round(float(np.mean(abs_diff)), 6),
        "max_abs_prob_drift": round(float(np.max(abs_diff)), 6),
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fp32_path = OUT_DIR / "model_fp32.onnx"
    int8_path = OUT_DIR / "model_int8.onnx"

    for asset in ("tokenizer.json", "tokenizer_config.json"):
        src = LORA_DIR / asset
        if src.exists():
            shutil.copy2(src, OUT_DIR / asset)

    # 1. Merge best LoRA weights & export FP32 ONNX (opset >= 17, <1e-4 parity vs PyTorch)
    merge_and_export_fp32_onnx(
        checkpoint_dir=LORA_DIR,
        fp32_onnx_path=fp32_path,
        max_length=1024,
        opset_version=17,
    )

    # 2. Selective dynamic INT8 quantization (mlp.Wi ONLY)
    ffn_nodes = select_ffn_quantization_nodes(fp32_path, exclude_geglu_wo=True)
    for node_name in ffn_nodes:
        low = node_name.lower()
        assert "mlp" in low and "wi" in low, f"Unexpected quantized node: {node_name}"
        assert not any(bad in low for bad in ("attn", "layernorm", "softmax", "head", "classifier", "wo"))

    tokenizer = Tokenizer.from_file(str(OUT_DIR / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=1024)
    sample_enc = tokenizer.encode("Reference context supports the stated dose reduction.")
    sample_feeds = {
        "input_ids": np.array([sample_enc.ids], dtype=np.int64),
        "attention_mask": np.array([sample_enc.attention_mask], dtype=np.int64),
    }

    _, quantized_nodes = selective_dynamic_int8_quantize(
        fp32_onnx_path=fp32_path,
        int8_onnx_path=int8_path,
        per_channel=True,
        reduce_range=True,
        use_pre_process=True,
        exclude_geglu_wo=True,
        sample_feeds=sample_feeds,
        parity_tol=0.6,
    )

    # Verify ONNX graph invariants after quantization
    q_model = onnx.load(str(int8_path))
    quantized_matmuls = [
        n.name for n in q_model.graph.node if n.op_type in {"MatMulInteger", "QLinearMatMul", "QGemm"}
    ]
    assert len(quantized_matmuls) == len(quantized_nodes), (
        f"Expected {len(quantized_nodes)} quantized MatMul nodes, got {len(quantized_matmuls)}"
    )
    for qn in quantized_matmuls:
        low = qn.lower()
        assert "mlp" in low and "wi" in low, f"Unexpected quantized node: {qn}"
        assert not any(bad in low for bad in ("attn", "layernorm", "softmax", "head", "classifier", "wo"))

    # 3. 1,000-sample unpadded single-item parity check on d_val_v2.jsonl
    val_rows = [json.loads(line) for line in D_VAL_V2.open("r", encoding="utf-8") if line.strip()]
    parity_rows = _select_1000_parity_rows(val_rows, tokenizer, max_length=1024, target_n=1000, seed=42)
    texts = [str(r["text"]) for r in parity_rows]
    domains = np.array([str(r["_domain"]) for r in parity_rows])

    fp32_logits, tok_lens = _unpadded_single_item_logits(fp32_path, tokenizer, texts, max_length=1024)
    int8_logits, _ = _unpadded_single_item_logits(int8_path, tokenizer, texts, max_length=1024)

    fp32_probs = _softmax(fp32_logits)
    int8_probs = _softmax(int8_logits)

    agree = np.argmax(fp32_probs, axis=-1) == np.argmax(int8_probs, axis=-1)
    agree_count = int(np.sum(agree))
    agree_pct = 100.0 * float(np.mean(agree))
    abs_prob_diff = np.abs(fp32_probs - int8_probs)
    mean_prob_drift = float(np.mean(abs_prob_diff))
    max_prob_drift = float(np.max(abs_prob_diff))
    max_logit_drift = float(np.max(np.abs(fp32_logits - int8_logits)))

    gate_passed = bool(agree_count >= 995 and mean_prob_drift < 0.01)
    latency = _benchmark_cpu_latency(int8_path, seq_lens=(256, 512, 1024))

    report = {
        "fp32_size_mb": round(fp32_path.stat().st_size / (1024 * 1024), 2),
        "int8_size_mb": round(int8_path.stat().st_size / (1024 * 1024), 2),
        "quantized_ffn_node_count": len(quantized_nodes),
        "sample_quantized_nodes": quantized_nodes[:6],
        "n_parity_samples": len(parity_rows),
        "argmax_agreement_count": agree_count,
        "argmax_agreement_pct": round(agree_pct, 2),
        "mean_abs_prob_drift": round(mean_prob_drift, 6),
        "max_abs_prob_drift": round(max_prob_drift, 6),
        "max_abs_logit_drift": round(max_logit_drift, 6),
        "gate_thresholds": {"min_argmax_agreement_count": 995, "max_mean_abs_prob_drift": 0.01},
        "gate_passed": gate_passed,
        "by_token_length_bucket": {
            "<=256": _bucket_parity(fp32_probs, int8_probs, tok_lens <= 256),
            "257-512": _bucket_parity(fp32_probs, int8_probs, (tok_lens >= 257) & (tok_lens <= 512)),
            "513-1024": _bucket_parity(fp32_probs, int8_probs, tok_lens >= 513),
        },
        "by_domain": {
            dom: _bucket_parity(fp32_probs, int8_probs, domains == dom)
            for dom in ("grounding", "s2_hedging_uncertainty", "s3_context_seeking")
        },
        "cpu_latency_ms": latency,
    }
    PARITY_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    assert gate_passed, (
        f"1,000-sample parity gate failed: agree={agree_count}/1000, mean_prob_drift={mean_prob_drift:.6f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
