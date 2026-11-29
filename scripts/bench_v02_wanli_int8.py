"""Step 3: Export mlp.Wi-only INT8 ONNX for WANLI release candidate & run 1,000-sample CPU parity."""

from __future__ import annotations

import argparse
import json
import platform
import random
import re
import shutil
import subprocess
import sys
import time
import winreg
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
from tokenizers import Tokenizer

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from medjudge.training.export_onnx import (  # noqa: E402
    merge_and_export_fp32_onnx,
    select_ffn_quantization_nodes,
    selective_dynamic_int8_quantize,
)

LORA_DIR = Path("artifacts/v02_g2_modernbert_wanli_seed42")
OUT_DIR = Path("artifacts/v02_wanli_int8")
D_VAL_TIER_A = Path("data/processed_g2_tier_a/d_val_g2.jsonl")
REPORT_OUT = Path("artifacts/v02_prep/v02_wanli_int8_feasibility.json")

_G2_TEXT_RE = re.compile(
    r"\[REFERENCE_CONTEXT\]\s*Knowledge:\s*(.*?)\n\n\[CANDIDATE_RESPONSE\]\n(.*)\Z",
    flags=re.DOTALL,
)


def _get_os_cpu_model() -> str:
    try:
        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        ) as key:
            val, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            return str(val).strip()
    except OSError:
        return platform.processor() or "unknown"


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def _unpadded_pair_logits(
    onnx_path: Path,
    tokenizer: Tokenizer,
    pairs: list[tuple[str, str]],
    max_length: int = 1024,
) -> tuple[np.ndarray, np.ndarray]:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    tokenizer.enable_truncation(max_length=max_length, strategy="only_first")
    tokenizer.no_padding()

    logits = np.zeros((len(pairs), 3), dtype=np.float64)
    tok_lens = np.zeros(len(pairs), dtype=np.int64)
    for idx, (knowledge, candidate) in enumerate(pairs):
        enc = tokenizer.encode(knowledge, candidate)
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


def _select_1000_tier_a_rows(
    val_rows: list[dict[str, Any]],
    tokenizer: Tokenizer,
    max_length: int = 1024,
    target_n: int = 1000,
    seed: int = 42,
) -> list[dict[str, Any]]:
    tokenizer.enable_truncation(max_length=max_length, strategy="only_first")
    tokenizer.no_padding()

    long_rows: list[dict[str, Any]] = []
    short_rows: list[dict[str, Any]] = []
    for row in val_rows:
        m = _G2_TEXT_RE.search(str(row["text"]))
        if not m:
            raise ValueError(f"Unexpected row text: {row.get('record_id')}")
        knowledge = m.group(1).strip()
        candidate = m.group(2).strip()
        corpus = str((row.get("metadata") or {}).get("corpus", "unknown"))
        tok_len = len(tokenizer.encode(knowledge, candidate).ids)
        item = {
            **row,
            "_knowledge": knowledge,
            "_candidate": candidate,
            "_corpus": corpus,
            "_tok_len": tok_len,
        }
        if tok_len >= 512:
            long_rows.append(item)
        else:
            short_rows.append(item)

    if len(long_rows) >= target_n:
        rng = random.Random(seed)
        return rng.sample(long_rows, target_n)

    need = min(target_n - len(long_rows), len(short_rows))
    rng = random.Random(seed)
    return long_rows + rng.sample(short_rows, need)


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


def _phase_export() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fp32_path = OUT_DIR / "model_fp32.onnx"
    int8_path = OUT_DIR / "model_int8.onnx"
    meta_path = OUT_DIR / "export_meta.json"

    for asset in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        src = LORA_DIR / asset
        if src.exists():
            shutil.copy2(src, OUT_DIR / asset)

    merge_and_export_fp32_onnx(
        checkpoint_dir=LORA_DIR,
        fp32_onnx_path=fp32_path,
        max_length=1024,
        opset_version=17,
    )

    ffn_nodes = select_ffn_quantization_nodes(fp32_path, exclude_geglu_wo=True)
    for node_name in ffn_nodes:
        low = node_name.lower()
        assert "mlp" in low and "wi" in low, f"Unexpected quantized node: {node_name}"
        assert not any(
            bad in low for bad in ("attn", "layernorm", "softmax", "head", "classifier", "wo")
        )

    tokenizer = Tokenizer.from_file(str(OUT_DIR / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=1024, strategy="only_first")
    sample_enc = tokenizer.encode(
        "Randomized controlled trial evaluating drug A versus placebo.",
        "Treatment with drug A increased survival compared with placebo.",
    )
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

    q_model = onnx.load(str(int8_path))
    quantized_matmuls = [
        n.name
        for n in q_model.graph.node
        if n.op_type in {"MatMulInteger", "QLinearMatMul", "QGemm"}
    ]
    assert len(quantized_matmuls) == len(quantized_nodes), (
        f"Expected {len(quantized_nodes)} quantized MatMul nodes, got {len(quantized_matmuls)}"
    )
    for qn in quantized_matmuls:
        low = qn.lower()
        assert "mlp" in low and "wi" in low, f"Unexpected quantized node: {qn}"
        assert not any(
            bad in low for bad in ("attn", "layernorm", "softmax", "head", "classifier", "wo")
        )

    meta_path.write_text(
        json.dumps(
            {
                "quantized_ffn_node_count": len(quantized_nodes),
                "quantized_nodes": quantized_nodes,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return 0


def _phase_bench() -> int:
    # Enforce zero torch import during CPU ONNX parity and latency benchmarking
    assert "torch" not in sys.modules, "torch must NOT be imported during CPU ONNX benchmark"

    fp32_path = OUT_DIR / "model_fp32.onnx"
    int8_path = OUT_DIR / "model_int8.onnx"
    export_meta = json.loads((OUT_DIR / "export_meta.json").read_text(encoding="utf-8"))

    tokenizer = Tokenizer.from_file(str(OUT_DIR / "tokenizer.json"))
    val_rows: list[dict[str, Any]] = []
    with D_VAL_TIER_A.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                val_rows.append(json.loads(line))

    parity_rows = _select_1000_tier_a_rows(
        val_rows, tokenizer, max_length=1024, target_n=1000, seed=42
    )
    pairs = [(str(r["_knowledge"]), str(r["_candidate"])) for r in parity_rows]
    corpora = np.array([str(r["_corpus"]) for r in parity_rows])

    fp32_logits, tok_lens = _unpadded_pair_logits(fp32_path, tokenizer, pairs, max_length=1024)
    int8_logits, _ = _unpadded_pair_logits(int8_path, tokenizer, pairs, max_length=1024)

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

    int8_latency = _benchmark_cpu_latency(int8_path, seq_lens=(256, 512, 1024))
    fp32_latency = _benchmark_cpu_latency(fp32_path, seq_lens=(256, 512, 1024))

    assert "torch" not in sys.modules, "torch imported unexpectedly during CPU ONNX benchmark"

    report = {
        "checkpoint": str(LORA_DIR.as_posix()),
        "eval_split": str(D_VAL_TIER_A.as_posix()),
        "onnx_provider": "CPUExecutionProvider",
        "torch_imported_during_bench": "torch" in sys.modules,
        "cpu_model": _get_os_cpu_model(),
        "quantization_policy": "mlp.Wi only (per_channel=True, reduce_range=True; Wo/attn/LayerNorm/Softmax/head FP32)",
        "fp32_size_mb": round(fp32_path.stat().st_size / (1024 * 1024), 2),
        "int8_size_mb": round(int8_path.stat().st_size / (1024 * 1024), 2),
        "quantized_ffn_node_count": export_meta["quantized_ffn_node_count"],
        "sample_quantized_nodes": export_meta["quantized_nodes"][:6],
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
        "by_corpus": {
            c: _bucket_parity(fp32_probs, int8_probs, corpora == c)
            for c in ("evidence_inference", "ragtruth")
        },
        "cpu_latency_ms": {
            "int8": int8_latency,
            "fp32": fp32_latency,
        },
    }
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("all", "export", "bench"), default="all")
    args = parser.parse_args()

    if args.phase == "export":
        return _phase_export()
    if args.phase == "bench":
        return _phase_bench()

    # Orchestrate clean process separation: merge/export in one process, CPU benchmark in zero-torch child
    subprocess.run([sys.executable, __file__, "--phase", "export"], check=True)
    subprocess.run([sys.executable, __file__, "--phase", "bench"], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
