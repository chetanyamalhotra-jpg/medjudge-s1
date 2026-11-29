"""Step 1 Fail-Fast Gate: Merge DeBERTa-v3 NLI adapter, export ONNX, quantize INT8, and CPU benchmark."""

from __future__ import annotations

import argparse
import inspect
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

MODEL_ID = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
ADAPTER_DIR = Path("artifacts/v02_nli_probe_deberta")
ONNX_DIR = Path("artifacts/v02_nli_probe_deberta_onnx")
D_VAL_V2 = Path("data/processed_v2/d_val_v2.jsonl")
REPORT_OUT = Path("artifacts/v02_prep/deberta_onnx_feasibility.json")
FEEDS_CACHE = ONNX_DIR / "_val200_feeds.npz"

LATENCY_CEILING_512_MS = 1500.0
_TEXT_RE = re.compile(
    r"\[REFERENCE_CONTEXT\]\s*Question:\s*(.*?)\nKnowledge:\s*(.*?)\n\n\[CANDIDATE_RESPONSE\]\n(.*)\Z",
    flags=re.DOTALL,
)


def _select_deberta_ffn_nodes(onnx_path: Path) -> tuple[list[str], int]:
    import onnx  # noqa: PLC0415

    model = onnx.load(str(onnx_path))
    ffn_nodes: list[str] = []
    total_mm = 0
    excluded_keys = ("attention", "query", "key", "value", "layernorm", "softmax", "classifier", "pooler")
    for node in model.graph.node:
        if node.op_type not in {"MatMul", "Gemm"}:
            continue
        total_mm += 1
        if not node.name:
            continue
        lower = node.name.lower()
        if any(k in lower for k in excluded_keys):
            continue
        if "intermediate" in lower or "/output/dense" in lower or ".output.dense" in lower:
            ffn_nodes.append(node.name)
    return ffn_nodes, total_mm


def _prepare_and_export() -> dict[str, Any]:
    import onnxruntime as ort  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from onnxruntime.quantization import QuantType, quantize_dynamic  # noqa: PLC0415
    from peft import PeftModel  # noqa: PLC0415
    from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: PLC0415

    ONNX_DIR.mkdir(parents=True, exist_ok=True)
    fp32_path = ONNX_DIR / "model_fp32.onnx"
    int8_full_path = ONNX_DIR / "model_int8_full.onnx"
    int8_ffn_path = ONNX_DIR / "model_int8_ffn.onnx"

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    base_model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID, dtype=torch.float32)
    peft_model = PeftModel.from_pretrained(base_model, str(ADAPTER_DIR))
    merged = peft_model.merge_and_unload()
    merged.eval()
    merged.cpu()

    # Load 200 d_val_v2 grounding items
    items: list[tuple[str, str]] = []
    with D_VAL_V2.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            obj = json.loads(line)
            if (obj.get("metadata") or {}).get("domain") != "grounding":
                continue
            m = _TEXT_RE.search(str(obj["text"]))
            if not m:
                continue
            items.append((m.group(2).strip(), m.group(3).strip()))
            if len(items) >= 200:
                break

    enc200 = tokenizer(
        [x[0] for x in items],
        [x[1] for x in items],
        padding=True,
        truncation="only_first",
        max_length=512,
        return_tensors="np",
    )
    sample_enc = tokenizer(
        items[0][0],
        items[0][1],
        truncation="only_first",
        max_length=256,
        return_tensors="pt",
    )
    in_ids = sample_enc["input_ids"]
    attn = sample_enc["attention_mask"]
    tok_type = sample_enc.get("token_type_ids")
    has_tok_type = tok_type is not None

    with torch.no_grad():
        if has_tok_type:
            ref_logits = merged(
                input_ids=in_ids, attention_mask=attn, token_type_ids=tok_type
            ).logits.cpu().numpy()
        else:
            ref_logits = merged(input_ids=in_ids, attention_mask=attn).logits.cpu().numpy()

    input_names = ["input_ids", "attention_mask"] + (["token_type_ids"] if has_tok_type else [])
    dynamic_axes = {
        "input_ids": {0: "batch_size", 1: "seq_len"},
        "attention_mask": {0: "batch_size", 1: "seq_len"},
        "logits": {0: "batch_size"},
    }
    if has_tok_type:
        dynamic_axes["token_type_ids"] = {0: "batch_size", 1: "seq_len"}

    export_sig = inspect.signature(torch.onnx.export)
    export_kwargs: dict[str, Any] = {
        "input_names": input_names,
        "output_names": ["logits"],
        "dynamic_axes": dynamic_axes,
        "opset_version": 17,
        "do_constant_folding": True,
    }
    if "dynamo" in export_sig.parameters:
        export_kwargs["dynamo"] = False

    inputs_tuple = (in_ids, attn, tok_type) if has_tok_type else (in_ids, attn)
    t_exp = time.perf_counter()
    torch.onnx.export(merged, inputs_tuple, str(fp32_path), **export_kwargs)
    export_sec = round(time.perf_counter() - t_exp, 2)

    fp32_sess = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    active_input_names = [inp.name for inp in fp32_sess.get_inputs()]
    ort_sample_feed: dict[str, np.ndarray] = {
        "input_ids": in_ids.cpu().numpy().astype(np.int64),
        "attention_mask": attn.cpu().numpy().astype(np.int64),
    }
    if "token_type_ids" in active_input_names and has_tok_type:
        ort_sample_feed["token_type_ids"] = tok_type.cpu().numpy().astype(np.int64)
    ort_ref = np.asarray(fp32_sess.run(None, ort_sample_feed)[0], dtype=np.float64)
    torch_vs_fp32_max_abs = float(np.max(np.abs(ref_logits.astype(np.float64) - ort_ref)))
    if torch_vs_fp32_max_abs > 1e-3:
        raise AssertionError(f"PyTorch vs FP32 ONNX logit diff too large: {torch_vs_fp32_max_abs:.6f}")

    # Verify dynamic sequence length parity at max_length=512 as well
    enc_512 = tokenizer(
        items[1][0],
        items[1][1],
        padding="max_length",
        truncation="only_first",
        max_length=512,
        return_tensors="pt",
    )
    with torch.no_grad():
        kw_512 = {
            k: enc_512[k]
            for k in ("input_ids", "attention_mask", "token_type_ids")
            if k in enc_512
        }
        ref_512 = merged(**kw_512).logits.cpu().numpy().astype(np.float64)
    feed_512 = {k: enc_512[k].cpu().numpy().astype(np.int64) for k in active_input_names}
    ort_512 = np.asarray(fp32_sess.run(None, feed_512)[0], dtype=np.float64)
    dyn_512_diff = float(np.max(np.abs(ref_512 - ort_512)))
    if dyn_512_diff > 1e-3:
        raise AssertionError(f"Dynamic seq_len=512 ONNX parity failed: diff={dyn_512_diff:.6f}")

    # Quantize 1: Full dynamic INT8
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_full_path),
        op_types_to_quantize=["MatMul", "Gemm"],
        per_channel=True,
        reduce_range=False,
        weight_type=QuantType.QInt8,
    )

    # Quantize 2: Selective FFN-only INT8
    ffn_nodes, total_mm = _select_deberta_ffn_nodes(fp32_path)
    if not ffn_nodes:
        raise ValueError("No eligible DeBERTa FFN MatMul/Gemm nodes matched selective pattern.")
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_ffn_path),
        op_types_to_quantize=["MatMul", "Gemm"],
        per_channel=True,
        reduce_range=False,
        weight_type=QuantType.QInt8,
        nodes_to_quantize=ffn_nodes,
    )

    np.savez(
        FEEDS_CACHE,
        input_ids=enc200["input_ids"].astype(np.int64),
        attention_mask=enc200["attention_mask"].astype(np.int64),
        **(
            {"token_type_ids": enc200["token_type_ids"].astype(np.int64)}
            if "token_type_ids" in enc200
            else {}
        ),
    )
    return {
        "export_seconds": export_sec,
        "active_input_names": active_input_names,
        "torch_vs_fp32_max_abs_diff": round(torch_vs_fp32_max_abs, 6),
        "torch_vs_fp32_512_max_abs_diff": round(dyn_512_diff, 6),
        "total_matmul_gemm_nodes": total_mm,
        "selective_ffn_nodes": len(ffn_nodes),
        "n_val_items": len(items),
        "fp32_mb": round(fp32_path.stat().st_size / (1024.0**2), 2),
        "int8_full_mb": round(int8_full_path.stat().st_size / (1024.0**2), 2),
        "int8_ffn_mb": round(int8_ffn_path.stat().st_size / (1024.0**2), 2),
    }


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(shifted)
    return e / np.sum(e, axis=-1, keepdims=True)


def _cpu_bench_only(export_meta_json: str | None = None) -> int:
    assert "torch" not in sys.modules, "CPU ONNX benchmark must NEVER import torch!"
    import onnxruntime as ort  # noqa: PLC0415

    assert "torch" not in sys.modules

    feeds_npz = np.load(FEEDS_CACHE)
    n_items = int(feeds_npz["input_ids"].shape[0])
    has_tok_type = "token_type_ids" in feeds_npz.files

    variants = {
        "fp32": ONNX_DIR / "model_fp32.onnx",
        "int8_full": ONNX_DIR / "model_int8_full.onnx",
        "int8_ffn": ONNX_DIR / "model_int8_ffn.onnx",
    }

    so = ort.SessionOptions()
    so.intra_op_num_threads = max(1, min(8, os.cpu_count() or 4))

    latency_results: dict[str, dict[str, dict[str, float]]] = {}
    val_logits: dict[str, np.ndarray] = {}

    for vname, mpath in variants.items():
        sess = ort.InferenceSession(str(mpath), sess_options=so, providers=["CPUExecutionProvider"])
        sess_inputs = {inp.name for inp in sess.get_inputs()}
        v_lat: dict[str, dict[str, float]] = {}
        for seq_len in (256, 512):
            synth_feed: dict[str, np.ndarray] = {
                "input_ids": np.full((1, seq_len), 100, dtype=np.int64),
                "attention_mask": np.ones((1, seq_len), dtype=np.int64),
            }
            synth_feed["input_ids"][0, 0] = 1
            synth_feed["input_ids"][0, seq_len // 2] = 2
            synth_feed["input_ids"][0, -1] = 2
            if "token_type_ids" in sess_inputs and has_tok_type:
                tt = np.zeros((1, seq_len), dtype=np.int64)
                tt[0, seq_len // 2 :] = 1
                synth_feed["token_type_ids"] = tt

            for _ in range(5):
                sess.run(None, synth_feed)
            times_ms: list[float] = []
            for _ in range(25):
                t0 = time.perf_counter()
                sess.run(None, synth_feed)
                times_ms.append((time.perf_counter() - t0) * 1000.0)
            arr = np.array(times_ms, dtype=float)
            v_lat[f"seq_{seq_len}"] = {
                "p50_ms": round(float(np.percentile(arr, 50)), 2),
                "p95_ms": round(float(np.percentile(arr, 95)), 2),
                "mean_ms": round(float(np.mean(arr)), 2),
            }
        latency_results[vname] = v_lat

        # 200-item parity evaluation on CPU
        chunks: list[np.ndarray] = []
        bs = 16
        for s in range(0, n_items, bs):
            bfeed: dict[str, np.ndarray] = {
                "input_ids": feeds_npz["input_ids"][s : s + bs],
                "attention_mask": feeds_npz["attention_mask"][s : s + bs],
            }
            if "token_type_ids" in sess_inputs and has_tok_type:
                bfeed["token_type_ids"] = feeds_npz["token_type_ids"][s : s + bs]
            chunks.append(np.asarray(sess.run(None, bfeed)[0], dtype=np.float64))
        val_logits[vname] = np.concatenate(chunks, axis=0)

    fp32_l = val_logits["fp32"]
    fp32_p = _softmax(fp32_l)
    fp32_pred = np.argmax(fp32_l, axis=-1)

    parity_results: dict[str, dict[str, float]] = {}
    for vname in ("int8_full", "int8_ffn"):
        cand_l = val_logits[vname]
        cand_p = _softmax(cand_l)
        cand_pred = np.argmax(cand_l, axis=-1)
        prob_abs = np.abs(fp32_p - cand_p)
        logit_abs = np.abs(fp32_l - cand_l)
        parity_results[f"fp32_vs_{vname}"] = {
            "n_items": n_items,
            "argmax_agreement": round(float(np.mean(fp32_pred == cand_pred)), 4),
            "mean_abs_prob_drift": round(float(np.mean(prob_abs)), 6),
            "max_abs_prob_drift": round(float(np.max(prob_abs)), 6),
            "mean_l1_prob_drift": round(float(np.mean(np.sum(prob_abs, axis=-1))), 6),
            "max_abs_logit_diff": round(float(np.max(logit_abs)), 4),
        }

    p50_values_512 = [latency_results[v]["seq_512"]["p50_ms"] for v in variants]
    best_512_p50 = min(p50_values_512)
    gate_passed = bool(best_512_p50 <= LATENCY_CEILING_512_MS)

    export_meta = json.loads(export_meta_json) if export_meta_json else {}
    report = {
        "model_id": MODEL_ID,
        "adapter_checkpoint": str(ADAPTER_DIR),
        "cpu_threads": so.intra_op_num_threads,
        "torch_imported_in_cpu_bench": "torch" in sys.modules,
        "export_meta": export_meta,
        "cpu_latency_ms": latency_results,
        "parity_200_items": parity_results,
        "latency_ceiling_512_ms": LATENCY_CEILING_512_MS,
        "best_512_p50_ms": best_512_p50,
        "gate_passed": gate_passed,
    }
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if gate_passed else 2


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-bench-only", action="store_true")
    parser.add_argument("--export-meta-json", default="")
    args = parser.parse_args()

    if args.cpu_bench_only:
        return _cpu_bench_only(args.export_meta_json or None)

    export_meta = _prepare_and_export()
    proc = subprocess.run(
        [
            sys.executable,
            __file__,
            "--cpu-bench-only",
            "--export-meta-json",
            json.dumps(export_meta),
        ],
        check=False,
    )
    return int(proc.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
