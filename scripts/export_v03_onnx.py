"""Step 3 (Phase 3B): Merge best LoRA seed, export dual-output FP32 ONNX, and verify <1e-4 parity."""

from __future__ import annotations

import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import argparse
import hashlib
import inspect
import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from peft import PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from medjudge.audit.manifest import assert_public_safe_report
from medjudge.tier1.runtime import HFTokenizerAdapter, Tier1ONNXClassifier
from medjudge.windowing.retriever import retrieve_evidence_window

BASE_MODEL_ID = "thomas-sounack/BioClinical-ModernBERT-base"
SELECTION_PATH = Path("artifacts/v03_dev/v03_seed_selection.json")
MERGED_DIR = Path("artifacts/v03_models/best_merged_fp32")
ONNX_OUT_PATH = Path("artifacts/v03_models/model_v03_fp32.onnx")
PARITY_OUT = Path("artifacts/v03_dev/v03_onnx_parity.json")
D_VAL_G2_PATH = Path("data/processed_g2_tier_a/d_val_g2.jsonl")

_G2_TEXT_RE = re.compile(
    r"\[REFERENCE_CONTEXT\]\s*Knowledge:\s*(.*?)\n\n\[CANDIDATE_RESPONSE\]\n(.*)\Z",
    flags=re.DOTALL,
)


class _DualOutputModernBert(nn.Module):
    """Thin wrapper returning (logits, pooled_embedding) for ONNX export."""

    def __init__(self, seq_cls_model: nn.Module) -> None:
        super().__init__()
        self.seq_cls = seq_cls_model
        self._captured_emb: torch.Tensor | None = None

        def _pre_hook(_mod: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
            self._captured_emb = inputs[0]

        self.seq_cls.classifier.register_forward_pre_hook(_pre_hook)

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self._captured_emb = None
        out = self.seq_cls(input_ids=input_ids, attention_mask=attention_mask)
        assert self._captured_emb is not None
        return out.logits, self._captured_emb


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_32_val_windows(tok: HFTokenizerAdapter, *, max_length: int = 384, top_k: int = 4) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    with D_VAL_G2_PATH.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            obj = json.loads(line)
            m = _G2_TEXT_RE.search(str(obj["text"]))
            if not m:
                continue
            win = retrieve_evidence_window(
                m.group(1).strip(), m.group(2).strip(), tok, top_k=top_k, max_pair_tokens=max_length
            )
            pairs.append((win.window_text, m.group(2).strip()))
            if len(pairs) >= 32:
                break
    return pairs


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge best LoRA seed and export dual-output FP32 ONNX.")
    parser.add_argument("--version", choices=("v030", "v032"), default="v030")
    args = parser.parse_args()
    is_v032 = args.version == "v032"

    max_len = 512 if is_v032 else 384
    top_k = 6 if is_v032 else 4
    selection_path = Path("artifacts/v03_dev/v03_2_seed_selection.json") if is_v032 else SELECTION_PATH
    merged_dir = Path("artifacts/v03_models/v032_best_merged_fp32") if is_v032 else MERGED_DIR
    onnx_out_path = Path("artifacts/v03_models/model_v032_fp32.onnx") if is_v032 else ONNX_OUT_PATH
    parity_out = Path("artifacts/v03_dev/v03_2_onnx_parity.json") if is_v032 else PARITY_OUT
    base_model_id = "artifacts/v02_modernbert_wanli_nli" if is_v032 else BASE_MODEL_ID

    torch.set_num_threads(4)
    sel = json.loads(selection_path.read_text(encoding="utf-8"))
    best_adapter_dir = Path(sel["best_adapter_dir"])
    if is_v032:
        adapter_cfg = best_adapter_dir / "adapter_config.json"
        if adapter_cfg.exists():
            cfg = json.loads(adapter_cfg.read_text(encoding="utf-8"))
            if cfg.get("base_model_name_or_path"):
                base_model_id = str(cfg["base_model_name_or_path"])

    # 1. Merge on CPU in FP32
    tok = AutoTokenizer.from_pretrained(str(best_adapter_dir))
    base = AutoModelForSequenceClassification.from_pretrained(
        base_model_id, num_labels=3, dtype=torch.float32
    )
    merged = PeftModel.from_pretrained(base, str(best_adapter_dir)).merge_and_unload()
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(merged_dir))
    tok.save_pretrained(str(merged_dir))
    del merged, base

    # 2. Reload on CPU with eager attention & reference_compile=False for clean ONNX trace
    reload_kwargs: dict[str, Any] = {"attn_implementation": "eager", "dtype": torch.float32}
    if "reference_compile" in inspect.signature(AutoModelForSequenceClassification.from_pretrained).parameters:
        reload_kwargs["reference_compile"] = False
    clean_mod = AutoModelForSequenceClassification.from_pretrained(str(merged_dir), **reload_kwargs)
    if hasattr(clean_mod.config, "reference_compile"):
        clean_mod.config.reference_compile = False
    clean_mod.config.use_cache = False
    clean_mod.eval()

    dual_mod = _DualOutputModernBert(clean_mod)
    dual_mod.eval()

    sample = tok(
        "Drug A reduced mortality vs placebo.",
        "Drug A reduced mortality.",
        return_tensors="pt",
        truncation=True,
        max_length=max_len,
    )
    with torch.inference_mode():
        ref_logits_1 = clean_mod(
            input_ids=sample["input_ids"], attention_mask=sample["attention_mask"]
        ).logits
        d_logits_1, _ = dual_mod(sample["input_ids"], sample["attention_mask"])
        assert float(torch.max(torch.abs(ref_logits_1 - d_logits_1)).item()) < 1e-6

    onnx_out_path.parent.mkdir(parents=True, exist_ok=True)
    export_kwargs: dict[str, Any] = {
        "input_names": ["input_ids", "attention_mask"],
        "output_names": ["logits", "pooled_embedding"],
        "dynamic_axes": {
            "input_ids": {0: "batch_size", 1: "seq_len"},
            "attention_mask": {0: "batch_size", 1: "seq_len"},
            "logits": {0: "batch_size"},
            "pooled_embedding": {0: "batch_size"},
        },
        "opset_version": 17,
        "do_constant_folding": True,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(
        dual_mod,
        (sample["input_ids"], sample["attention_mask"]),
        str(onnx_out_path),
        **export_kwargs,
    )

    # 3. Verify 32-item parity against PyTorch FP32 (CPU ONNX batch_size=8, intra=4, inter=1)
    tok_cpu = HFTokenizerAdapter(merged_dir / "tokenizer.json")
    pairs_32 = _load_32_val_windows(tok_cpu, max_length=max_len, top_k=top_k)

    pt_logits_all: list[np.ndarray] = []
    pt_embs_all: list[np.ndarray] = []
    with torch.inference_mode():
        for i in range(0, len(pairs_32), 8):
            ch = pairs_32[i : i + 8]
            enc = tok(
                [p[0] for p in ch],
                [p[1] for p in ch],
                padding=True,
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
            )
            lg, emb = dual_mod(enc["input_ids"], enc["attention_mask"])
            pt_logits_all.append(lg.cpu().numpy())
            pt_embs_all.append(emb.cpu().numpy())
    pt_lg = np.vstack(pt_logits_all)
    pt_emb = np.vstack(pt_embs_all)

    clf_cpu = Tier1ONNXClassifier(
        onnx_out_path,
        merged_dir / "tokenizer.json",
        max_length=max_len,
        intra_op_num_threads=4,
        inter_op_num_threads=1,
        device="cpu",
    )
    assert clf_cpu.has_pooled_embedding is True

    onnx_lg_all: list[np.ndarray] = []
    onnx_emb_all: list[np.ndarray] = []
    cpu_batch_ms: list[float] = []
    for i in range(0, len(pairs_32), 8):
        ch = pairs_32[i : i + 8]
        t0 = time.perf_counter()
        o_lg, o_emb = clf_cpu.predict_logits_and_embeddings_batch(ch, max_length=max_len)
        cpu_batch_ms.append(((time.perf_counter() - t0) * 1000.0) / len(ch))
        onnx_lg_all.append(o_lg)
        assert o_emb is not None
        onnx_emb_all.append(o_emb)

    ox_lg = np.vstack(onnx_lg_all)
    ox_emb = np.vstack(onnx_emb_all)

    max_lg_diff = float(np.max(np.abs(pt_lg - ox_lg)))
    max_emb_diff = float(np.max(np.abs(pt_emb - ox_emb)))
    argmax_agree = float(np.mean(np.argmax(pt_lg, axis=1) == np.argmax(ox_lg, axis=1)))
    if max_lg_diff >= 1e-4 or max_emb_diff >= 1e-4 or argmax_agree < 1.0:
        raise AssertionError(
            f"Dual-output ONNX parity failed: lg_diff={max_lg_diff:.2e}, emb_diff={max_emb_diff:.2e}, agree={argmax_agree}"
        )

    # GPU p50 latency on 32 items (CUDA ORT if available, else merged PyTorch CUDA bf16)
    avail_providers = ort.get_available_providers()
    gpu_backend = "CUDAExecutionProvider" if "CUDAExecutionProvider" in avail_providers else "pytorch_cuda_bf16"
    gpu_batch_ms: list[float] = []
    if torch.cuda.is_available():
        gpu_mod = clean_mod.to("cuda")
        gpu_mod.eval()
        with torch.inference_mode():
            for i in range(0, len(pairs_32), 8):
                ch = pairs_32[i : i + 8]
                t0 = time.perf_counter()
                enc = tok(
                    [p[0] for p in ch],
                    [p[1] for p in ch],
                    padding=True,
                    truncation=True,
                    max_length=max_len,
                    return_tensors="pt",
                ).to("cuda")
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _ = gpu_mod(**enc)
                torch.cuda.synchronize()
                gpu_batch_ms.append(((time.perf_counter() - t0) * 1000.0) / len(ch))

    onnx_sha256 = _sha256_file(onnx_out_path)
    onnx_size_mb = round(onnx_out_path.stat().st_size / (1024**2), 2)

    report = {
        "phase": "v0.3.2_phase3e_onnx_parity" if is_v032 else "v0.3.0_phase3b_onnx_parity",
        "best_seed": int(sel["best_seed"]),
        "base_model_id": base_model_id,
        "onnx_path": str(onnx_out_path),
        "onnx_sha256": onnx_sha256,
        "onnx_size_mb": onnx_size_mb,
        "max_length": max_len,
        "top_k": top_k,
        "onnx_outputs": clf_cpu.output_names,
        "opset_version": 17,
        "n_parity_items": len(pairs_32),
        "max_abs_logit_diff": round(max_lg_diff, 8),
        "max_abs_embedding_diff": round(max_emb_diff, 8),
        "argmax_agreement": argmax_agree,
        "parity_passed": True,
        "cpu_onnx_p50_ms_per_item": round(float(np.percentile(cpu_batch_ms, 50)), 2),
        "gpu_backend": gpu_backend,
        "gpu_p50_ms_per_item": round(float(np.percentile(gpu_batch_ms, 50)), 2) if gpu_batch_ms else None,
        "ort_available_providers": avail_providers,
    }
    assert_public_safe_report(report)
    parity_out.parent.mkdir(parents=True, exist_ok=True)
    parity_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"ONNX parity PASSED ({onnx_out_path}): sha256={onnx_sha256[:12]}... "
        f"lg_diff={max_lg_diff:.2e}, emb_diff={max_emb_diff:.2e}, "
        f"cpu_p50={report['cpu_onnx_p50_ms_per_item']}ms, gpu_p50={report['gpu_p50_ms_per_item']}ms"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
