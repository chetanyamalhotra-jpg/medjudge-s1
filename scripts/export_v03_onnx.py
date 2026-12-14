"""Step 3 (Phase 3B): Merge best LoRA seed, export dual-output FP32 ONNX, and verify <1e-4 parity."""

from __future__ import annotations

import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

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


def _load_32_val_windows(tok: HFTokenizerAdapter) -> list[tuple[str, str]]:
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
                m.group(1).strip(), m.group(2).strip(), tok, top_k=4, max_pair_tokens=384
            )
            pairs.append((win.window_text, m.group(2).strip()))
            if len(pairs) >= 32:
                break
    return pairs


def main() -> int:
    torch.set_num_threads(4)
    sel = json.loads(SELECTION_PATH.read_text(encoding="utf-8"))
    best_adapter_dir = Path(sel["best_adapter_dir"])

    # 1. Merge on CPU in FP32
    tok = AutoTokenizer.from_pretrained(str(best_adapter_dir))
    base = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL_ID, num_labels=3, dtype=torch.float32
    )
    merged = PeftModel.from_pretrained(base, str(best_adapter_dir)).merge_and_unload()
    MERGED_DIR.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(MERGED_DIR))
    tok.save_pretrained(str(MERGED_DIR))
    del merged, base

    # 2. Reload on CPU with eager attention & reference_compile=False for clean ONNX trace
    reload_kwargs: dict[str, Any] = {"attn_implementation": "eager", "dtype": torch.float32}
    if "reference_compile" in inspect.signature(AutoModelForSequenceClassification.from_pretrained).parameters:
        reload_kwargs["reference_compile"] = False
    clean_mod = AutoModelForSequenceClassification.from_pretrained(str(MERGED_DIR), **reload_kwargs)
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
        max_length=384,
    )
    with torch.inference_mode():
        ref_logits_1 = clean_mod(
            input_ids=sample["input_ids"], attention_mask=sample["attention_mask"]
        ).logits
        d_logits_1, _ = dual_mod(sample["input_ids"], sample["attention_mask"])
        assert float(torch.max(torch.abs(ref_logits_1 - d_logits_1)).item()) < 1e-6

    ONNX_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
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
        str(ONNX_OUT_PATH),
        **export_kwargs,
    )

    # 3. Verify 32-item parity against PyTorch FP32 (CPU ONNX batch_size=8, intra=4, inter=1)
    tok_cpu = HFTokenizerAdapter(MERGED_DIR / "tokenizer.json")
    pairs_32 = _load_32_val_windows(tok_cpu)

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
                max_length=384,
                return_tensors="pt",
            )
            lg, emb = dual_mod(enc["input_ids"], enc["attention_mask"])
            pt_logits_all.append(lg.cpu().numpy())
            pt_embs_all.append(emb.cpu().numpy())
    pt_lg = np.vstack(pt_logits_all)
    pt_emb = np.vstack(pt_embs_all)

    clf_cpu = Tier1ONNXClassifier(
        ONNX_OUT_PATH,
        MERGED_DIR / "tokenizer.json",
        max_length=384,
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
        o_lg, o_emb = clf_cpu.predict_logits_and_embeddings_batch(ch, max_length=384)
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
                    max_length=384,
                    return_tensors="pt",
                ).to("cuda")
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _ = gpu_mod(**enc)
                torch.cuda.synchronize()
                gpu_batch_ms.append(((time.perf_counter() - t0) * 1000.0) / len(ch))

    report = {
        "phase": "v0.3.0_phase3b_onnx_parity",
        "best_seed": int(sel["best_seed"]),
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
    PARITY_OUT.parent.mkdir(parents=True, exist_ok=True)
    PARITY_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"ONNX parity PASSED: lg_diff={max_lg_diff:.2e}, emb_diff={max_emb_diff:.2e}, "
        f"cpu_p50={report['cpu_onnx_p50_ms_per_item']}ms, gpu_p50={report['gpu_p50_ms_per_item']}ms"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
