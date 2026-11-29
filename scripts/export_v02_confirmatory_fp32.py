"""Step 3: Export best confirmatory seed to FP32 ONNX (opset >= 17) & verify < 1e-4 parity."""

from __future__ import annotations

import argparse
import json
import platform
import re
import shutil
import subprocess
import sys
import time
import winreg
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from medjudge.training.osf_preflight import (  # noqa: E402
    OSF_DOI,
    PREREG_COMMIT,
    verify_osf_sha256_preflight,
)

SUMMARY_PATH = Path("artifacts/v02_confirmatory/three_seed_summary.json")
ONNX_DIR = Path("artifacts/v02_confirmatory/onnx")
D_VAL_TIER_A = Path("data/processed_g2_tier_a/d_val_g2.jsonl")
REPORT_OUT = Path("artifacts/v02_confirmatory/fp32_export_parity.json")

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


def _load_val_pairs() -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    with D_VAL_TIER_A.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            obj = json.loads(line)
            m = _G2_TEXT_RE.search(str(obj["text"]))
            if not m:
                raise ValueError(f"Unexpected row format: {obj.get('record_id')}")
            pairs.append((m.group(1).strip(), m.group(2).strip()))
    return pairs


def _phase_export() -> int:
    import torch  # noqa: PLC0415
    from peft import PeftConfig, PeftModel  # noqa: PLC0415
    from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: PLC0415

    from medjudge.training.export_onnx import merge_and_export_fp32_onnx  # noqa: PLC0415

    verify_osf_sha256_preflight()
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    best_seed = int(summary["best_seed"])
    adapter_dir = Path(summary["best_adapter_dir"])

    ONNX_DIR.mkdir(parents=True, exist_ok=True)
    fp32_path = ONNX_DIR / "model_fp32.onnx"

    for asset in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        src = adapter_dir / asset
        if src.exists():
            shutil.copy2(src, ONNX_DIR / asset)

    merge_and_export_fp32_onnx(
        checkpoint_dir=adapter_dir,
        fp32_onnx_path=fp32_path,
        max_length=1024,
        opset_version=17,
    )

    # Disable TF32 so CUDA FP32 matmuls match IEEE FP32 ONNX; fall back to CPU FP32 if needed.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    peft_cfg = PeftConfig.from_pretrained(str(adapter_dir))
    tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir))
    base_model = AutoModelForSequenceClassification.from_pretrained(
        peft_cfg.base_model_name_or_path,
        num_labels=3,
        attn_implementation="sdpa",
        dtype=torch.float32,
    )
    merged = PeftModel.from_pretrained(base_model, str(adapter_dir)).merge_and_unload()
    merged.eval()

    pairs = _load_val_pairs()

    # Probe first 10 items on GPU vs CPU ONNX to decide whether GPU FP32 matches <5e-5
    sess = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    use_gpu = torch.cuda.is_available()
    if use_gpu:
        gpu_model = merged.to("cuda")
        max_probe_diff = 0.0
        with torch.inference_mode():
            for know, cand in pairs[:10]:
                enc = tokenizer(know, cand, truncation="only_first", max_length=1024, return_tensors="pt")
                g_out = gpu_model(
                    input_ids=enc["input_ids"].to("cuda"),
                    attention_mask=enc["attention_mask"].to("cuda"),
                ).logits[0].cpu().numpy()
                o_out = sess.run(
                    None,
                    {
                        "input_ids": enc["input_ids"].numpy(),
                        "attention_mask": enc["attention_mask"].numpy(),
                    },
                )[0][0]
                max_probe_diff = max(max_probe_diff, float(np.max(np.abs(g_out - o_out))))
        if max_probe_diff >= 5e-5:
            use_gpu = False
            merged = gpu_model.to("cpu")

    ref_device = torch.device("cuda" if use_gpu else "cpu")
    ref_model = merged.to(ref_device)
    ref_logits = np.zeros((len(pairs), 3), dtype=np.float64)
    with torch.inference_mode():
        for idx, (know, cand) in enumerate(pairs):
            enc = tokenizer(know, cand, truncation="only_first", max_length=1024, return_tensors="pt")
            out = ref_model(
                input_ids=enc["input_ids"].to(ref_device),
                attention_mask=enc["attention_mask"].to(ref_device),
            ).logits[0]
            ref_logits[idx] = out.cpu().numpy().astype(np.float64)

    np.savez(
        ONNX_DIR / "_pt_val_ref_logits.npz",
        ref_logits=ref_logits,
        best_seed=np.array(best_seed),
        ref_device=np.array(str(ref_device)),
    )
    print(f"Exported {fp32_path} and saved {len(pairs)} PyTorch FP32 reference logits (device={ref_device}).")
    return 0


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


def _phase_verify() -> int:
    assert "torch" not in sys.modules, "torch must NOT be imported during CPU ONNX verification"
    verify_osf_sha256_preflight()

    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    fp32_path = ONNX_DIR / "model_fp32.onnx"
    tok_path = ONNX_DIR / "tokenizer.json"
    ref_data = np.load(ONNX_DIR / "_pt_val_ref_logits.npz", allow_pickle=False)
    ref_logits = np.asarray(ref_data["ref_logits"], dtype=np.float64)

    pairs = _load_val_pairs()
    tokenizer = Tokenizer.from_file(str(tok_path))
    tokenizer.enable_truncation(max_length=1024, strategy="only_first")
    tokenizer.no_padding()

    sess = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    onnx_logits = np.zeros((len(pairs), 3), dtype=np.float64)
    for idx, (know, cand) in enumerate(pairs):
        enc = tokenizer.encode(know, cand)
        feeds = {
            "input_ids": np.array([enc.ids], dtype=np.int64),
            "attention_mask": np.array([enc.attention_mask], dtype=np.int64),
        }
        onnx_logits[idx] = np.asarray(sess.run(None, feeds)[0][0], dtype=np.float64)

    np.savez(ONNX_DIR / "val_fp32_logits.npz", onnx_logits=onnx_logits)

    abs_diff = np.abs(ref_logits - onnx_logits)
    max_abs_logit_diff = float(np.max(abs_diff))
    mean_abs_logit_diff = float(np.mean(abs_diff))
    agree = np.argmax(ref_logits, axis=-1) == np.argmax(onnx_logits, axis=-1)
    agree_cnt = int(np.sum(agree))
    agree_pct = round(100.0 * float(np.mean(agree)), 4)

    gate_passed = bool(max_abs_logit_diff < 1e-4 and agree_cnt == len(pairs))
    cpu_latency = _benchmark_cpu_latency(fp32_path, seq_lens=(256, 512, 1024))
    assert "torch" not in sys.modules

    report: dict[str, Any] = {
        "osf_doi": OSF_DOI,
        "prereg_commit": PREREG_COMMIT,
        "best_seed": int(summary["best_seed"]),
        "best_adapter_dir": str(summary["best_adapter_dir"]),
        "onnx_model_path": str(fp32_path.as_posix()),
        "onnx_provider": "CPUExecutionProvider",
        "torch_imported_during_verify": "torch" in sys.modules,
        "pytorch_ref_device": str(ref_data["ref_device"].item()),
        "model_size_mb": round(fp32_path.stat().st_size / (1024 * 1024), 2),
        "cpu_model": _get_os_cpu_model(),
        "eval_split": str(D_VAL_TIER_A.as_posix()),
        "n_parity_items": len(pairs),
        "max_abs_logit_diff": max_abs_logit_diff,
        "mean_abs_logit_diff": mean_abs_logit_diff,
        "argmax_agreement_count": agree_cnt,
        "argmax_agreement_pct": agree_pct,
        "gate_thresholds": {"max_abs_logit_diff_lt": 1e-4, "argmax_agreement_pct": 100.0},
        "gate_passed": gate_passed,
        "cpu_latency_ms": cpu_latency,
    }
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not gate_passed:
        raise AssertionError(
            f"FP32 ONNX parity gate failed: max_abs_logit_diff={max_abs_logit_diff:.6e}, "
            f"agree={agree_cnt}/{len(pairs)}"
        )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("all", "export", "verify"), default="all")
    args = parser.parse_args()

    if args.phase == "export":
        return _phase_export()
    if args.phase == "verify":
        return _phase_verify()

    subprocess.run([sys.executable, __file__, "--phase", "export"], check=True)
    subprocess.run([sys.executable, __file__, "--phase", "verify"], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
