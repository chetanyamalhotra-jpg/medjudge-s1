"""Step 4 (Phase 3B): Fit HybridOodGate, VectorCalibrator, and natural-d_tau LTT on RTX 3050 GPU."""

from __future__ import annotations

import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import gc
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from medjudge.audit.manifest import assert_public_safe_report
from medjudge.calibration.ltt_conformal import fit_ltt_thresholds
from medjudge.calibration.ood_mahalanobis import HybridOodGate
from medjudge.calibration.vector_scaling import VectorCalibrator
from medjudge.tier1.calibration import apply_temperature, fit_temperature_scaling, softmax
from medjudge.tier1.runtime import HFTokenizerAdapter
from scripts.benchmark_v03_shootout import (
    _ece,
    _load_medec_subset,
    _load_stratified_val_ei,
    _nll,
)

MERGED_DIR = Path("artifacts/v03_models/best_merged_fp32")
ONNX_PATH = Path("artifacts/v03_models/model_v03_fp32.onnx")
HYBRID_GATE_OUT = Path("artifacts/v03_models/hybrid_ood_gate.json")
BUNDLE_OUT = Path("artifacts/v03_dev/v03_calibration_bundle.json")

D_T_PATH = Path("data/v03_train/d_t_v03.jsonl")
D_TAU_PATH = Path("data/v03_train/d_tau_v03.jsonl")
MAX_LENGTH = 384


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_windowed_split(path: Path) -> tuple[list[str], list[str], np.ndarray]:
    prems: list[str] = []
    hyps: list[str] = []
    lbls: list[int] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            obj = json.loads(line)
            prems.append(str(obj["premise"]))
            hyps.append(str(obj["hypothesis"]))
            lbls.append(int(obj["label"]))
    return prems, hyps, np.array(lbls, dtype=np.int64)


def _gpu_extract(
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

    handle = model.classifier.register_forward_pre_hook(_hook)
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


def main() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for Step 4 calibration extraction.")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")

    tok = AutoTokenizer.from_pretrained(str(MERGED_DIR))
    mod = AutoModelForSequenceClassification.from_pretrained(
        str(MERGED_DIR), dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda")
    mod.eval()

    dt_p, dt_h, dt_y = _load_windowed_split(D_T_PATH)
    dtau_p, dtau_h, dtau_y = _load_windowed_split(D_TAU_PATH)

    dt_lg, dt_emb = _gpu_extract(mod, tok, dt_p, dt_h)
    dtau_lg, _ = _gpu_extract(mod, tok, dtau_p, dtau_h)

    # OOD verification on d_val_g2 EI (n=200) vs MEDEC-MS (n=200)
    tok_cpu = HFTokenizerAdapter(MERGED_DIR / "tokenizer.json")
    val_ei = _load_stratified_val_ei(tok_cpu, n_target=200)
    medec_empty = _load_medec_subset(n_target=200)
    medec_self = [
        it.model_copy(update={"reference_context": it.candidate_response})
        for it in medec_empty
    ]

    from medjudge.windowing.retriever import retrieve_evidence_window  # noqa: PLC0415

    ei_wins = [
        retrieve_evidence_window(it.reference_context, it.candidate_response, tok_cpu, top_k=4, max_pair_tokens=MAX_LENGTH).window_text
        for it in val_ei
    ]
    _, ei_emb = _gpu_extract(mod, tok, ei_wins, [it.candidate_response for it in val_ei])
    _, med_e_emb = _gpu_extract(mod, tok, [it.reference_context for it in medec_empty], [it.candidate_response for it in medec_empty])
    _, med_s_emb = _gpu_extract(mod, tok, [it.reference_context for it in medec_self], [it.candidate_response for it in medec_self])

    del mod
    gc.collect()
    torch.cuda.empty_cache()

    # 1. Fit HybridOodGate on d_t_v03
    hybrid_gate = HybridOodGate.fit(dt_emb, dt_y, dt_p, dt_h, quantile=0.95, shrinkage=0.1)
    HYBRID_GATE_OUT.parent.mkdir(parents=True, exist_ok=True)
    HYBRID_GATE_OUT.write_text(hybrid_gate.model_dump_json(indent=2), encoding="utf-8")

    ei_fpr = sum(
        1 for emb, it in zip(ei_emb, val_ei, strict=True) if hybrid_gate.check_ood(emb, it.reference_context, it.candidate_response)[0]
    ) / len(val_ei)
    med_e_det = sum(
        1 for emb, it in zip(med_e_emb, medec_empty, strict=True) if hybrid_gate.check_ood(emb, it.reference_context, it.candidate_response)[0]
    ) / len(medec_empty)
    med_s_det = sum(
        1 for emb, it in zip(med_s_emb, medec_self, strict=True) if hybrid_gate.check_ood(emb, it.reference_context, it.candidate_response)[0]
    ) / len(medec_self)

    # 2. VectorCalibrator vs Raw vs Scalar-T on d_t_v03 -> d_tau_v03
    p_raw = softmax(dtau_lg)
    t_scalar = fit_temperature_scaling(dt_lg, dt_y)
    p_scalar = apply_temperature(dtau_lg, t_scalar)
    vec_cal = VectorCalibrator.fit(dt_lg, dt_y, l2_reg=1e-2)
    p_vec = vec_cal.predict_proba(dtau_lg)

    # 3. Powered Natural LTT on d_tau_v03 (alpha=0.05, 0.03, 0.02)
    ltt_05 = fit_ltt_thresholds(p_vec, dtau_y, alpha_risk=0.05, delta_conf=0.05, min_accepted=50)
    ltt_03 = fit_ltt_thresholds(p_vec, dtau_y, alpha_risk=0.03, delta_conf=0.05, min_accepted=50)
    ltt_02 = fit_ltt_thresholds(p_vec, dtau_y, alpha_risk=0.02, delta_conf=0.05, min_accepted=50)

    bundle = {
        "phase": "v0.3.0_phase3b_calibration_bundle",
        "model_onnx_path": str(ONNX_PATH),
        "model_onnx_sha256": _sha256_file(ONNX_PATH) if ONNX_PATH.exists() else "pending",
        "hybrid_ood_gate_path": str(HYBRID_GATE_OUT),
        "window_config": {"max_pair_tokens": MAX_LENGTH, "top_k": 4},
        "d_t_v03_n": len(dt_y),
        "d_tau_v03_n": len(dtau_y),
        "vector_calibrator": vec_cal.model_dump(mode="json"),
        "calibration_comparison_on_d_tau": {
            "raw": {"nll": round(_nll(p_raw, dtau_y), 5), "ece": round(_ece(p_raw, dtau_y), 5)},
            "scalar_T": {
                "T": round(t_scalar, 6),
                "nll": round(_nll(p_scalar, dtau_y), 5),
                "ece": round(_ece(p_scalar, dtau_y), 5),
            },
            "vector_scaling": {"nll": round(_nll(p_vec, dtau_y), 5), "ece": round(_ece(p_vec, dtau_y), 5)},
        },
        "ltt_natural_d_tau": {
            "alpha_0_05": ltt_05.model_dump(mode="json"),
            "alpha_0_03": ltt_03.model_dump(mode="json"),
            "alpha_0_02": ltt_02.model_dump(mode="json"),
        },
        "hybrid_ood_verification": {
            "embedding_dim": int(dt_emb.shape[1]),
            "d_val_ei_false_positive_rate": round(ei_fpr, 4),
            "medec_empty_reference_detection_rate": round(med_e_det, 4),
            "medec_self_reference_detection_rate": round(med_s_det, 4),
        },
    }
    assert_public_safe_report(bundle)
    BUNDLE_OUT.parent.mkdir(parents=True, exist_ok=True)
    BUNDLE_OUT.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    print(
        f"Saved {BUNDLE_OUT}; vec_nll={bundle['calibration_comparison_on_d_tau']['vector_scaling']['nll']}, "
        f"LTT@0.05 pass_tau={ltt_05.pass_gate.tau} fail_tau={ltt_05.fail_gate.tau} cov={ltt_05.coverage}, "
        f"LTT@0.02 pass_tau={ltt_02.pass_gate.tau} fail_tau={ltt_02.fail_gate.tau} cov={ltt_02.coverage}, "
        f"OOD empty={med_e_det:.3f} self={med_s_det:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
