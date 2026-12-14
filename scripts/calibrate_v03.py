"""Step 4 (Phase 3B): Fit HybridOodGate, VectorCalibrator, and natural-d_tau LTT on RTX 3050 GPU."""

from __future__ import annotations

import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import argparse
import gc
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from medjudge.audit.counterfactuals import BUILTIN_COUNTERFACTUAL_BANK
from medjudge.audit.manifest import assert_public_safe_report
from medjudge.calibration.ltt_conformal import fit_ltt_thresholds
from medjudge.calibration.ood_mahalanobis import HybridOodGate
from medjudge.calibration.vector_scaling import VectorCalibrator
from medjudge.tier1.calibration import apply_temperature, fit_temperature_scaling, softmax
from medjudge.tier1.runtime import HFTokenizerAdapter
from medjudge.windowing.decomposer import decompose_clinical_claims
from medjudge.windowing.retriever import retrieve_evidence_window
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


def _load_windowed_split(path: Path) -> tuple[list[str], list[str], np.ndarray, list[str]]:
    prems: list[str] = []
    hyps: list[str] = []
    lbls: list[int] = []
    corpora: list[str] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            obj = json.loads(line)
            prems.append(str(obj["premise"]))
            hyps.append(str(obj["hypothesis"]))
            lbls.append(int(obj["label"]))
            corpora.append(str(obj.get("corpus", "unknown")))
    return prems, hyps, np.array(lbls, dtype=np.int64), corpora


def _gpu_extract(
    model: Any,
    tokenizer: Any,
    premises: list[str],
    hypotheses: list[str],
    *,
    batch_size: int = 16,
    max_length: int = MAX_LENGTH,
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
                    max_length=max_length,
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


def _load_model_for_eval(model_dir: Path) -> tuple[Any, Any]:
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    adapter_cfg = model_dir / "adapter_config.json"
    if adapter_cfg.exists():
        cfg = json.loads(adapter_cfg.read_text(encoding="utf-8"))
        base_id = str(cfg.get("base_model_name_or_path", "artifacts/v02_modernbert_wanli_nli"))
        base = AutoModelForSequenceClassification.from_pretrained(
            base_id, num_labels=3, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        mod = PeftModel.from_pretrained(base, str(model_dir)).merge_and_unload().to("cuda")
    else:
        mod = AutoModelForSequenceClassification.from_pretrained(
            str(model_dir), dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to("cuda")
    mod.eval()
    return mod, tok


def main() -> int:
    parser = argparse.ArgumentParser(description="Fit HybridOodGate, calibrators, and LTT thresholds.")
    parser.add_argument("--version", choices=("v030", "v031", "v032"), default="v030")
    parser.add_argument("--model-dir", type=Path, default=None)
    args = parser.parse_args()
    is_v031 = args.version == "v031"
    is_v032 = args.version == "v032"
    is_v03x = is_v031 or is_v032
    max_len = 512 if is_v032 else MAX_LENGTH
    top_k = 6 if is_v032 else 4

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for Step 4 calibration extraction.")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")

    if is_v032:
        model_dir = args.model_dir or Path("artifacts/v03_models/v032_seed_42/best_stage2")
        hybrid_gate_out = Path("artifacts/v03_models/v032_hybrid_ood_gate.json")
        bundle_out = Path("artifacts/v03_dev/v03_2_calibration_bundle.json")
        onnx_path = Path("artifacts/v03_models/model_v032_fp32.onnx")
        dt_path = Path("data/v03_train/d_t_v03_2.jsonl")
        dtau_path = Path("data/v03_train/d_tau_v03_2.jsonl")
    elif is_v031:
        model_dir = args.model_dir or Path("artifacts/v03_1_models/seed_42/best_stage2")
        hybrid_gate_out = Path("artifacts/v03_1_models/hybrid_ood_gate.json")
        bundle_out = Path("artifacts/v03_dev/v03_1_calibration_bundle.json")
        onnx_path = Path("artifacts/v03_1_models/model_v03_1_fp32.onnx")
        dt_path = D_T_PATH
        dtau_path = D_TAU_PATH
    else:
        model_dir = args.model_dir or MERGED_DIR
        hybrid_gate_out = HYBRID_GATE_OUT
        bundle_out = BUNDLE_OUT
        onnx_path = ONNX_PATH
        dt_path = D_T_PATH
        dtau_path = D_TAU_PATH

    mod, tok = _load_model_for_eval(model_dir)

    dt_p, dt_h, dt_y, _ = _load_windowed_split(dt_path)
    dtau_p, dtau_h, dtau_y, dtau_corpora = _load_windowed_split(dtau_path)

    dt_lg, dt_emb = _gpu_extract(mod, tok, dt_p, dt_h, max_length=max_len)
    dtau_lg, _ = _gpu_extract(mod, tok, dtau_p, dtau_h, max_length=max_len)

    # OOD verification on d_val_g2 EI (n=200) vs MEDEC-MS (n=200)
    tok_path = model_dir / "tokenizer.json"
    if not tok_path.exists():
        tok_path = Path("artifacts/v02_confirmatory/onnx/tokenizer.json")
    tok_cpu = HFTokenizerAdapter(tok_path)
    val_ei = _load_stratified_val_ei(tok_cpu, n_target=200)
    medec_empty = _load_medec_subset(n_target=200)
    medec_self = [
        it.model_copy(update={"reference_context": it.candidate_response})
        for it in medec_empty
    ]

    ei_wins = [
        retrieve_evidence_window(it.reference_context, it.candidate_response, tok_cpu, top_k=top_k, max_pair_tokens=max_len).window_text
        for it in val_ei
    ]
    _, ei_emb = _gpu_extract(mod, tok, ei_wins, [it.candidate_response for it in val_ei], max_length=max_len)
    _, med_e_emb = _gpu_extract(mod, tok, [it.reference_context for it in medec_empty], [it.candidate_response for it in medec_empty], max_length=max_len)
    _, med_s_emb = _gpu_extract(mod, tok, [it.reference_context for it in medec_self], [it.candidate_response for it in medec_self], max_length=max_len)

    # Extract d_val_ei doc-level logits & CF logits for v031/v032 calibrator selection guard
    ei_doc_lgs: list[np.ndarray] = []
    ei_doc_y: list[int] = []
    cf_base_lgs: np.ndarray | None = None
    cf_pert_lgs: np.ndarray | None = None
    if is_v03x:
        ei_flat_pairs: list[tuple[str, str]] = []
        ei_counts: list[int] = []
        lbl_map = {"PASS": 0, "FAIL": 1, "UNKNOWN": 2}
        for it in val_ei:
            cls_it = decompose_clinical_claims(it.candidate_response, max_claims=6)
            ei_counts.append(len(cls_it))
            ei_doc_y.append(lbl_map[it.label.value])
            for cl in cls_it:
                w = retrieve_evidence_window(it.reference_context, cl.text, tok_cpu, top_k=top_k, max_pair_tokens=max_len)
                ei_flat_pairs.append((w.window_text, cl.text))
        ei_flat_lg, _ = _gpu_extract(mod, tok, [p[0] for p in ei_flat_pairs], [p[1] for p in ei_flat_pairs], max_length=max_len)
        cur = 0
        for cnt in ei_counts:
            sub = ei_flat_lg[cur : cur + cnt]
            cur += cnt
            sub_p = softmax(sub)
            fail_idx = [j for j in range(cnt) if int(np.argmax(sub_p[j])) == 1]
            best_j = max(fail_idx, key=lambda j: float(sub_p[j, 1])) if fail_idx else min(range(cnt), key=lambda j: float(sub_p[j, 0]))
            ei_doc_lgs.append(sub[best_j])

        cf_b_pairs = [
            (retrieve_evidence_window(c.reference_context, c.clean_candidate, tok_cpu, top_k=top_k, max_pair_tokens=max_len).window_text, c.clean_candidate)
            for c in BUILTIN_COUNTERFACTUAL_BANK
        ]
        cf_p_pairs = [
            (retrieve_evidence_window(c.reference_context, c.perturbed_candidate, tok_cpu, top_k=top_k, max_pair_tokens=max_len).window_text, c.perturbed_candidate)
            for c in BUILTIN_COUNTERFACTUAL_BANK
        ]
        cf_base_lgs, _ = _gpu_extract(mod, tok, [p[0] for p in cf_b_pairs], [p[1] for p in cf_b_pairs], max_length=max_len)
        cf_pert_lgs, _ = _gpu_extract(mod, tok, [p[0] for p in cf_p_pairs], [p[1] for p in cf_p_pairs], max_length=max_len)

    del mod
    gc.collect()
    torch.cuda.empty_cache()

    # 1. Fit HybridOodGate on d_t_v03
    if is_v03x:
        hybrid_gate = HybridOodGate.fit(
            dt_emb, dt_y, dt_p, dt_h, quantile=0.98, shrinkage=0.25, min_jaccard=0.05, use_oof_cutoff=True
        )
    else:
        hybrid_gate = HybridOodGate.fit(
            dt_emb, dt_y, dt_p, dt_h, quantile=0.95, shrinkage=0.1, min_jaccard=0.02, use_oof_cutoff=False
        )
    hybrid_gate_out.parent.mkdir(parents=True, exist_ok=True)
    hybrid_gate_out.write_text(hybrid_gate.model_dump_json(indent=2), encoding="utf-8")

    ei_fpr = sum(
        1 for emb, it in zip(ei_emb, val_ei, strict=True) if hybrid_gate.check_ood(emb, it.reference_context, it.candidate_response)[0]
    ) / len(val_ei)
    ei_win_fpr = sum(
        1 for emb, w_txt, it in zip(ei_emb, ei_wins, val_ei, strict=True) if hybrid_gate.check_ood(emb, w_txt, it.candidate_response)[0]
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
    l2_reg = 1.0 if is_v03x else 1e-2
    vec_cal = VectorCalibrator.fit(dt_lg, dt_y, l2_reg=l2_reg)
    p_vec = vec_cal.predict_proba(dtau_lg)

    if not is_v03x:
        ltt_05 = fit_ltt_thresholds(p_vec, dtau_y, alpha_risk=0.05, delta_conf=0.05, min_accepted=50)
        ltt_03 = fit_ltt_thresholds(p_vec, dtau_y, alpha_risk=0.03, delta_conf=0.05, min_accepted=50)
        ltt_02 = fit_ltt_thresholds(p_vec, dtau_y, alpha_risk=0.02, delta_conf=0.05, min_accepted=50)
        bundle: dict[str, Any] = {
            "phase": "v0.3.0_phase3b_calibration_bundle",
            "model_onnx_path": str(onnx_path),
            "model_onnx_sha256": _sha256_file(onnx_path) if onnx_path.exists() else "pending",
            "hybrid_ood_gate_path": str(hybrid_gate_out),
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
    else:
        ei_doc_arr = np.vstack(ei_doc_lgs)
        ei_y_arr = np.array(ei_doc_y, dtype=np.int64)
        assert cf_base_lgs is not None and cf_pert_lgs is not None

        def _guard_metrics(fn: Any) -> tuple[float, float]:
            ei_p = np.argmax(fn(ei_doc_arr), axis=1)
            fail_mask = ei_y_arr == 1
            ei_fail_rec = float(np.mean(ei_p[fail_mask] == 1))
            bp = np.argmax(fn(cf_base_lgs), axis=1)
            cp = np.argmax(fn(cf_pert_lgs), axis=1)
            pass_m = bp == 0
            cf_flip = float(np.mean(cp[pass_m] == 1)) if np.any(pass_m) else 0.0
            return ei_fail_rec, cf_flip

        raw_fail_rec, raw_cf_flip = _guard_metrics(softmax)
        sca_fail_rec, sca_cf_flip = _guard_metrics(lambda x: apply_temperature(x, t_scalar))
        vec_fail_rec, vec_cf_flip = _guard_metrics(vec_cal.predict_proba)

        nll_scalar = _nll(p_scalar, dtau_y)
        nll_vec = _nll(p_vec, dtau_y)
        vec_safe = (vec_fail_rec >= raw_fail_rec - 0.02) and (vec_cf_flip >= raw_cf_flip - 0.05)
        selected_cal = "vector_l2_1.0" if (vec_safe and nll_vec < nll_scalar) else "scalar_T"
        p_sel = p_vec if selected_cal == "vector_l2_1.0" else p_scalar

        ei_mask = np.array([c == "evidence_inference" for c in dtau_corpora], dtype=bool)
        ltt_pooled = {
            "alpha_0_05": fit_ltt_thresholds(p_sel, dtau_y, alpha_risk=0.05, delta_conf=0.05, min_accepted=50).model_dump(mode="json"),
            "alpha_0_03": fit_ltt_thresholds(p_sel, dtau_y, alpha_risk=0.03, delta_conf=0.05, min_accepted=50).model_dump(mode="json"),
            "alpha_0_02": fit_ltt_thresholds(p_sel, dtau_y, alpha_risk=0.02, delta_conf=0.05, min_accepted=50).model_dump(mode="json"),
        }
        ltt_ei_only = {
            "n_ei_rows": int(np.sum(ei_mask)),
            "alpha_0_05": fit_ltt_thresholds(p_sel[ei_mask], dtau_y[ei_mask], alpha_risk=0.05, delta_conf=0.05, min_accepted=50).model_dump(mode="json"),
            "alpha_0_03": fit_ltt_thresholds(p_sel[ei_mask], dtau_y[ei_mask], alpha_risk=0.03, delta_conf=0.05, min_accepted=50).model_dump(mode="json"),
            "alpha_0_02": fit_ltt_thresholds(p_sel[ei_mask], dtau_y[ei_mask], alpha_risk=0.02, delta_conf=0.05, min_accepted=50).model_dump(mode="json"),
        }
        ltt_05 = fit_ltt_thresholds(p_sel, dtau_y, alpha_risk=0.05, delta_conf=0.05, min_accepted=50)
        ltt_02 = fit_ltt_thresholds(p_sel, dtau_y, alpha_risk=0.02, delta_conf=0.05, min_accepted=50)
        bundle = {
            "phase": "v0.3.2_phase3d_calibration_bundle" if is_v032 else "v0.3.1_phase3c_calibration_bundle",
            "model_dir": str(model_dir),
            "model_onnx_path": str(onnx_path),
            "model_onnx_sha256": _sha256_file(onnx_path) if onnx_path.exists() else "pending",
            "hybrid_ood_gate_path": str(hybrid_gate_out),
            "window_config": {"max_pair_tokens": max_len, "top_k": top_k},
            "d_t_v03_n": len(dt_y),
            "d_tau_v03_n": len(dtau_y),
            "selected_calibrator": selected_cal,
            "scalar_T": round(t_scalar, 6),
            "vector_calibrator": vec_cal.model_dump(mode="json"),
            "calibrator_guard_check": {
                "raw": {"ei_fail_recall": round(raw_fail_rec, 4), "synthetic_cf_flip": round(raw_cf_flip, 4)},
                "scalar_T": {"ei_fail_recall": round(sca_fail_rec, 4), "synthetic_cf_flip": round(sca_cf_flip, 4)},
                "vector_l2_1.0": {"ei_fail_recall": round(vec_fail_rec, 4), "synthetic_cf_flip": round(vec_cf_flip, 4), "passed_recall_guard": vec_safe},
            },
            "calibration_comparison_on_d_tau": {
                "raw": {"nll": round(_nll(p_raw, dtau_y), 5), "ece": round(_ece(p_raw, dtau_y), 5)},
                "scalar_T": {"T": round(t_scalar, 6), "nll": round(nll_scalar, 5), "ece": round(_ece(p_scalar, dtau_y), 5)},
                "vector_scaling_l2_1": {"nll": round(nll_vec, 5), "ece": round(_ece(p_vec, dtau_y), 5)},
            },
            "ltt_pooled_d_tau": ltt_pooled,
            "ltt_ei_only_d_tau": ltt_ei_only,
            "hybrid_ood_verification": {
                "embedding_dim": int(dt_emb.shape[1]),
                "d_val_ei_full_ref_fpr": round(ei_fpr, 4),
                "d_val_ei_windowed_ref_fpr": round(ei_win_fpr, 4),
                "medec_empty_reference_detection_rate": round(med_e_det, 4),
                "medec_self_reference_detection_rate": round(med_s_det, 4),
            },
        }

    assert_public_safe_report(bundle)
    bundle_out.parent.mkdir(parents=True, exist_ok=True)
    bundle_out.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    print(
        f"Saved {bundle_out}; selected={bundle.get('selected_calibrator', 'vector')}, "
        f"T={t_scalar:.4f}, LTT@0.05 pass_tau={ltt_05.pass_gate.tau} fail_tau={ltt_05.fail_gate.tau} cov={ltt_05.coverage}, "
        f"EI_FPR={ei_fpr:.4f} (win={ei_win_fpr:.4f}), MEDEC empty={med_e_det:.3f} self={med_s_det:.3f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
