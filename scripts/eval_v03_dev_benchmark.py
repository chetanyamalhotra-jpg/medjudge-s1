"""Step 5 (Phase 3B): GPU-accelerated dev & zero-shot benchmark (v0.2 vs v0.3, non-confirmatory only)."""

from __future__ import annotations

import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import argparse
import gc
import json
import random
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from medjudge.audit.adapters import AuditItem, AuditPrediction
from medjudge.audit.calibration_audit import one_sided_95_ucb
from medjudge.audit.counterfactuals import (
    BUILTIN_COUNTERFACTUAL_BANK,
    load_counterfactual_cases_jsonl,
    run_counterfactual_audit,
)
from medjudge.audit.manifest import assert_public_safe_report
from medjudge.calibration.ood_mahalanobis import HybridOodGate
from medjudge.calibration.vector_scaling import VectorCalibrator
from medjudge.schemas.models import AbstentionStatus, Verdict
from medjudge.tier1.calibration import apply_temperature
from medjudge.tier1.runtime import HFTokenizerAdapter
from medjudge.windowing.aggregator import ClaimPrediction, aggregate_claim_predictions
from medjudge.windowing.decomposer import decompose_clinical_claims
from medjudge.windowing.retriever import retrieve_evidence_window
from scripts.benchmark_v03_shootout import (
    D_VAL_G2_PATH,
    _load_g2_items,
    _load_medec_subset,
    _load_medhallu_pqa,
    _load_stratified_val_ei,
    _score_predictions,
)

MERGED_DIR = Path("artifacts/v03_models/best_merged_fp32")
BUNDLE_PATH = Path("artifacts/v03_dev/v03_calibration_bundle.json")
HYBRID_GATE_PATH = Path("artifacts/v03_models/hybrid_ood_gate.json")
EI_SWAPS_PATH = Path("data/v03_dev/d_val_g2_ei_swaps.jsonl")
SHOOTOUT_PATH = Path("artifacts/v03_dev/v03_shootout_report.json")
PARITY_PATH = Path("artifacts/v03_dev/v03_onnx_parity.json")
V02_CF_PATH = Path("artifacts/v03_dev/counterfactuals_v02_baseline.json")
OUT_PATH = Path("artifacts/v03_dev/v03_training_and_calibration_report.json")

MAX_LENGTH = 384
TOP_K = 4


class _V03GpuPipelineAdapter:
    """Runs v0.3.0 windowed inference + VectorCalibrator + HybridOodGate + LTT thresholds on GPU."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        tok_cpu: HFTokenizerAdapter,
        vec_cal: VectorCalibrator | None,
        hybrid_gate: HybridOodGate,
        tau_pass: float | None,
        tau_fail: float | None,
        *,
        scalar_t: float | None = None,
        max_length: int = MAX_LENGTH,
        top_k: int = TOP_K,
        adaptive_passthrough: bool = False,
    ) -> None:
        self.name = "v03_windowed_gpu_calibrated"
        self.model = model
        self.tokenizer = tokenizer
        self.tok_cpu = tok_cpu
        self.vec_cal = vec_cal
        self.scalar_t = scalar_t
        self.hybrid_gate = hybrid_gate
        self.tau_pass = tau_pass
        self.tau_fail = tau_fail
        self.max_length = max_length
        self.top_k = top_k
        self.adaptive_passthrough = adaptive_passthrough

    def fingerprint(self) -> str:
        return self.name

    def predict_batch(self, items: Sequence[AuditItem]) -> list[AuditPrediction]:
        t0 = time.perf_counter()
        item_claims: list[list[tuple[Any, Any]]] = []
        all_pairs: list[tuple[str, str]] = []
        for it in items:
            cand = it.candidate_response or it.clinical_note
            if self.adaptive_passthrough and self.tok_cpu.count_tokens(it.reference_context, cand) <= self.max_length:
                from medjudge.windowing.decomposer import AtomicClaim  # noqa: PLC0415
                from medjudge.windowing.retriever import EvidenceWindow  # noqa: PLC0415

                cl0 = AtomicClaim(claim_id="c0", text=cand, start_char=0, end_char=len(cand), is_abstention=False)
                win0 = EvidenceWindow(
                    claim_id="c0",
                    window_text=it.reference_context,
                    sentence_indices=[],
                    pair_token_count=self.tok_cpu.count_tokens(it.reference_context, cand),
                    n_reference_sentences=1,
                )
                item_claims.append([(cl0, win0)])
                all_pairs.append((it.reference_context, cand))
                continue

            claims = decompose_clinical_claims(cand, max_claims=6)
            pairs_it: list[tuple[Any, Any]] = []
            for cl in claims:
                win = retrieve_evidence_window(
                    it.reference_context,
                    cl.text,
                    self.tok_cpu,
                    top_k=self.top_k,
                    max_pair_tokens=self.max_length,
                    claim_id=cl.claim_id,
                )
                pairs_it.append((cl, win))
                all_pairs.append((win.window_text, cl.text))
            item_claims.append(pairs_it)

        captured: list[torch.Tensor] = []

        def _hook(_m: Any, inp: tuple[torch.Tensor, ...]) -> None:
            captured.append(inp[0].detach())

        clf = self.model.classifier if hasattr(self.model, "classifier") else self.model.base_model.model.classifier
        handle = clf.register_forward_pre_hook(_hook)
        device = next(self.model.parameters()).device
        lgs_list: list[np.ndarray] = []
        embs_list: list[np.ndarray] = []
        try:
            with torch.inference_mode():
                for i in range(0, len(all_pairs), 16):
                    ch = all_pairs[i : i + 16]
                    enc = self.tokenizer(
                        [p[0] for p in ch],
                        [p[1] for p in ch],
                        padding=True,
                        truncation=True,
                        max_length=self.max_length,
                        return_tensors="pt",
                    ).to(device)
                    captured.clear()
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out = self.model(**enc)
                    lgs_list.append(out.logits.float().cpu().numpy())
                    embs_list.append(captured[0].float().cpu().numpy())
        finally:
            handle.remove()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        per_item_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(items))

        logits_mat = np.vstack(lgs_list) if lgs_list else np.zeros((0, 3), dtype=np.float64)
        embs_mat = np.vstack(embs_list) if embs_list else np.zeros((0, 768), dtype=np.float64)

        preds: list[AuditPrediction] = []
        cur = 0
        for it, pairs_it in zip(items, item_claims, strict=True):
            if not pairs_it:
                preds.append(
                    AuditPrediction(
                        item_id=it.item_id,
                        verdict=Verdict.UNKNOWN,
                        raw_verdict=Verdict.UNKNOWN,
                        routed_verdict="ESCALATE",
                        route_state="escalated_confidence",
                        accepted_local=False,
                        probabilities={"PASS": 0.0, "FAIL": 0.0, "UNKNOWN": 1.0},
                        latency_ms=round(per_item_ms, 3),
                        served_model=self.name,
                    )
                )
                continue
            c_preds: list[ClaimPrediction] = []
            c_embs: list[np.ndarray] = []
            for cl, win in pairs_it:
                raw_lg = logits_mat[cur]
                c_embs.append(embs_mat[cur])
                cur += 1
                if self.scalar_t is not None:
                    pr = apply_temperature(raw_lg[None, :], self.scalar_t)[0]
                elif self.vec_cal is not None:
                    pr = self.vec_cal.predict_proba(raw_lg)
                else:
                    raise ValueError("Either scalar_t or vec_cal must be provided")
                probs = {"PASS": float(pr[0]), "FAIL": float(pr[1]), "UNKNOWN": float(pr[2])}
                if cl.is_abstention:
                    v = Verdict.UNKNOWN
                    abst = AbstentionStatus.FAITHFUL_ABSTENTION
                else:
                    v = (Verdict.PASS, Verdict.FAIL, Verdict.UNKNOWN)[int(np.argmax(pr))]
                    abst = AbstentionStatus.NONE
                c_preds.append(
                    ClaimPrediction(
                        claim_id=cl.claim_id,
                        verdict=v,
                        abstention_status=abst,
                        is_abstention=cl.is_abstention,
                        probabilities=probs,
                        raw_logits=[float(x) for x in raw_lg],
                        evidence_sentence_indices=list(win.sentence_indices),
                        pair_token_count=win.pair_token_count,
                    )
                )
            agg = aggregate_claim_predictions(c_preds)
            mean_emb = np.mean(np.vstack(c_embs), axis=0)
            is_ood, _, ood_reason = self.hybrid_gate.check_ood(
                mean_emb, it.reference_context, it.candidate_response or it.clinical_note
            )
            if is_ood:
                route_state = "escalated_ood"
                accepted = False
                esc_reason = ood_reason or "ood_mahalanobis_gate"
                routed_v = "ESCALATE"
            elif agg.verdict == Verdict.UNKNOWN:
                route_state = "escalated_confidence"
                accepted = False
                esc_reason = "windowed_verdict_unknown"
                routed_v = "ESCALATE"
            else:
                pp = float(agg.probabilities.get("PASS", 0.0))
                pf = float(agg.probabilities.get("FAIL", 0.0))
                acc_p = (
                    agg.verdict == Verdict.PASS
                    and self.tau_pass is not None
                    and pp >= self.tau_pass
                    and (self.tau_fail is None or pf < self.tau_fail)
                )
                acc_f = (
                    agg.verdict == Verdict.FAIL
                    and self.tau_fail is not None
                    and pf >= self.tau_fail
                    and (self.tau_pass is None or pp < self.tau_pass)
                )
                accepted = acc_p or acc_f
                route_state = "local_accepted" if accepted else "escalated_confidence"
                esc_reason = None if accepted else "below_asymmetric_threshold"
                routed_v = ("auto_PASS" if agg.verdict == Verdict.PASS else "auto_FAIL") if accepted else "ESCALATE"

            preds.append(
                AuditPrediction(
                    item_id=it.item_id,
                    verdict=agg.verdict,
                    raw_verdict=agg.verdict,
                    routed_verdict=routed_v,  # type: ignore[arg-type]
                    abstention_status=agg.abstention_status,
                    route_state=route_state,  # type: ignore[arg-type]
                    accepted_local=accepted,
                    escalation_reason=esc_reason,
                    raw_logits=agg.raw_logits,
                    probabilities=agg.probabilities,
                    latency_ms=round(per_item_ms, 3),
                    served_model=self.name,
                )
            )
        return preds


def _ltt_routing_stats(items: Sequence[AuditItem], preds: Sequence[AuditPrediction]) -> dict[str, Any]:
    acc_idx = [i for i, p in enumerate(preds) if p.accepted_local]
    auto_pass_idx = [i for i, p in enumerate(preds) if p.routed_verdict == "auto_PASS"]
    n_acc = len(acc_idx)
    n_ap = len(auto_pass_idx)
    acc_ok = sum(1 for i in acc_idx if preds[i].verdict == items[i].label)
    fp_fail = sum(1 for i in auto_pass_idx if items[i].label == Verdict.FAIL)
    fp_nonpass = sum(1 for i in auto_pass_idx if items[i].label != Verdict.PASS)
    return {
        "n_total": len(items),
        "n_accepted": n_acc,
        "coverage": round(n_acc / max(1, len(items)), 4),
        "accepted_accuracy": round(acc_ok / n_acc, 4) if n_acc else None,
        "n_auto_pass": n_ap,
        "false_pass_fail_only": fp_fail,
        "false_pass_non_pass": fp_nonpass,
        "false_pass_non_pass_ucb95": round(one_sided_95_ucb(fp_nonpass, n_ap) or 1.0, 6) if n_ap else None,
    }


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
    parser = argparse.ArgumentParser(description="Evaluate v0.3 / v0.3.1 / v0.3.2 dev & zero-shot benchmark.")
    parser.add_argument("--version", choices=("v030", "v031", "v032"), default="v030")
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--bundle", type=Path, default=None)
    parser.add_argument("--hybrid-gate", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    is_v031 = args.version == "v031"
    is_v032 = args.version == "v032"
    is_v03x = is_v031 or is_v032
    max_len = 512 if is_v032 else MAX_LENGTH
    top_k = 6 if is_v032 else TOP_K

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for Step 5 benchmark.")

    if is_v032:
        model_dir = args.model_dir or Path("artifacts/v03_models/v032_seed_42/best_stage2")
        bundle_path = args.bundle or Path("artifacts/v03_dev/v03_2_calibration_bundle.json")
        hybrid_path = args.hybrid_gate or Path("artifacts/v03_models/v032_hybrid_ood_gate.json")
        out_path = args.out or Path("artifacts/v03_dev/v03_2_training_and_calibration_report.json")
    elif is_v031:
        model_dir = args.model_dir or Path("artifacts/v03_1_models/seed_42/best_stage2")
        bundle_path = args.bundle or Path("artifacts/v03_dev/v03_1_calibration_bundle.json")
        hybrid_path = args.hybrid_gate or Path("artifacts/v03_1_models/hybrid_ood_gate.json")
        out_path = args.out or Path("artifacts/v03_dev/v03_1_training_and_calibration_report.json")
    else:
        model_dir = args.model_dir or MERGED_DIR
        bundle_path = args.bundle or BUNDLE_PATH
        hybrid_path = args.hybrid_gate or HYBRID_GATE_PATH
        out_path = args.out or OUT_PATH

    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    selected_cal = bundle.get("selected_calibrator", "vector_l2_1.0")
    vec_cal = VectorCalibrator.model_validate(bundle["vector_calibrator"]) if selected_cal != "scalar_T" else None
    scalar_t = float(bundle["scalar_T"]) if selected_cal == "scalar_T" else None
    hybrid_gate = HybridOodGate.model_validate_json(hybrid_path.read_text(encoding="utf-8"))

    # Pick strictest certified LTT gate (prefer 0.02 -> 0.03 -> 0.05)
    ltt_map = bundle["ltt_pooled_d_tau"] if is_v03x else bundle["ltt_natural_d_tau"]
    chosen_alpha = "alpha_0_05"
    for key in ("alpha_0_02", "alpha_0_03", "alpha_0_05"):
        if ltt_map[key]["pass_gate"]["tau"] is not None or ltt_map[key]["fail_gate"]["tau"] is not None:
            chosen_alpha = key
            break
    tau_pass = ltt_map[chosen_alpha]["pass_gate"]["tau"]
    tau_fail = ltt_map[chosen_alpha]["fail_gate"]["tau"]

    mod, tok = _load_model_for_eval(model_dir)
    tok_path = model_dir / "tokenizer.json"
    if not tok_path.exists():
        tok_path = Path("artifacts/v02_confirmatory/onnx/tokenizer.json")
    tok_cpu = HFTokenizerAdapter(tok_path)
    adapter = _V03GpuPipelineAdapter(
        mod,
        tok,
        tok_cpu,
        vec_cal,
        hybrid_gate,
        tau_pass,
        tau_fail,
        scalar_t=scalar_t,
        max_length=max_len,
        top_k=top_k,
        adaptive_passthrough=is_v032,
    )

    val_ei = _load_stratified_val_ei(tok_cpu, n_target=200)
    all_rt = _load_g2_items(D_VAL_G2_PATH, corpus_filter="ragtruth")
    rt_rng = random.Random(20260301)
    rt_rng.shuffle(all_rt)
    val_rt = all_rt[:200]
    medhallu = _load_medhallu_pqa()
    ei_swaps = load_counterfactual_cases_jsonl(EI_SWAPS_PATH)
    medec_empty = _load_medec_subset(n_target=200)
    medec_self = [it.model_copy(update={"reference_context": it.candidate_response}) for it in medec_empty]

    ei_preds = adapter.predict_batch(val_ei)
    rt_preds = adapter.predict_batch(val_rt) if is_v03x else []
    mh_preds = adapter.predict_batch(medhallu)
    cf_syn = run_counterfactual_audit(adapter, BUILTIN_COUNTERFACTUAL_BANK)
    cf_real = run_counterfactual_audit(adapter, ei_swaps)
    med_e_preds = adapter.predict_batch(medec_empty)
    med_s_preds = adapter.predict_batch(medec_self)

    del mod
    gc.collect()
    torch.cuda.empty_cache()

    ei_metrics = _score_predictions(val_ei, ei_preds)
    rt_metrics = _score_predictions(val_rt, rt_preds) if is_v03x else None
    mh_metrics = _score_predictions(medhallu, mh_preds)
    ei_unk_mask = np.array([it.label == Verdict.UNKNOWN for it in val_ei], dtype=bool)
    mh_unk_mask = np.array([it.label == Verdict.UNKNOWN for it in medhallu], dtype=bool)
    ei_unk_rec = round(float(np.mean([ei_preds[i].verdict == Verdict.UNKNOWN for i in np.where(ei_unk_mask)[0]])), 4) if np.any(ei_unk_mask) else None
    mh_unk_rec = round(float(np.mean([mh_preds[i].verdict == Verdict.UNKNOWN for i in np.where(mh_unk_mask)[0]])), 4) if np.any(mh_unk_mask) else None

    ei_ood_fpr = round(sum(1 for p in ei_preds if p.route_state == "escalated_ood") / len(ei_preds), 4)
    med_e_rate = round(sum(1 for p in med_e_preds if p.route_state == "escalated_ood") / len(med_e_preds), 4)
    med_s_rate = round(sum(1 for p in med_s_preds if p.route_state == "escalated_ood") / len(med_s_preds), 4)

    shootout_v02 = json.loads(SHOOTOUT_PATH.read_text(encoding="utf-8"))["candidates"][0]
    v02_cf = json.loads(V02_CF_PATH.read_text(encoding="utf-8"))
    parity_path = (
        Path("artifacts/v03_dev/v03_2_onnx_parity.json")
        if is_v032
        else (Path("artifacts/v03_dev/v03_1_onnx_parity.json") if is_v031 else PARITY_PATH)
    )
    parity = (
        json.loads(parity_path.read_text(encoding="utf-8"))
        if parity_path.exists()
        else {"pending": True}
    )

    gate_1 = bool(ei_metrics["pass_fail_auroc"] >= 0.92 and ei_metrics["raw_fail_recall"] >= 0.85)
    gate_2 = bool(cf_real["overall"]["expected_flip_rate"] >= 0.85 and cf_syn["overall"]["expected_flip_rate"] >= 0.80)
    gate_3 = bool(mh_metrics["pass_fail_auroc"] >= 0.75 and mh_metrics["raw_fail_recall"] >= 0.45)
    gate_4 = bool(ei_ood_fpr <= 0.10 and med_e_rate >= 0.95 and med_s_rate >= 0.95)
    all_gates_passed = gate_1 and gate_2 and gate_3 and gate_4

    # Stratified d_val_g2 EI breakdown (<= 1,024 vs > 1,024 vs All)
    le_idx = [i for i, it in enumerate(val_ei) if not it.metadata.get("gt_1024", False)]
    gt_idx = [i for i, it in enumerate(val_ei) if bool(it.metadata.get("gt_1024", False))]
    ei_le_metrics = (
        _score_predictions([val_ei[i] for i in le_idx], [ei_preds[i] for i in le_idx])
        if le_idx
        else None
    )
    ei_gt_metrics = (
        _score_predictions([val_ei[i] for i in gt_idx], [ei_preds[i] for i in gt_idx])
        if gt_idx
        else None
    )

    dev_block: dict[str, Any] = {
        "d_val_ei_n200": {
            **ei_metrics,
            "unknown_recall": ei_unk_rec,
            "hybrid_ood_fpr": ei_ood_fpr,
            "ltt_routing": _ltt_routing_stats(val_ei, ei_preds),
            "cpu_onnx_n32_p50_ms": parity.get("cpu_onnx_p50_ms_per_item"),
        },
        "d_val_ei_length_breakdown": {
            "le_1024": ei_le_metrics,
            "gt_1024": ei_gt_metrics,
            "all": ei_metrics,
        },
        "medhallu_pqa_labeled_n212_zeroshot": {
            **mh_metrics,
            "unknown_recall": mh_unk_rec,
            "ltt_routing": _ltt_routing_stats(medhallu, mh_preds),
        },
        "counterfactuals_synthetic_n20": cf_syn["overall"],
        "counterfactuals_real_ei_swaps_n194": cf_real["overall"],
        "medec_ms_ood_n200": {
            "empty_reference_ood_flagged_rate": med_e_rate,
            "empty_reference_auto_pass_count": sum(1 for p in med_e_preds if p.routed_verdict == "auto_PASS"),
            "self_reference_ood_flagged_rate": med_s_rate,
            "self_reference_auto_pass_count": sum(1 for p in med_s_preds if p.routed_verdict == "auto_PASS"),
        },
    }
    if rt_metrics is not None:
        dev_block["d_val_ragtruth_n200"] = {
            **rt_metrics,
            "ltt_routing": _ltt_routing_stats(val_rt, rt_preds),
        }

    report: dict[str, Any] = {
        "phase": (
            "v0.3.2_phase3d_training_and_calibration_report"
            if is_v032
            else ("v0.3.1_phase3c_training_and_calibration_report" if is_v031 else "v0.3.0_phase3b_training_and_calibration_report")
        ),
        "non_confirmatory_only": True,
        "model_dir": str(model_dir),
        "selected_calibrator": selected_cal,
        "chosen_ltt_alpha": chosen_alpha,
        "chosen_thresholds": {"tau_pass": tau_pass, "tau_fail": tau_fail},
        "onnx_parity_and_latency": parity,
        "v03_dev_metrics": dev_block,
        "v02_reference_baselines": {
            "d_val_ei_n200": shootout_v02["d_val_ei_n200"],
            "medhallu_pqa_labeled_n212": shootout_v02["medhallu_pqa_labeled_n212"],
            "counterfactuals_synthetic_n20": v02_cf["synthetic_n20"]["whole_doc_direct"]["overall"],
            "counterfactuals_real_ei_swaps_n194": v02_cf["real_d_val_g2_ei_swaps"]["whole_doc_direct"]["overall"],
        },
    }
    if is_v03x:
        report["pilot_dev_gate"] = {
            "gate_1_ei": gate_1,
            "gate_2_counterfactuals": gate_2,
            "gate_3_medhallu": gate_3,
            "gate_4_ood": gate_4,
            "all_gates_passed": all_gates_passed,
        }
    assert_public_safe_report(report)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"Saved {out_path}; EI AUROC={ei_metrics['pass_fail_auroc']} (v0.2={shootout_v02['d_val_ei_n200']['pass_fail_auroc']}), "
        f"MH AUROC={mh_metrics['pass_fail_auroc']} FAIL_rec={mh_metrics['raw_fail_recall']}, "
        f"RealSwap={cf_real['overall']['expected_flip_rate']} SynCF={cf_syn['overall']['expected_flip_rate']} "
        f"OOD_FPR={ei_ood_fpr} GATES={all_gates_passed}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
