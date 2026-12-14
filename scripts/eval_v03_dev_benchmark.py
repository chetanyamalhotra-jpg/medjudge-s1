"""Step 5 (Phase 3B): GPU-accelerated dev & zero-shot benchmark (v0.2 vs v0.3, non-confirmatory only)."""

from __future__ import annotations

import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import gc
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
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
from medjudge.tier1.runtime import HFTokenizerAdapter
from medjudge.windowing.aggregator import ClaimPrediction, aggregate_claim_predictions
from medjudge.windowing.decomposer import decompose_clinical_claims
from medjudge.windowing.retriever import retrieve_evidence_window
from scripts.benchmark_v03_shootout import (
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
        vec_cal: VectorCalibrator,
        hybrid_gate: HybridOodGate,
        tau_pass: float | None,
        tau_fail: float | None,
    ) -> None:
        self.name = "v03_windowed_gpu_calibrated"
        self.model = model
        self.tokenizer = tokenizer
        self.tok_cpu = tok_cpu
        self.vec_cal = vec_cal
        self.hybrid_gate = hybrid_gate
        self.tau_pass = tau_pass
        self.tau_fail = tau_fail

    def fingerprint(self) -> str:
        return self.name

    def predict_batch(self, items: Sequence[AuditItem]) -> list[AuditPrediction]:
        t0 = time.perf_counter()
        item_claims: list[list[tuple[Any, Any]]] = []
        all_pairs: list[tuple[str, str]] = []
        for it in items:
            cand = it.candidate_response or it.clinical_note
            claims = decompose_clinical_claims(cand, max_claims=6)
            pairs_it: list[tuple[Any, Any]] = []
            for cl in claims:
                win = retrieve_evidence_window(
                    it.reference_context,
                    cl.text,
                    self.tok_cpu,
                    top_k=TOP_K,
                    max_pair_tokens=MAX_LENGTH,
                    claim_id=cl.claim_id,
                )
                pairs_it.append((cl, win))
                all_pairs.append((win.window_text, cl.text))
            item_claims.append(pairs_it)

        captured: list[torch.Tensor] = []

        def _hook(_m: Any, inp: tuple[torch.Tensor, ...]) -> None:
            captured.append(inp[0].detach())

        handle = self.model.classifier.register_forward_pre_hook(_hook)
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
                        max_length=MAX_LENGTH,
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
                pr = self.vec_cal.predict_proba(raw_lg)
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


def main() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for Step 5 benchmark.")
    bundle = json.loads(BUNDLE_PATH.read_text(encoding="utf-8"))
    vec_cal = VectorCalibrator.model_validate(bundle["vector_calibrator"])
    hybrid_gate = HybridOodGate.model_validate_json(HYBRID_GATE_PATH.read_text(encoding="utf-8"))

    # Pick strictest certified LTT gate (prefer 0.02 -> 0.03 -> 0.05)
    ltt_map = bundle["ltt_natural_d_tau"]
    chosen_alpha = "alpha_0_05"
    for key in ("alpha_0_02", "alpha_0_03", "alpha_0_05"):
        if ltt_map[key]["pass_gate"]["tau"] is not None or ltt_map[key]["fail_gate"]["tau"] is not None:
            chosen_alpha = key
            break
    tau_pass = ltt_map[chosen_alpha]["pass_gate"]["tau"]
    tau_fail = ltt_map[chosen_alpha]["fail_gate"]["tau"]

    tok = AutoTokenizer.from_pretrained(str(MERGED_DIR))
    mod = AutoModelForSequenceClassification.from_pretrained(
        str(MERGED_DIR), dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda")
    mod.eval()
    tok_cpu = HFTokenizerAdapter(MERGED_DIR / "tokenizer.json")
    adapter = _V03GpuPipelineAdapter(mod, tok, tok_cpu, vec_cal, hybrid_gate, tau_pass, tau_fail)

    val_ei = _load_stratified_val_ei(tok_cpu, n_target=200)
    medhallu = _load_medhallu_pqa()
    ei_swaps = load_counterfactual_cases_jsonl(EI_SWAPS_PATH)
    medec_empty = _load_medec_subset(n_target=200)
    medec_self = [it.model_copy(update={"reference_context": it.candidate_response}) for it in medec_empty]

    ei_preds = adapter.predict_batch(val_ei)
    mh_preds = adapter.predict_batch(medhallu)
    cf_syn = run_counterfactual_audit(adapter, BUILTIN_COUNTERFACTUAL_BANK)
    cf_real = run_counterfactual_audit(adapter, ei_swaps)
    med_e_preds = adapter.predict_batch(medec_empty)
    med_s_preds = adapter.predict_batch(medec_self)

    del mod
    gc.collect()
    torch.cuda.empty_cache()

    ei_metrics = _score_predictions(val_ei, ei_preds)
    mh_metrics = _score_predictions(medhallu, mh_preds)
    ei_unk_mask = np.array([it.label == Verdict.UNKNOWN for it in val_ei], dtype=bool)
    mh_unk_mask = np.array([it.label == Verdict.UNKNOWN for it in medhallu], dtype=bool)
    ei_unk_rec = round(float(np.mean([ei_preds[i].verdict == Verdict.UNKNOWN for i in np.where(ei_unk_mask)[0]])), 4) if np.any(ei_unk_mask) else None
    mh_unk_rec = round(float(np.mean([mh_preds[i].verdict == Verdict.UNKNOWN for i in np.where(mh_unk_mask)[0]])), 4) if np.any(mh_unk_mask) else None

    shootout_v02 = json.loads(SHOOTOUT_PATH.read_text(encoding="utf-8"))["candidates"][0]
    v02_cf = json.loads(V02_CF_PATH.read_text(encoding="utf-8"))
    parity = json.loads(PARITY_PATH.read_text(encoding="utf-8"))

    report = {
        "phase": "v0.3.0_phase3b_training_and_calibration_report",
        "non_confirmatory_only": True,
        "chosen_ltt_alpha": chosen_alpha,
        "chosen_thresholds": {"tau_pass": tau_pass, "tau_fail": tau_fail},
        "onnx_parity_and_latency": parity,
        "v03_dev_metrics": {
            "d_val_ei_n200": {
                **ei_metrics,
                "unknown_recall": ei_unk_rec,
                "ltt_routing": _ltt_routing_stats(val_ei, ei_preds),
                "cpu_onnx_n32_p50_ms": parity["cpu_onnx_p50_ms_per_item"],
            },
            "medhallu_pqa_labeled_n212_zeroshot": {
                **mh_metrics,
                "unknown_recall": mh_unk_rec,
                "ltt_routing": _ltt_routing_stats(medhallu, mh_preds),
            },
            "counterfactuals_synthetic_n20": cf_syn["overall"],
            "counterfactuals_real_ei_swaps_n194": cf_real["overall"],
            "medec_ms_ood_n200": {
                "empty_reference_ood_flagged_rate": round(sum(1 for p in med_e_preds if p.route_state == "escalated_ood") / len(med_e_preds), 4),
                "empty_reference_auto_pass_count": sum(1 for p in med_e_preds if p.routed_verdict == "auto_PASS"),
                "self_reference_ood_flagged_rate": round(sum(1 for p in med_s_preds if p.route_state == "escalated_ood") / len(med_s_preds), 4),
                "self_reference_auto_pass_count": sum(1 for p in med_s_preds if p.routed_verdict == "auto_PASS"),
            },
        },
        "v02_reference_baselines": {
            "d_val_ei_n200": shootout_v02["d_val_ei_n200"],
            "medhallu_pqa_labeled_n212": shootout_v02["medhallu_pqa_labeled_n212"],
            "counterfactuals_synthetic_n20": v02_cf["synthetic_n20"]["whole_doc_direct"]["overall"],
            "counterfactuals_real_ei_swaps_n194": v02_cf["real_d_val_g2_ei_swaps"]["whole_doc_direct"]["overall"],
        },
    }
    assert_public_safe_report(report)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"Saved {OUT_PATH}; EI AUROC={ei_metrics['pass_fail_auroc']} (v0.2={shootout_v02['d_val_ei_n200']['pass_fail_auroc']}), "
        f"MH AUROC={mh_metrics['pass_fail_auroc']} FAIL_rec={mh_metrics['raw_fail_recall']}, "
        f"RealSwap={cf_real['overall']['expected_flip_rate']} (v0.2={v02_cf['real_d_val_g2_ei_swaps']['whole_doc_direct']['overall']['expected_flip_rate']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
