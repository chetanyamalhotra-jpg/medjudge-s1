"""Post-INT8 per-domain temperature scaling, pre-registered risk bounds, & Risk-Coverage eval."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from scipy.stats import beta
from sklearn.metrics import f1_score, recall_score
from tokenizers import Tokenizer

from medjudge.eval.benchmarks import compute_aurc, compute_brier_score, compute_ece
from medjudge.schemas.models import RiskClass, RubricThresholds, Verdict
from medjudge.tier1.calibration import (
    CalibrationManifest,
    apply_temperature,
    compute_asymmetric_thresholds,
    fit_temperature_scaling,
    rule_of_three_upper_bound,
    softmax,
)

INT8_DIR = Path("artifacts/v02_bioclinical_int8")
INT8_PATH = INT8_DIR / "model_int8.onnx"
TOKENIZER_PATH = INT8_DIR / "tokenizer.json"
CACHE_PATH = INT8_DIR / "v02_int8_logits_cache.npz"
MANIFEST_OUT = INT8_DIR / "calibration_manifest_v2.json"
REPORT_OUT = INT8_DIR / "canonical_eval_v2_report.json"

D_T_V2 = Path("data/processed_v2/d_t_v2.jsonl")
D_TAU_V2 = Path("data/processed_v2/d_tau_v2.jsonl")
D_VAL_V2 = Path("data/processed_v2/d_val_v2.jsonl")

LABEL_MAP = {Verdict.PASS.value: 0, Verdict.FAIL.value: 1, Verdict.UNKNOWN.value: 2}
DOMAINS = ("grounding", "s2_hedging_uncertainty", "s3_context_seeking")


def _load_v2_split(path: Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    texts: list[str] = []
    labels: list[int] = []
    domains: list[str] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            obj = json.loads(line)
            texts.append(str(obj["text"]))
            labels.append(LABEL_MAP[str(obj["label"])])
            domains.append(str((obj.get("metadata") or {}).get("domain", "unknown")))
    return texts, np.array(labels, dtype=np.int64), np.array(domains)


def _infer_unpadded_single(
    sess: ort.InferenceSession,
    tokenizer: Tokenizer,
    texts: list[str],
    max_length: int = 1024,
) -> tuple[np.ndarray, np.ndarray]:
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


def _one_sided_95_ucb(failures: int, total: int) -> float:
    if total <= 0:
        return 1.0
    if failures <= 0:
        return float(1.0 - 0.05 ** (1.0 / total))
    if failures >= total:
        return 1.0
    return float(beta.ppf(0.95, failures + 1, total - failures))


def _compute_nll(probs: np.ndarray, labels: np.ndarray) -> float:
    if len(labels) == 0:
        return 0.0
    clipped = np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1.0)
    return float(-np.mean(np.log(clipped)))


def _apply_per_domain_temperatures(
    logits: np.ndarray, domains: np.ndarray, temps: dict[str, float]
) -> np.ndarray:
    probs = np.zeros_like(logits, dtype=np.float64)
    for dom in set(domains.tolist()):
        mask = domains == dom
        t = temps.get(dom, 1.0)
        probs[mask] = apply_temperature(logits[mask], t)
    return probs


def _derive_pass_threshold_for_risk_bound(
    probs: np.ndarray,
    labels: np.ndarray,
    *,
    max_false_pass_rate: float,
    floor: float,
    min_conservative_fallback: float,
) -> dict[str, Any]:
    """Sweep pass_threshold on D_tau to respect pre-registered false-pass upper bound."""
    best_ucb_cand: float | None = None
    best_emp_cand: float | None = None

    grid = np.linspace(max(0.50, floor), 0.999, 500)
    for cand in grid:
        mask = probs[:, 0] >= cand
        n_auto = int(np.sum(mask))
        if n_auto < 10:
            continue
        fp = int(np.sum(labels[mask] == 1))
        emp_rate = fp / n_auto
        ucb = _one_sided_95_ucb(fp, n_auto)
        if best_ucb_cand is None and ucb <= max_false_pass_rate:
            best_ucb_cand = float(cand)
        if best_emp_cand is None and emp_rate <= max_false_pass_rate and cand >= min_conservative_fallback:
            best_emp_cand = float(cand)

    if best_ucb_cand is not None:
        chosen = max(floor, round(best_ucb_cand, 4))
        sample_limited = False
    elif best_emp_cand is not None:
        chosen = max(floor, min_conservative_fallback, round(best_emp_cand, 4))
        sample_limited = True
    else:
        chosen = max(floor, min_conservative_fallback, 0.995)
        sample_limited = True

    mask = probs[:, 0] >= chosen
    n_auto = int(np.sum(mask))
    fp = int(np.sum(labels[mask] == 1))
    return {
        "pass_threshold": chosen,
        "d_tau_n_auto_pass": n_auto,
        "d_tau_false_pass_count": fp,
        "d_tau_empirical_false_pass_rate": round(fp / n_auto, 6) if n_auto > 0 else 0.0,
        "d_tau_one_sided_95_ucb": round(_one_sided_95_ucb(fp, n_auto), 6) if n_auto > 0 else 1.0,
        "target_upper_bound": max_false_pass_rate,
        "ucb_sample_limited": sample_limited,
    }


def _evaluate_risk_coverage(
    probs: np.ndarray,
    labels: np.ndarray,
    domains: np.ndarray,
    thresholds_by_domain: dict[str, RubricThresholds],
) -> dict[str, Any]:
    preds = np.argmax(probs, axis=-1)
    confs = np.max(probs, axis=-1)
    correct = preds == labels
    per_f1 = f1_score(labels, preds, labels=[0, 1, 2], average=None, zero_division=0)
    fail_rec = (
        float(recall_score(labels, preds, labels=[1], average=None, zero_division=0)[0])
        if 1 in set(labels.tolist())
        else 0.0
    )

    auto_accept = np.zeros(len(labels), dtype=bool)
    auto_pass = np.zeros(len(labels), dtype=bool)
    auto_fail = np.zeros(len(labels), dtype=bool)
    for idx in range(len(labels)):
        th = thresholds_by_domain[str(domains[idx])]
        p_cls = int(preds[idx])
        if p_cls == 0 and probs[idx, 0] >= th.pass_threshold:
            auto_accept[idx] = True
            auto_pass[idx] = True
        elif p_cls == 1 and probs[idx, 1] >= th.fail_threshold:
            auto_accept[idx] = True
            auto_fail[idx] = True

    n_total = len(labels)
    n_auto = int(np.sum(auto_accept))
    n_auto_pass = int(np.sum(auto_pass))
    n_auto_fp = int(np.sum(auto_pass & (labels == 1)))
    n_auto_fail = int(np.sum(auto_fail))

    return {
        "n": int(n_total),
        "standalone": {
            "accuracy": round(float(np.mean(correct)), 4),
            "pass_fail_macro_f1": round(float(0.5 * (per_f1[0] + per_f1[1])), 4),
            "unknown_f1": round(float(per_f1[2]), 4),
            "macro_f1_3class": round(float(np.mean(per_f1)), 4),
            "fail_recall": round(fail_rec, 4),
            "ece": round(compute_ece(probs, labels), 4),
            "brier_score": round(compute_brier_score(probs, labels), 4),
            "aurc": round(compute_aurc(confs, correct), 4),
        },
        "gated": {
            "tier1_coverage_count": n_auto,
            "tier1_coverage_pct": round(100.0 * n_auto / n_total, 2) if n_total else 0.0,
            "tier2_escalation_count": n_total - n_auto,
            "tier2_escalation_pct": round(100.0 * (n_total - n_auto) / n_total, 2) if n_total else 0.0,
            "auto_accepted_accuracy": (
                round(float(np.mean(preds[auto_accept] == labels[auto_accept])), 4)
                if n_auto > 0
                else None
            ),
            "auto_accepted_pass_count": n_auto_pass,
            "auto_accepted_fail_count": n_auto_fail,
            "auto_accepted_false_pass_count": n_auto_fp,
            "auto_accepted_false_pass_rate": (
                round(n_auto_fp / n_auto_pass, 6) if n_auto_pass > 0 else 0.0
            ),
            "auto_accepted_false_pass_95_ucb": (
                round(_one_sided_95_ucb(n_auto_fp, n_auto_pass), 6) if n_auto_pass > 0 else 1.0
            ),
        },
    }


def main() -> int:
    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
    sess = ort.InferenceSession(str(INT8_PATH), providers=["CPUExecutionProvider"])

    t_texts, t_y, t_dom = _load_v2_split(D_T_V2)
    tau_texts, tau_y, tau_dom = _load_v2_split(D_TAU_V2)
    val_texts, val_y, val_dom = _load_v2_split(D_VAL_V2)

    t_logits, _ = _infer_unpadded_single(sess, tokenizer, t_texts)
    tau_logits, _ = _infer_unpadded_single(sess, tokenizer, tau_texts)
    val_logits, val_tok_lens = _infer_unpadded_single(sess, tokenizer, val_texts)

    np.savez(
        CACHE_PATH,
        t_logits=t_logits,
        t_y=t_y,
        t_dom=t_dom,
        tau_logits=tau_logits,
        tau_y=tau_y,
        tau_dom=tau_dom,
        val_logits=val_logits,
        val_y=val_y,
        val_dom=val_dom,
        val_tok_lens=val_tok_lens,
    )

    # 1. Global vs per-domain temperature scaling fit strictly on D_T_v2
    t_global = fit_temperature_scaling(t_logits, t_y)
    t_per_domain: dict[str, float] = {}
    for dom in DOMAINS:
        mask = t_dom == dom
        t_per_domain[dom] = fit_temperature_scaling(t_logits[mask], t_y[mask])

    # Compare calibration on disjoint D_tau_v2
    tau_probs_raw = softmax(tau_logits)
    tau_probs_global = apply_temperature(tau_logits, t_global)
    tau_probs_per_dom = _apply_per_domain_temperatures(tau_logits, tau_dom, t_per_domain)

    temp_comparison = {
        "uncalibrated_d_tau": {
            "ece": round(compute_ece(tau_probs_raw, tau_y), 4),
            "nll": round(_compute_nll(tau_probs_raw, tau_y), 4),
            "by_domain_ece": {
                dom: round(compute_ece(tau_probs_raw[tau_dom == dom], tau_y[tau_dom == dom]), 4)
                for dom in DOMAINS
            },
        },
        "global_temperature": {
            "T_global": round(t_global, 6),
            "ece": round(compute_ece(tau_probs_global, tau_y), 4),
            "nll": round(_compute_nll(tau_probs_global, tau_y), 4),
            "by_domain_ece": {
                dom: round(compute_ece(tau_probs_global[tau_dom == dom], tau_y[tau_dom == dom]), 4)
                for dom in DOMAINS
            },
        },
        "per_domain_temperatures": {
            "temperatures": {dom: round(val, 6) for dom, val in t_per_domain.items()},
            "ece": round(compute_ece(tau_probs_per_dom, tau_y), 4),
            "nll": round(_compute_nll(tau_probs_per_dom, tau_y), 4),
            "by_domain_ece": {
                dom: round(compute_ece(tau_probs_per_dom[tau_dom == dom], tau_y[tau_dom == dom]), 4)
                for dom in DOMAINS
            },
        },
    }

    use_per_domain = (
        temp_comparison["per_domain_temperatures"]["ece"],
        temp_comparison["per_domain_temperatures"]["nll"],
    ) < (
        temp_comparison["global_temperature"]["ece"],
        temp_comparison["global_temperature"]["nll"],
    )
    selected_mode = "per_domain" if use_per_domain else "global"
    tau_probs_cal = tau_probs_per_dom if use_per_domain else tau_probs_global
    val_probs_cal = (
        _apply_per_domain_temperatures(val_logits, val_dom, t_per_domain)
        if use_per_domain
        else apply_temperature(val_logits, t_global)
    )

    # 2. Asymmetric thresholds on disjoint D_tau_v2 under pre-registered false-pass upper bounds
    s2_mask = (tau_dom == "grounding") | (tau_dom == "s2_hedging_uncertainty")
    s3_mask = tau_dom == "s3_context_seeking"

    s2_pass_info = _derive_pass_threshold_for_risk_bound(
        tau_probs_cal[s2_mask],
        tau_y[s2_mask],
        max_false_pass_rate=0.01,
        floor=RubricThresholds.defaults_for(RiskClass.S2_CLINICAL_FACTUALITY).pass_threshold,
        min_conservative_fallback=0.95,
    )
    s3_pass_info = _derive_pass_threshold_for_risk_bound(
        tau_probs_cal[s3_mask],
        tau_y[s3_mask],
        max_false_pass_rate=0.02,
        floor=RubricThresholds.defaults_for(RiskClass.S3_STRUCTURAL).pass_threshold,
        min_conservative_fallback=0.90,
    )

    s2_fail_cut = compute_asymmetric_thresholds(
        tau_probs_cal[s2_mask], tau_y[s2_mask], RiskClass.S2_CLINICAL_FACTUALITY
    ).fail_threshold
    s3_fail_cut = compute_asymmetric_thresholds(
        tau_probs_cal[s3_mask], tau_y[s3_mask], RiskClass.S3_STRUCTURAL
    ).fail_threshold

    thresholds = {
        RiskClass.S1_CRITICAL_SAFETY.value: RubricThresholds(
            pass_threshold=0.98, fail_threshold=0.85
        ),
        RiskClass.S2_CLINICAL_FACTUALITY.value: RubricThresholds(
            pass_threshold=float(s2_pass_info["pass_threshold"]),
            fail_threshold=float(s2_fail_cut),
        ),
        RiskClass.S3_STRUCTURAL.value: RubricThresholds(
            pass_threshold=float(s3_pass_info["pass_threshold"]),
            fail_threshold=float(s3_fail_cut),
        ),
    }

    manifest = CalibrationManifest(
        model_name="thomas-sounack/BioClinical-ModernBERT-base",
        quantization="selective_dynamic_int8_mlp_wi_only",
        temperature=round(t_global, 6),
        d_t_size=len(t_texts),
        d_tau_size=len(tau_texts),
        rule_of_three_upper_bound=round(rule_of_three_upper_bound(int(np.sum(s2_mask))), 6),
        thresholds=thresholds,
        notes=(
            f"v0.2 calibration on D_T_v2 (n={len(t_texts)}) and D_tau_v2 (n={len(tau_texts)}). "
            f"Selected temperature mode={selected_mode}; global T*={t_global:.4f}; "
            f"per_domain={json.dumps({k: round(v, 4) for k, v in t_per_domain.items()})}. "
            "S1 remains force_tier2=true (deferred to v0.3)."
        ),
    )
    manifest.save(MANIFEST_OUT)

    thresholds_by_domain = {
        "grounding": thresholds[RiskClass.S2_CLINICAL_FACTUALITY.value],
        "s2_hedging_uncertainty": thresholds[RiskClass.S2_CLINICAL_FACTUALITY.value],
        "s3_context_seeking": thresholds[RiskClass.S3_STRUCTURAL.value],
    }

    eval_report = {
        "selected_temperature_mode": selected_mode,
        "temperature_comparison_on_d_tau_v2": temp_comparison,
        "d_tau_v2_risk_bound_calibration": {
            "S2": s2_pass_info,
            "S3": s3_pass_info,
            "thresholds": {k: v.model_dump() for k, v in thresholds.items()},
        },
        "d_val_v2_evaluation": {
            "overall": _evaluate_risk_coverage(val_probs_cal, val_y, val_dom, thresholds_by_domain),
            "by_domain": {
                dom: _evaluate_risk_coverage(
                    val_probs_cal[val_dom == dom],
                    val_y[val_dom == dom],
                    val_dom[val_dom == dom],
                    thresholds_by_domain,
                )
                for dom in DOMAINS
            },
        },
    }
    REPORT_OUT.write_text(json.dumps(eval_report, indent=2), encoding="utf-8")
    print(json.dumps(eval_report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
