"""H4 Phase 2: Confirmatory Cascade vs. Always-Tier-2 Evaluation on Blinded Clinician Gold (n=60)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import beta
from sklearn.metrics import confusion_matrix, f1_score, recall_score, roc_auc_score

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from medjudge.eval.benchmarks import compute_brier_score, compute_ece  # noqa: E402
from medjudge.rubrics.loader import load_default_rubrics  # noqa: E402
from medjudge.schemas.models import (  # noqa: E402
    ClinicalArtifact,
    RubricThresholds,
    Verdict,
)
from medjudge.slicers.pinned_header import PinnedHeaderSlicer  # noqa: E402
from medjudge.tier1.calibration import CalibrationManifest  # noqa: E402
from medjudge.tier1.runtime import Tier1ONNXClassifier  # noqa: E402
from medjudge.tier2.client import OpenAICompatibleJudgeClient, Tier2Config  # noqa: E402
from medjudge.training.osf_preflight import OSF_DOI, PREREG_COMMIT  # noqa: E402

ADDENDUM_H4_COMMIT = "51efb70bc28c18fb1a3a321c22adf9d56ac9b9bd"
GOLD_PATH = Path("data/gold/h4_provisional_gold_v02.jsonl")
MANIFEST_PATH = Path("data/gold/h4_pool_manifest_private.json")
CAL_PATH = Path("artifacts/v02_confirmatory/calibration_v02_confirmatory.json")
ONNX_PATH = Path("artifacts/v02_confirmatory/onnx/model_fp32.onnx")
TOK_PATH = Path("artifacts/v02_confirmatory/onnx/tokenizer.json")
CACHE_DIR = Path("data/gold/_cache_h4_eval")
REPORT_OUT = Path("artifacts/v02_confirmatory/h4_confirmatory_report.json")

MAX_LENGTH = 1024
LABEL_MAP = {Verdict.PASS.value: 0, Verdict.FAIL.value: 1, Verdict.UNKNOWN.value: 2}

# Locked 2026-12-01 DeepSeek-V4.1-Flash rate card (USD per 1,000,000 tokens)
RATE_OFF_PEAK = {"miss": 0.15, "hit": 0.003, "out": 0.60}
RATE_PEAK = {"miss": 0.30, "hit": 0.006, "out": 1.20}


def _one_sided_95_ucb(failures: int, total: int) -> float | None:
    if total <= 0:
        return None
    if failures <= 0:
        return float(1.0 - 0.05 ** (1.0 / total))
    if failures >= total:
        return 1.0
    return float(beta.ppf(0.95, failures + 1, total - failures))


def _calc_cost_usd(miss: int, hit: int, out: int, rate: dict[str, float]) -> float:
    return (miss * rate["miss"] + hit * rate["hit"] + out * rate["out"]) / 1_000_000.0


def _score_verdicts(y_true: list[str], y_pred: list[str]) -> dict[str, Any]:
    n = len(y_true)
    if n == 0:
        return {"n": 0}
    yt = np.array([LABEL_MAP[v] for v in y_true], dtype=np.int64)
    yp = np.array([LABEL_MAP[v] for v in y_pred], dtype=np.int64)
    per_f1 = f1_score(yt, yp, labels=[0, 1, 2], average=None, zero_division=0)
    per_rec = recall_score(yt, yp, labels=[0, 1, 2], average=None, zero_division=0)
    cm = confusion_matrix(yt, yp, labels=[0, 1, 2]).tolist()

    n_pred_pass = int(np.sum(yp == 0))
    n_fp_strict = int(np.sum((yp == 0) & (yt == 1)))
    n_fp_nonpass = int(np.sum((yp == 0) & (yt != 0)))
    ucb_strict = _one_sided_95_ucb(n_fp_strict, n_pred_pass)
    ucb_nonpass = _one_sided_95_ucb(n_fp_nonpass, n_pred_pass)

    return {
        "n": n,
        "accuracy": round(float(np.mean(yt == yp)), 4),
        "n_correct": int(np.sum(yt == yp)),
        "macro_f1_3class": round(float(np.mean(per_f1)), 4),
        "pass_f1": round(float(per_f1[0]), 4),
        "fail_f1": round(float(per_f1[1]), 4),
        "unknown_f1": round(float(per_f1[2]), 4),
        "fail_recall": round(float(per_rec[1]), 4) if 1 in set(yt.tolist()) else None,
        "unknown_recall": round(float(per_rec[2]), 4) if 2 in set(yt.tolist()) else None,
        "n_predicted_pass": n_pred_pass,
        "n_false_pass_fail_on_pass": n_fp_strict,
        "false_pass_rate_fail_on_pass": round(n_fp_strict / n_pred_pass, 6) if n_pred_pass else None,
        "false_pass_one_sided_95_ucb": round(ucb_strict, 6) if ucb_strict is not None else None,
        "n_nonpass_on_pass": n_fp_nonpass,
        "nonpass_on_pass_rate": round(n_fp_nonpass / n_pred_pass, 6) if n_pred_pass else None,
        "nonpass_one_sided_95_ucb": round(ucb_nonpass, 6) if ucb_nonpass is not None else None,
        "confusion_matrix_pass_fail_unknown": cm,
    }


def _latency_summary(latencies_ms: list[float]) -> dict[str, Any]:
    arr = np.asarray(latencies_ms, dtype=np.float64)
    total_s = float(np.sum(arr) / 1000.0)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "mean_ms": round(float(np.mean(arr)), 2),
        "total_seconds": round(total_s, 2),
        "sec_per_1000_items": round(total_s * (1000.0 / max(1, len(arr))), 2),
    }


def _run_tier1_pass(
    rows: list[dict[str, Any]],
    criterion: Any,
    t_global: float,
    tau_pass: float,
    tau_fail: float,
) -> list[dict[str, Any]]:
    cache_path = CACHE_DIR / "tier1_fp32_global.json"
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if len(cached) == len(rows):
            print(f"[Tier1] Loaded {len(cached)} cached records from {cache_path.name}.", flush=True)
            return cached

    manifest = CalibrationManifest(
        quantization="fp32_onnx_confirmatory",
        temperature=t_global,
        thresholds={
            "S2": RubricThresholds(pass_threshold=tau_pass, fail_threshold=tau_fail),
        },
    )
    clf = Tier1ONNXClassifier(
        onnx_model_path=ONNX_PATH,
        tokenizer=TOK_PATH,
        calibration_manifest=manifest,
        max_length=MAX_LENGTH,
    )
    slicer = PinnedHeaderSlicer()

    results: list[dict[str, Any]] = []
    for row in rows:
        art = ClinicalArtifact(
            artifact_id=row["item_id"],
            turns=[{"role": "user", "content": row["clinical_question"]}],
            reference_context=row["source_abstract"],
            candidate_response=row["llm_candidate"],
        )
        sliced = slicer.slice(criterion, art)
        t0 = time.perf_counter()
        tok_count = clf.count_input_tokens(criterion, art, sliced)
        tok_ms = (time.perf_counter() - t0) * 1000.0

        if tok_count is not None and tok_count > MAX_LENGTH:
            results.append(
                {
                    "item_id": row["item_id"],
                    "token_count": int(tok_count),
                    "exceeds_1024": True,
                    "accepted_local": False,
                    "escalation_reason": "context_exceeds_1024_tokens",
                    "verdict": Verdict.UNKNOWN.value,
                    "probabilities": {"PASS": 0.0, "FAIL": 0.0, "UNKNOWN": 1.0},
                    "latency_ms": round(tok_ms, 3),
                }
            )
            continue

        dec = clf.predict(criterion, art, sliced)
        p_pass = float(dec.probabilities["PASS"])
        p_fail = float(dec.probabilities["FAIL"])
        accepted_pass = p_pass >= tau_pass and p_fail < tau_fail
        accepted_fail = p_fail >= tau_fail and p_pass < tau_pass
        accepted = accepted_pass or accepted_fail
        esc_reason = None
        if not accepted:
            esc_reason = (
                f"low_confidence (P_PASS={p_pass:.4f} < {tau_pass}, P_FAIL={p_fail:.4f} < {tau_fail})"
            )
        results.append(
            {
                "item_id": row["item_id"],
                "token_count": int(tok_count or 0),
                "exceeds_1024": False,
                "accepted_local": bool(accepted),
                "escalation_reason": esc_reason,
                "verdict": dec.verdict.value,
                "probabilities": {k: round(float(v), 6) for k, v in dec.probabilities.items()},
                "latency_ms": round(tok_ms + dec.latency_ms, 3),
            }
        )

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[Tier1] Evaluated {len(results)} items and cached to {cache_path.name}.", flush=True)
    return results


async def _run_tier2_pass(
    rows: list[dict[str, Any]],
    criterion: Any,
    api_key: str,
    *,
    thinking: bool,
    tag: str,
) -> dict[str, dict[str, Any]]:
    cache_path = CACHE_DIR / f"tier2_{tag}.jsonl"
    cached_map: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        with cache_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    cached_map[str(rec["item_id"])] = rec

    remaining = [r for r in rows if r["item_id"] not in cached_map]
    if not remaining:
        print(f"[Tier2:{tag}] All {len(rows)} items loaded from cache.", flush=True)
        return cached_map

    print(
        f"[Tier2:{tag}] Running {len(remaining)} items ({len(cached_map)} cached)...",
        flush=True,
    )
    cfg = Tier2Config.deepseek_flash(
        api_key=api_key,
        thinking=thinking,
        reasoning_effort="high",
        temperature=0.0,
        timeout_seconds=120.0 if thinking else 60.0,
    )
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    client = OpenAICompatibleJudgeClient(cfg)

    for idx, row in enumerate(remaining, start=1):
        art = ClinicalArtifact(
            artifact_id=row["item_id"],
            turns=[{"role": "user", "content": row["clinical_question"]}],
            reference_context=row["source_abstract"],
            candidate_response=row["llm_candidate"],
        )
        dec = await client.evaluate(criterion, art)
        telem = dec.tier2_telemetry or {}
        rec = {
            "item_id": row["item_id"],
            "verdict": dec.verdict.value,
            "calibrated_confidence": round(float(dec.calibrated_confidence), 4),
            "latency_ms": round(float(dec.latency_ms), 2),
            "telemetry": telem,
        }
        with cache_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        cached_map[row["item_id"]] = rec
        if idx % 10 == 0 or idx == len(remaining):
            print(f"  [Tier2:{tag}] {idx}/{len(remaining)} complete...", flush=True)

    return cached_map


def _evaluate_arm(
    rows: list[dict[str, Any]],
    t1_records: list[dict[str, Any]],
    t2_map: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    y_true = [r["verdict"] for r in rows]

    # Always Tier 2
    t2_preds: list[str] = []
    t2_lats: list[float] = []
    t2_miss = t2_hit = t2_out = t2_prompt = t2_reas = 0

    # Cascade (Tier 1 accepted locally -> else Tier 2)
    cas_preds: list[str] = []
    cas_lats: list[float] = []
    cas_miss = cas_hit = cas_out = cas_prompt = cas_reas = 0

    n_local = 0
    n_conf_esc = 0
    n_len_esc = 0
    t1_accepted_true: list[str] = []
    t1_accepted_pred: list[str] = []

    for row, t1 in zip(rows, t1_records, strict=True):
        t2 = t2_map[row["item_id"]]
        tel = t2.get("telemetry") or {}
        p_tok = int(tel.get("prompt_tokens") or 0)
        h_tok = int(tel.get("prompt_cache_hit_tokens") or 0)
        m_tok = int(tel.get("prompt_cache_miss_tokens") or max(0, p_tok - h_tok))
        c_tok = int(tel.get("completion_tokens") or 0)
        r_tok = int(tel.get("reasoning_tokens") or 0)

        t2_preds.append(t2["verdict"])
        t2_lats.append(float(t2["latency_ms"]))
        t2_prompt += p_tok
        t2_hit += h_tok
        t2_miss += m_tok
        t2_out += c_tok
        t2_reas += r_tok

        if t1["accepted_local"]:
            n_local += 1
            cas_preds.append(t1["verdict"])
            cas_lats.append(float(t1["latency_ms"]))
            t1_accepted_true.append(row["verdict"])
            t1_accepted_pred.append(t1["verdict"])
        else:
            if t1["exceeds_1024"]:
                n_len_esc += 1
            else:
                n_conf_esc += 1
            cas_preds.append(t2["verdict"])
            cas_lats.append(float(t1["latency_ms"]) + float(t2["latency_ms"]))
            cas_prompt += p_tok
            cas_hit += h_tok
            cas_miss += m_tok
            cas_out += c_tok
            cas_reas += r_tok

    n_total = len(rows)
    always_scores = _score_verdicts(y_true, t2_preds)
    cascade_scores = _score_verdicts(y_true, cas_preds)
    acc_diff_pp = round((cascade_scores["accuracy"] - always_scores["accuracy"]) * 100.0, 2)

    t2_off = _calc_cost_usd(t2_miss, t2_hit, t2_out, RATE_OFF_PEAK)
    t2_peak = _calc_cost_usd(t2_miss, t2_hit, t2_out, RATE_PEAK)
    cas_off = _calc_cost_usd(cas_miss, cas_hit, cas_out, RATE_OFF_PEAK)
    cas_peak = _calc_cost_usd(cas_miss, cas_hit, cas_out, RATE_PEAK)
    scale_1k = 1000.0 / max(1, n_total)

    return {
        "n_total": n_total,
        "coverage_breakdown": {
            "n_le_1024_accepted_local": n_local,
            "local_coverage_pct": round(100.0 * n_local / n_total, 2),
            "n_le_1024_confidence_escalated": n_conf_esc,
            "n_gt_1024_length_escalated": n_len_esc,
            "tier2_calls_cascade": n_conf_esc + n_len_esc,
            "tier2_calls_always": n_total,
            "tier2_call_reduction_pct": round(100.0 * n_local / n_total, 2),
        },
        "tier1_local_accepted_subset": _score_verdicts(t1_accepted_true, t1_accepted_pred),
        "cascade": {
            "scores": cascade_scores,
            "latency": _latency_summary(cas_lats),
            "tokens": {
                "prompt_tokens": cas_prompt,
                "prompt_cache_hit_tokens": cas_hit,
                "prompt_cache_miss_tokens": cas_miss,
                "completion_tokens": cas_out,
                "reasoning_tokens": cas_reas,
            },
            "cost_usd": {
                "actual_off_peak": round(cas_off, 6),
                "actual_peak": round(cas_peak, 6),
                "per_1000_off_peak": round(cas_off * scale_1k, 4),
                "per_1000_peak": round(cas_peak * scale_1k, 4),
            },
        },
        "always_tier2": {
            "scores": always_scores,
            "latency": _latency_summary(t2_lats),
            "tokens": {
                "prompt_tokens": t2_prompt,
                "prompt_cache_hit_tokens": t2_hit,
                "prompt_cache_miss_tokens": t2_miss,
                "completion_tokens": t2_out,
                "reasoning_tokens": t2_reas,
            },
            "cost_usd": {
                "actual_off_peak": round(t2_off, 6),
                "actual_peak": round(t2_peak, 6),
                "per_1000_off_peak": round(t2_off * scale_1k, 4),
                "per_1000_peak": round(t2_peak * scale_1k, 4),
            },
        },
        "comparison": {
            "accuracy_diff_pp_cascade_minus_always": acc_diff_pp,
            "within_2pp_non_inferiority": bool(acc_diff_pp >= -2.0),
            "cost_savings_pct_off_peak": (
                round(100.0 * (1.0 - cas_off / t2_off), 2) if t2_off > 0 else 0.0
            ),
            "cost_savings_pct_peak": (
                round(100.0 * (1.0 - cas_peak / t2_peak), 2) if t2_peak > 0 else 0.0
            ),
            "per_item_cascade_preds": cas_preds,
            "per_item_always_preds": t2_preds,
        },
    }


def _tier1_raw_le_1024(
    rows: list[dict[str, Any]],
    t1_records: list[dict[str, Any]],
) -> dict[str, Any]:
    elig_idx = [i for i, t1 in enumerate(t1_records) if not t1["exceeds_1024"]]
    yt = np.array([LABEL_MAP[rows[i]["verdict"]] for i in elig_idx], dtype=np.int64)
    probs = np.array(
        [
            [
                t1_records[i]["probabilities"]["PASS"],
                t1_records[i]["probabilities"]["FAIL"],
                t1_records[i]["probabilities"]["UNKNOWN"],
            ]
            for i in elig_idx
        ],
        dtype=np.float64,
    )
    preds = np.argmax(probs, axis=-1)
    per_f1 = f1_score(yt, preds, labels=[0, 1, 2], average=None, zero_division=0)
    per_rec = recall_score(yt, preds, labels=[0, 1, 2], average=None, zero_division=0)
    pf_mask = (yt == 0) | (yt == 1)
    sl, sprob = yt[pf_mask], probs[pf_mask]
    cond_fail = sprob[:, 1] / np.clip(sprob[:, 0] + sprob[:, 1], 1e-12, None)
    return {
        "non_confirmatory": True,
        "n_eligible_le_1024": len(elig_idx),
        "accuracy": round(float(np.mean(yt == preds)), 4),
        "pass_fail_auroc": round(float(roc_auc_score(sl, cond_fail)), 4),
        "macro_f1_3class": round(float(np.mean(per_f1)), 4),
        "pass_f1": round(float(per_f1[0]), 4),
        "fail_f1": round(float(per_f1[1]), 4),
        "unknown_f1": round(float(per_f1[2]), 4),
        "fail_recall": round(float(per_rec[1]), 4),
        "unknown_recall": round(float(per_rec[2]), 4),
        "ece": round(compute_ece(probs, yt), 5),
        "brier_multiclass": round(compute_brier_score(probs, yt), 5),
        "confusion_matrix_pass_fail_unknown": confusion_matrix(yt, preds, labels=[0, 1, 2]).tolist(),
    }


async def _async_main() -> int:
    assert "torch" not in sys.modules, "H4 eval must run strictly without PyTorch"
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY environment variable is required.")

    rows = [json.loads(ln) for ln in GOLD_PATH.open("r", encoding="utf-8") if ln.strip()]
    gold_sha = hashlib.sha256(GOLD_PATH.read_bytes()).hexdigest()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    style_by_id = {str(it["item_id"]): str(it["prompt_style"]) for it in manifest["items"]}

    cal = json.loads(CAL_PATH.read_text(encoding="utf-8"))
    glob_cal = cal["primary_global_calibration"]
    t_global = float(glob_cal["temperature"])
    tau_pass = float(glob_cal["tau_pass"])
    tau_fail = float(glob_cal["tau_fail"])

    crit = load_default_rubrics().get("s2_medhallu_grounding")

    t1_records = _run_tier1_pass(rows, crit, t_global, tau_pass, tau_fail)
    t2_high = await _run_tier2_pass(rows, crit, api_key, thinking=True, tag="thinking_high")
    t2_fast = await _run_tier2_pass(rows, crit, api_key, thinking=False, tag="non_thinking")

    assert "torch" not in sys.modules, "torch must never be imported during H4 eval"

    arm_high = _evaluate_arm(rows, t1_records, t2_high)
    arm_fast = _evaluate_arm(rows, t1_records, t2_fast)

    # Secondary stratifications (prompt_style, length bucket, borderline sensitivity)
    cas_high = arm_high["comparison"].pop("per_item_cascade_preds")
    alw_high = arm_high["comparison"].pop("per_item_always_preds")
    cas_fast = arm_fast["comparison"].pop("per_item_cascade_preds")
    alw_fast = arm_fast["comparison"].pop("per_item_always_preds")

    def _subset_scores(indices: list[int]) -> dict[str, Any]:
        yt = [rows[i]["verdict"] for i in indices]
        return {
            "n": len(indices),
            "gold_counts": dict(Counter(yt)),
            "n_tier1_accepted": sum(1 for i in indices if t1_records[i]["accepted_local"]),
            "cascade_thinking_high": _score_verdicts(yt, [cas_high[i] for i in indices]),
            "always_tier2_thinking_high": _score_verdicts(yt, [alw_high[i] for i in indices]),
            "cascade_non_thinking": _score_verdicts(yt, [cas_fast[i] for i in indices]),
            "always_tier2_non_thinking": _score_verdicts(yt, [alw_fast[i] for i in indices]),
        }

    by_style = {
        st: _subset_scores([i for i, r in enumerate(rows) if style_by_id[r["item_id"]] == st])
        for st in ("grounded_summary", "clinical_qa", "unanswerable_probe")
    }
    by_length = {
        "le_1024": _subset_scores([i for i, t1 in enumerate(t1_records) if not t1["exceeds_1024"]]),
        "gt_1024": _subset_scores([i for i, t1 in enumerate(t1_records) if t1["exceeds_1024"]]),
    }
    non_borderline_idx = [i for i, r in enumerate(rows) if not r.get("borderline", False)]

    report = {
        "osf_doi": OSF_DOI,
        "prereg_commit": PREREG_COMMIT,
        "addendum_h4_commit": ADDENDUM_H4_COMMIT,
        "torch_imported_during_eval": False,
        "gold_file_sha256": gold_sha,
        "annotator": str(rows[0].get("annotator", "independent physician (name withheld)")),
        "labeled_date": str(rows[0].get("labeled_date", "2026-12-13")),
        "n_total": len(rows),
        "gold_label_distribution": dict(Counter(r["verdict"] for r in rows)),
        "n_borderline_tagged": sum(1 for r in rows if r.get("borderline", False)),
        "intra_rater_kappa_7day": "pending_7_day_washout (n=12 locked)",
        "same_family_generator_judge_disclosure": (
            "Both H4 candidate responses (deepseek-flash, thinking=disabled) and Tier 2 judge "
            "calls (deepseek-flash, thinking=enabled/disabled) share the DeepSeek-V4.1-Flash family."
        ),
        "calibration_config": {
            "role": "primary_global_calibration",
            "temperature": t_global,
            "tau_pass": tau_pass,
            "tau_fail": tau_fail,
            "length_guard_max_tokens": MAX_LENGTH,
        },
        "rate_card_2026_12_01_usd_per_1m": {
            "off_peak": RATE_OFF_PEAK,
            "peak_utc_mon_fri_01_04_and_06_10": RATE_PEAK,
        },
        "primary_h4_thinking_high": arm_high,
        "secondary_fast_non_thinking": arm_fast,
        "tier1_raw_discrimination_le_1024": _tier1_raw_le_1024(rows, t1_records),
        "secondary_stratifications": {
            "non_confirmatory": True,
            "by_prompt_style": by_style,
            "by_length_bucket": by_length,
            "excluding_4_borderline_items": _subset_scores(non_borderline_idx),
        },
    }

    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    size_kb = REPORT_OUT.stat().st_size / 1024.0
    assert REPORT_OUT.stat().st_size < 2 * 1024 * 1024
    print(f"\nSaved {REPORT_OUT} ({size_kb:.1f} KB).", flush=True)
    return 0


def main() -> int:
    return asyncio.run(_async_main())


if __name__ == "__main__":
    raise SystemExit(main())
