"""Step 4: Strict split calibration on untouched d_t_g2 and d_tau_g2 using FP32 ONNX."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from scipy.stats import beta

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from medjudge.eval.benchmarks import compute_brier_score, compute_ece  # noqa: E402
from medjudge.schemas.models import Verdict  # noqa: E402
from medjudge.tier1.calibration import (  # noqa: E402
    apply_temperature,
    fit_temperature_scaling,
    softmax,
)
from medjudge.tier1.runtime import HFTokenizerAdapter  # noqa: E402
from medjudge.training.osf_preflight import (  # noqa: E402
    OSF_DOI,
    PREREG_COMMIT,
    verify_osf_sha256_preflight,
)

PARITY_PATH = Path("artifacts/v02_confirmatory/fp32_export_parity.json")
ONNX_DIR = Path("artifacts/v02_confirmatory/onnx")
D_T_PATH = Path("data/processed_g2_tier_a/d_t_g2.jsonl")
D_TAU_PATH = Path("data/processed_g2_tier_a/d_tau_g2.jsonl")
OUT_PATH = Path("artifacts/v02_confirmatory/calibration_v02_confirmatory.json")
CACHE_PATH = ONNX_DIR / "cal_fp32_logits.npz"

MAX_LENGTH = 1024
LABEL_MAP = {Verdict.PASS.value: 0, Verdict.FAIL.value: 1, Verdict.UNKNOWN.value: 2}
_G2_TEXT_RE = re.compile(
    r"\[REFERENCE_CONTEXT\]\s*Knowledge:\s*(.*?)\n\n\[CANDIDATE_RESPONSE\]\n(.*)\Z",
    flags=re.DOTALL,
)


def _one_sided_95_ucb(failures: int, total: int) -> float | None:
    if total <= 0:
        return None
    if failures <= 0:
        return float(1.0 - 0.05 ** (1.0 / total))
    if failures >= total:
        return 1.0
    return float(beta.ppf(0.95, failures + 1, total - failures))


def _load_split_with_tok_counts(
    path: Path, tok_adapter: HFTokenizerAdapter
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            obj = json.loads(line)
            m = _G2_TEXT_RE.search(str(obj["text"]))
            if not m:
                raise ValueError(f"Unexpected row format: {obj.get('record_id')}")
            know = m.group(1).strip()
            cand = m.group(2).strip()
            tok_cnt = tok_adapter.count_tokens(know, cand)
            meta = obj.get("metadata") or {}
            rows.append(
                {
                    "record_id": str(obj["record_id"]),
                    "entity_id": str(obj["entity_id"]),
                    "corpus": str(meta.get("corpus", "unknown")),
                    "knowledge": know,
                    "candidate": cand,
                    "label": LABEL_MAP[str(obj["label"])],
                    "token_count": int(tok_cnt),
                    "exceeds_1024": bool(tok_cnt > MAX_LENGTH),
                }
            )
    return rows


def _infer_split_onnx(
    sess: ort.InferenceSession,
    tok_adapter: HFTokenizerAdapter,
    rows: list[dict[str, Any]],
) -> np.ndarray:
    logits = np.full((len(rows), 3), np.nan, dtype=np.float64)
    for idx, r in enumerate(rows):
        if r["exceeds_1024"]:
            continue
        ids, mask = tok_adapter.encode_pair_to_arrays(r["knowledge"], r["candidate"], MAX_LENGTH)
        logits[idx] = np.asarray(
            sess.run(None, {"input_ids": ids, "attention_mask": mask})[0][0],
            dtype=np.float64,
        )
    return logits


def _nll(probs: np.ndarray, labels: np.ndarray) -> float:
    if len(labels) == 0:
        return 0.0
    p = np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1.0)
    return float(-np.mean(np.log(p)))


def _cal_metrics(probs: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    if len(labels) == 0:
        return {"n": 0}
    return {
        "n": int(len(labels)),
        "nll": round(_nll(probs, labels), 5),
        "ece": round(compute_ece(probs, labels), 5),
        "brier_multiclass": round(compute_brier_score(probs, labels), 5),
    }


def _select_asymmetric_thresholds(
    probs: np.ndarray,
    labels: np.ndarray,
    exceeds_mask: np.ndarray,
    *,
    target_false_pass_rate: float = 0.02,
    target_false_fail_rate: float = 0.05,
    fail_floor: float = 0.90,
) -> dict[str, Any]:
    valid_mask = ~exceeds_mask
    vp = probs[valid_mask]
    vl = labels[valid_mask]

    tau_pass: float | None = None
    pass_fallback_reason: str | None = None
    for min_n in (10, 1):
        for cand in np.round(np.arange(0.50, 0.9951, 0.001), 4):
            ap = vp[:, 0] >= cand
            n_ap = int(np.sum(ap))
            if n_ap < min_n:
                continue
            fp = int(np.sum(vl[ap] == 1))
            if fp / n_ap <= target_false_pass_rate:
                tau_pass = float(cand)
                if min_n == 1:
                    pass_fallback_reason = "small_n_auto_pass_lt_10"
                break
        if tau_pass is not None:
            break

    pass_fallback_triggered = False
    if tau_pass is None:
        tau_pass = 1.0
        pass_fallback_triggered = True
        pass_fallback_reason = "no_threshold_le_0.995_achieved_false_pass_le_2pct_defaulted_to_1.0"

    tau_fail: float | None = None
    fail_fallback_triggered = False
    any_fail_cand = False
    for cand in np.round(np.arange(fail_floor, 0.9951, 0.001), 4):
        af = vp[:, 1] >= cand
        n_af = int(np.sum(af))
        if n_af == 0:
            continue
        any_fail_cand = True
        ff = int(np.sum(vl[af] == 0))
        if ff / n_af <= target_false_fail_rate:
            tau_fail = float(cand)
            break
    if tau_fail is None:
        if not any_fail_cand:
            tau_fail = float(fail_floor)
        else:
            tau_fail = 1.0
            fail_fallback_triggered = True

    eval_res = _evaluate_threshold_slice(probs, labels, exceeds_mask, tau_pass=tau_pass, tau_fail=tau_fail)
    return {
        "tau_pass": tau_pass,
        "tau_fail": tau_fail,
        "target_empirical_false_pass_rate": target_false_pass_rate,
        "target_empirical_false_fail_rate": target_false_fail_rate,
        "pass_fallback_triggered": pass_fallback_triggered,
        "pass_fallback_reason": pass_fallback_reason,
        "fail_fallback_triggered": fail_fallback_triggered,
        **eval_res,
    }


def _evaluate_threshold_slice(
    probs: np.ndarray,
    labels: np.ndarray,
    exceeds_mask: np.ndarray,
    *,
    tau_pass: float,
    tau_fail: float,
) -> dict[str, Any]:
    n_total = int(len(labels))
    n_gt_1024 = int(np.sum(exceeds_mask))
    valid_mask = ~exceeds_mask

    auto_pass = valid_mask & (probs[:, 0] >= tau_pass)
    auto_fail = valid_mask & (probs[:, 1] >= tau_fail)
    # Guard against overlap if tau_pass + tau_fail <= 1.0
    overlap = auto_pass & auto_fail
    if np.any(overlap):
        auto_pass = auto_pass & ~overlap
        auto_fail = auto_fail & ~overlap

    accepted = auto_pass | auto_fail
    n_ap = int(np.sum(auto_pass))
    n_af = int(np.sum(auto_fail))
    n_acc = int(np.sum(accepted))
    n_fp = int(np.sum(auto_pass & (labels == 1)))
    n_unk_ap = int(np.sum(auto_pass & (labels == 2)))
    n_ff = int(np.sum(auto_fail & (labels == 0)))
    n_unk_af = int(np.sum(auto_fail & (labels == 2)))
    n_correct_acc = int(np.sum((auto_pass & (labels == 0)) | (auto_fail & (labels == 1))))

    ucb_fp = _one_sided_95_ucb(n_fp, n_ap)
    ucb_nonpass = _one_sided_95_ucb(n_fp + n_unk_ap, n_ap)
    ucb_ff = _one_sided_95_ucb(n_ff, n_af)

    return {
        "n_total": n_total,
        "n_escalated_gt_1024": n_gt_1024,
        "n_eligible_le_1024": int(np.sum(valid_mask)),
        "n_accepted": n_acc,
        "n_deferred": n_total - n_acc,
        "n_auto_pass": n_ap,
        "n_auto_fail": n_af,
        "n_false_pass": n_fp,
        "n_unknown_auto_passed": n_unk_ap,
        "n_false_fail": n_ff,
        "n_unknown_auto_failed": n_unk_af,
        "local_coverage": round(float(n_acc / max(1, n_total)), 4),
        "accepted_accuracy": round(float(n_correct_acc / n_acc), 4) if n_acc > 0 else None,
        "empirical_false_pass_rate": round(float(n_fp / n_ap), 6) if n_ap > 0 else None,
        "empirical_nonpass_on_autopass_rate": (
            round(float((n_fp + n_unk_ap) / n_ap), 6) if n_ap > 0 else None
        ),
        "empirical_false_fail_rate": round(float(n_ff / n_af), 6) if n_af > 0 else None,
        "false_pass_one_sided_95_ucb": round(ucb_fp, 6) if ucb_fp is not None else None,
        "nonpass_one_sided_95_ucb": round(ucb_nonpass, 6) if ucb_nonpass is not None else None,
        "false_fail_one_sided_95_ucb": round(ucb_ff, 6) if ucb_ff is not None else None,
    }


def main() -> int:
    assert "torch" not in sys.modules, "Calibration must run strictly without PyTorch"
    verify_osf_sha256_preflight()

    parity = json.loads(PARITY_PATH.read_text(encoding="utf-8"))
    if not parity.get("gate_passed"):
        raise RuntimeError("Step 3 FP32 ONNX parity gate did not pass; halting Step 4.")

    fp32_path = Path(parity["onnx_model_path"])
    tok_path = ONNX_DIR / "tokenizer.json"
    tok_adapter = HFTokenizerAdapter(tok_path)
    sess = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])

    d_t_rows = _load_split_with_tok_counts(D_T_PATH, tok_adapter)
    d_tau_rows = _load_split_with_tok_counts(D_TAU_PATH, tok_adapter)

    if CACHE_PATH.exists():
        cached = np.load(CACHE_PATH, allow_pickle=False)
        if int(cached["n_t"].item()) == len(d_t_rows) and int(cached["n_tau"].item()) == len(d_tau_rows):
            d_t_logits = np.asarray(cached["d_t_logits"], dtype=np.float64)
            d_tau_logits = np.asarray(cached["d_tau_logits"], dtype=np.float64)
        else:
            d_t_logits = _infer_split_onnx(sess, tok_adapter, d_t_rows)
            d_tau_logits = _infer_split_onnx(sess, tok_adapter, d_tau_rows)
            np.savez(
                CACHE_PATH,
                n_t=np.array(len(d_t_rows)),
                n_tau=np.array(len(d_tau_rows)),
                d_t_logits=d_t_logits,
                d_tau_logits=d_tau_logits,
            )
    else:
        d_t_logits = _infer_split_onnx(sess, tok_adapter, d_t_rows)
        d_tau_logits = _infer_split_onnx(sess, tok_adapter, d_tau_rows)
        np.savez(
            CACHE_PATH,
            n_t=np.array(len(d_t_rows)),
            n_tau=np.array(len(d_tau_rows)),
            d_t_logits=d_t_logits,
            d_tau_logits=d_tau_logits,
        )

    assert "torch" not in sys.modules

    # ---- Phase 1: Temperature Scaling on untouched d_t_g2 ----
    dt_y = np.array([r["label"] for r in d_t_rows], dtype=np.int64)
    dt_corp = np.array([r["corpus"] for r in d_t_rows])
    dt_gt = np.array([r["exceeds_1024"] for r in d_t_rows], dtype=bool)
    dt_valid = ~dt_gt

    t_global = float(fit_temperature_scaling(d_t_logits[dt_valid], dt_y[dt_valid]))
    t_ei = float(
        fit_temperature_scaling(
            d_t_logits[dt_valid & (dt_corp == "evidence_inference")],
            dt_y[dt_valid & (dt_corp == "evidence_inference")],
        )
    )
    t_rt = float(
        fit_temperature_scaling(
            d_t_logits[dt_valid & (dt_corp == "ragtruth")],
            dt_y[dt_valid & (dt_corp == "ragtruth")],
        )
    )

    dt_probs_pre = softmax(d_t_logits[dt_valid])
    dt_probs_glob = apply_temperature(d_t_logits[dt_valid], t_global)
    dt_probs_pc = np.zeros_like(dt_probs_pre)
    dt_valid_corp = dt_corp[dt_valid]
    dt_valid_y = dt_y[dt_valid]
    for corp_name, t_val in (("evidence_inference", t_ei), ("ragtruth", t_rt)):
        m_c = dt_valid_corp == corp_name
        dt_probs_pc[m_c] = apply_temperature(d_t_logits[dt_valid][m_c], t_val)

    dt_summary = {
        "n_total": int(len(d_t_rows)),
        "n_escalated_gt_1024": int(np.sum(dt_gt)),
        "n_escalated_by_corpus": {
            c: int(np.sum(dt_gt & (dt_corp == c))) for c in ("evidence_inference", "ragtruth")
        },
        "n_fitted_le_1024": int(np.sum(dt_valid)),
        "pre_scaling_t1": {
            "overall": _cal_metrics(dt_probs_pre, dt_valid_y),
            "evidence_inference": _cal_metrics(
                dt_probs_pre[dt_valid_corp == "evidence_inference"],
                dt_valid_y[dt_valid_corp == "evidence_inference"],
            ),
            "ragtruth": _cal_metrics(
                dt_probs_pre[dt_valid_corp == "ragtruth"],
                dt_valid_y[dt_valid_corp == "ragtruth"],
            ),
        },
        "post_global_temp": {
            "T_global": round(t_global, 6),
            "overall": _cal_metrics(dt_probs_glob, dt_valid_y),
            "evidence_inference": _cal_metrics(
                dt_probs_glob[dt_valid_corp == "evidence_inference"],
                dt_valid_y[dt_valid_corp == "evidence_inference"],
            ),
            "ragtruth": _cal_metrics(
                dt_probs_glob[dt_valid_corp == "ragtruth"],
                dt_valid_y[dt_valid_corp == "ragtruth"],
            ),
        },
        "post_per_corpus_temp": {
            "T_evidence_inference": round(t_ei, 6),
            "T_ragtruth": round(t_rt, 6),
            "overall": _cal_metrics(dt_probs_pc, dt_valid_y),
            "evidence_inference": _cal_metrics(
                dt_probs_pc[dt_valid_corp == "evidence_inference"],
                dt_valid_y[dt_valid_corp == "evidence_inference"],
            ),
            "ragtruth": _cal_metrics(
                dt_probs_pc[dt_valid_corp == "ragtruth"],
                dt_valid_y[dt_valid_corp == "ragtruth"],
            ),
        },
    }

    # ---- Phase 2: Threshold Selection on untouched d_tau_g2 ----
    tau_y = np.array([r["label"] for r in d_tau_rows], dtype=np.int64)
    tau_corp = np.array([r["corpus"] for r in d_tau_rows])
    tau_gt = np.array([r["exceeds_1024"] for r in d_tau_rows], dtype=bool)
    tau_valid = ~tau_gt

    tau_probs_glob = np.zeros_like(d_tau_logits, dtype=np.float64)
    tau_probs_glob[tau_valid] = apply_temperature(d_tau_logits[tau_valid], t_global)

    tau_probs_pc = np.zeros_like(d_tau_logits, dtype=np.float64)
    for corp_name, t_val in (("evidence_inference", t_ei), ("ragtruth", t_rt)):
        mc = tau_valid & (tau_corp == corp_name)
        tau_probs_pc[mc] = apply_temperature(d_tau_logits[mc], t_val)

    global_sel = _select_asymmetric_thresholds(tau_probs_glob, tau_y, tau_gt)
    global_by_corpus = {
        c: _evaluate_threshold_slice(
            tau_probs_glob[tau_corp == c],
            tau_y[tau_corp == c],
            tau_gt[tau_corp == c],
            tau_pass=float(global_sel["tau_pass"]),
            tau_fail=float(global_sel["tau_fail"]),
        )
        for c in ("evidence_inference", "ragtruth")
    }

    oracle_per_corpus = {
        c: _select_asymmetric_thresholds(
            tau_probs_pc[tau_corp == c],
            tau_y[tau_corp == c],
            tau_gt[tau_corp == c],
        )
        for c in ("evidence_inference", "ragtruth")
    }

    report = {
        "osf_doi": OSF_DOI,
        "prereg_commit": PREREG_COMMIT,
        "best_seed": int(parity["best_seed"]),
        "onnx_model_path": str(fp32_path.as_posix()),
        "length_guard_max_tokens": MAX_LENGTH,
        "d_t_g2_fit_summary": dt_summary,
        "primary_global_calibration": {
            "calibration_role": "primary_deployment",
            "temperature": round(t_global, 6),
            "tau_pass": global_sel["tau_pass"],
            "tau_fail": global_sel["tau_fail"],
            "d_tau_g2_pooled": global_sel,
            "d_tau_g2_by_corpus": global_by_corpus,
        },
        "oracle_per_corpus_calibration": {
            "calibration_role": "oracle_domain_known_upper_bound",
            "evidence_inference": {
                "temperature": round(t_ei, 6),
                **oracle_per_corpus["evidence_inference"],
            },
            "ragtruth": {
                "temperature": round(t_rt, 6),
                **oracle_per_corpus["ragtruth"],
            },
        },
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
