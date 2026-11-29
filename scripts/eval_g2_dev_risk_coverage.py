"""Step 4: Dev-only Risk-Coverage tables with 5-fold entity-grouped OOF temperature scaling & 95% CIs."""

from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from sklearn.metrics import roc_auc_score
from tokenizers import Tokenizer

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

D_VAL_TIER_A = Path("data/processed_g2_tier_a/d_val_g2.jsonl")
FEASIBILITY_PATH = Path("artifacts/v02_prep/v02_wanli_int8_feasibility.json")
ONNX_DIR = Path("artifacts/v02_wanli_int8")
SPAN_SIDECAR = Path("artifacts/v02_prep/g2_span_survival.json")
LOGITS_CACHE = ONNX_DIR / "dev_val_logits_cache.npz"
REPORT_OUT = Path("artifacts/v02_prep/g2_dev_risk_coverage_ci_report.json")

PASS_GATE = 0.92
FAIL_GATE = 0.90
N_FOLDS = 5
N_BOOT = 1000
SEED = 42
LABEL_MAP = {Verdict.PASS.value: 0, Verdict.FAIL.value: 1, Verdict.UNKNOWN.value: 2}

_G2_TEXT_RE = re.compile(
    r"\[REFERENCE_CONTEXT\]\s*Knowledge:\s*(.*?)\n\n\[CANDIDATE_RESPONSE\]\n(.*)\Z",
    flags=re.DOTALL,
)


def _load_dev_rows(path: Path) -> list[dict[str, Any]]:
    if path.resolve() != D_VAL_TIER_A.resolve():
        raise ValueError(f"Step 4 must strictly read {D_VAL_TIER_A}, got {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            obj = json.loads(line)
            m = _G2_TEXT_RE.search(str(obj["text"]))
            if not m:
                raise ValueError(f"Unexpected g2 format: {obj.get('record_id')}")
            meta = obj.get("metadata") or {}
            lbl = str(obj["label"])
            rows.append(
                {
                    "record_id": str(obj["record_id"]),
                    "entity_id": str(obj["entity_id"]),
                    "corpus": str(meta.get("corpus", "unknown")),
                    "knowledge": m.group(1).strip(),
                    "candidate": m.group(2).strip(),
                    "label": LABEL_MAP[lbl],
                }
            )
    return rows


def _shuffle_within_corpus(rows: list[dict[str, Any]], seed: int = SEED) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    knowledges = [r["knowledge"] for r in rows]
    for corpus in sorted({r["corpus"] for r in rows}):
        idxs = [i for i, r in enumerate(rows) if r["corpus"] == corpus]
        if len(idxs) < 2:
            continue
        perm = list(idxs)
        while True:
            rng.shuffle(perm)
            if all(perm[k] != idxs[k] for k in range(len(idxs))):
                break
        for orig_i, src_i in zip(idxs, perm, strict=True):
            knowledges[orig_i] = rows[src_i]["knowledge"]
    return [(k, r["candidate"]) for k, r in zip(knowledges, rows, strict=True)]


def _run_cpu_onnx_logits(
    onnx_path: Path,
    tokenizer: Tokenizer,
    pairs: list[tuple[str, str]],
    max_length: int = 1024,
) -> np.ndarray:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    tokenizer.enable_truncation(max_length=max_length, strategy="only_first")
    tokenizer.no_padding()
    logits = np.zeros((len(pairs), 3), dtype=np.float64)
    for idx, (knowledge, candidate) in enumerate(pairs):
        enc = tokenizer.encode(knowledge, candidate)
        feeds = {
            "input_ids": np.array([enc.ids], dtype=np.int64),
            "attention_mask": np.array([enc.attention_mask], dtype=np.int64),
        }
        logits[idx] = np.asarray(sess.run(None, feeds)[0][0], dtype=np.float64)
    return logits


def _assign_stratified_entity_folds(
    rows: list[dict[str, Any]], n_folds: int = N_FOLDS, seed: int = SEED
) -> np.ndarray:
    """Assign each unique entity_id to one of n_folds folds stratified by (corpus, majority_label)."""
    by_eid: dict[str, list[int]] = defaultdict(list)
    for idx, r in enumerate(rows):
        by_eid[r["entity_id"]].append(idx)

    strata: dict[tuple[str, int], list[str]] = defaultdict(list)
    for eid in sorted(by_eid.keys()):
        idxs = by_eid[eid]
        corpus = rows[idxs[0]]["corpus"]
        maj_lbl = Counter(rows[i]["label"] for i in idxs).most_common(1)[0][0]
        strata[(corpus, maj_lbl)].append(eid)

    rng = random.Random(seed)
    eid_to_fold: dict[str, int] = {}
    fold_cursor = 0
    for key in sorted(strata.keys()):
        eids = list(strata[key])
        rng.shuffle(eids)
        eids.sort(key=lambda e: len(by_eid[e]), reverse=True)
        for eid in eids:
            eid_to_fold[eid] = fold_cursor % n_folds
            fold_cursor += 1

    folds = np.array([eid_to_fold[r["entity_id"]] for r in rows], dtype=np.int64)
    # Sanity check: zero entity overlap across folds
    for f1 in range(n_folds):
        e1 = {rows[i]["entity_id"] for i in np.where(folds == f1)[0]}
        for f2 in range(f1 + 1, n_folds):
            e2 = {rows[i]["entity_id"] for i in np.where(folds == f2)[0]}
            assert e1.isdisjoint(e2)
    return folds


def _compute_nll(probs: np.ndarray, labels: np.ndarray) -> float:
    clipped = np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1.0)
    return float(-np.mean(np.log(clipped)))


def _compute_calibration_summary(probs: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    return {
        "n": int(len(labels)),
        "nll": round(_compute_nll(probs, labels), 5),
        "ece_top1": round(compute_ece(probs, labels), 5),
        "brier_multiclass": round(compute_brier_score(probs, labels), 5),
    }


def _slice_point_metrics(probs: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    n = len(labels)
    auto_pass = probs[:, 0] >= PASS_GATE
    auto_fail = probs[:, 1] >= FAIL_GATE
    accepted = auto_pass | auto_fail

    n_ap = int(np.sum(auto_pass))
    n_af = int(np.sum(auto_fail))
    n_acc = int(np.sum(accepted))
    local_cov = float(n_acc / n) if n > 0 else 0.0

    correct_acc = int(np.sum((auto_pass & (labels == 0)) | (auto_fail & (labels == 1))))
    acc_accuracy = float(correct_acc / n_acc) if n_acc > 0 else float("nan")

    fp_count = int(np.sum(auto_pass & (labels == 1)))
    unk_ap_count = int(np.sum(auto_pass & (labels == 2)))
    false_pass_rate = float(fp_count / n_ap) if n_ap > 0 else 0.0
    nonpass_on_ap_rate = float((fp_count + unk_ap_count) / n_ap) if n_ap > 0 else 0.0

    pf_mask = (labels == 0) | (labels == 1)
    pf_y = labels[pf_mask]
    pf_p = probs[pf_mask]
    if len(np.unique(pf_y)) >= 2:
        cond_fail = pf_p[:, 1] / np.clip(pf_p[:, 0] + pf_p[:, 1], 1e-12, None)
        pf_auroc = float(roc_auc_score(pf_y, cond_fail))
    else:
        pf_auroc = float("nan")

    return {
        "n_slice": n,
        "n_accepted": n_acc,
        "n_deferred": n - n_acc,
        "n_auto_pass": n_ap,
        "n_auto_fail": n_af,
        "n_false_pass": fp_count,
        "n_unknown_auto_passed": unk_ap_count,
        "local_coverage": local_cov,
        "accepted_accuracy": acc_accuracy,
        "false_pass_rate": false_pass_rate,
        "false_pass_or_unknown_on_autopass": nonpass_on_ap_rate,
        "pass_fail_auroc": pf_auroc,
    }


def _bootstrap_metric_cis(
    probs: np.ndarray,
    labels: np.ndarray,
    entity_ids: np.ndarray,
    *,
    shuf_probs: np.ndarray,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict[str, Any]:
    unique_eids = sorted(set(entity_ids.tolist()))
    eid_to_idxs = [np.where(entity_ids == eid)[0] for eid in unique_eids]
    n_clusters = len(unique_eids)

    point = _slice_point_metrics(probs, labels)
    shuf_point = _slice_point_metrics(shuf_probs, labels)
    point_auroc_drop = point["pass_fail_auroc"] - shuf_point["pass_fail_auroc"]

    rng = np.random.default_rng(seed)
    boot_vals: dict[str, list[float]] = defaultdict(list)
    metrics_keys = (
        "local_coverage",
        "accepted_accuracy",
        "false_pass_rate",
        "false_pass_or_unknown_on_autopass",
        "pass_fail_auroc",
    )

    for _ in range(n_boot):
        chosen = rng.integers(0, n_clusters, size=n_clusters)
        b_idx = np.concatenate([eid_to_idxs[c] for c in chosen])
        b_m = _slice_point_metrics(probs[b_idx], labels[b_idx])
        b_s = _slice_point_metrics(shuf_probs[b_idx], labels[b_idx])
        for k in metrics_keys:
            v = b_m[k]
            if np.isfinite(v):
                boot_vals[k].append(float(v))
        if np.isfinite(b_m["pass_fail_auroc"]) and np.isfinite(b_s["pass_fail_auroc"]):
            boot_vals["evidence_shuffle_auroc_drop"].append(
                float(b_m["pass_fail_auroc"] - b_s["pass_fail_auroc"])
            )

    ci_out: dict[str, Any] = {}
    for k in (*metrics_keys, "evidence_shuffle_auroc_drop"):
        pt = point_auroc_drop if k == "evidence_shuffle_auroc_drop" else point[k]
        vals = np.array(boot_vals[k], dtype=np.float64)
        ci_out[k] = {
            "point": round(float(pt), 4) if np.isfinite(pt) else None,
            "ci95_low": round(float(np.percentile(vals, 2.5)), 4) if len(vals) else None,
            "ci95_high": round(float(np.percentile(vals, 97.5)), 4) if len(vals) else None,
            "valid_bootstraps": int(len(vals)),
        }

    return {
        "n_entities": n_clusters,
        "counts": {
            "n_slice": point["n_slice"],
            "n_accepted": point["n_accepted"],
            "n_deferred": point["n_deferred"],
            "n_auto_pass": point["n_auto_pass"],
            "n_auto_fail": point["n_auto_fail"],
            "n_false_pass": point["n_false_pass"],
            "n_unknown_auto_passed": point["n_unknown_auto_passed"],
        },
        "shuffled_pass_fail_auroc": (
            round(float(shuf_point["pass_fail_auroc"]), 4)
            if np.isfinite(shuf_point["pass_fail_auroc"])
            else None
        ),
        "metrics_with_95ci": ci_out,
    }


def main() -> int:
    assert "torch" not in sys.modules
    feasibility = json.loads(FEASIBILITY_PATH.read_text(encoding="utf-8"))
    use_int8 = bool(feasibility.get("gate_passed", False))
    model_path = ONNX_DIR / ("model_int8.onnx" if use_int8 else "model_fp32.onnx")

    rows = _load_dev_rows(D_VAL_TIER_A)
    span_map = json.loads(SPAN_SIDECAR.read_text(encoding="utf-8")) if SPAN_SIDECAR.exists() else {}
    tokenizer = Tokenizer.from_file(str(ONNX_DIR / "tokenizer.json"))

    if LOGITS_CACHE.exists():
        cached = np.load(LOGITS_CACHE, allow_pickle=False)
        if (
            str(cached["model_name"].item()) == model_path.name
            and int(cached["n"].item()) == len(rows)
        ):
            unshuf_logits = np.asarray(cached["unshuf_logits"], dtype=np.float64)
            shuf_logits = np.asarray(cached["shuf_logits"], dtype=np.float64)
        else:
            unshuf_logits = _run_cpu_onnx_logits(
                model_path, tokenizer, [(r["knowledge"], r["candidate"]) for r in rows]
            )
            shuf_logits = _run_cpu_onnx_logits(
                model_path, tokenizer, _shuffle_within_corpus(rows, seed=SEED)
            )
            np.savez(
                LOGITS_CACHE,
                model_name=np.array(model_path.name),
                n=np.array(len(rows)),
                unshuf_logits=unshuf_logits,
                shuf_logits=shuf_logits,
            )
    else:
        unshuf_logits = _run_cpu_onnx_logits(
            model_path, tokenizer, [(r["knowledge"], r["candidate"]) for r in rows]
        )
        shuf_logits = _run_cpu_onnx_logits(
            model_path, tokenizer, _shuffle_within_corpus(rows, seed=SEED)
        )
        np.savez(
            LOGITS_CACHE,
            model_name=np.array(model_path.name),
            n=np.array(len(rows)),
            unshuf_logits=unshuf_logits,
            shuf_logits=shuf_logits,
        )

    labels = np.array([r["label"] for r in rows], dtype=np.int64)
    corpora = np.array([r["corpus"] for r in rows])
    entity_ids = np.array([r["entity_id"] for r in rows])
    folds = _assign_stratified_entity_folds(rows, n_folds=N_FOLDS, seed=SEED)

    # 5-fold entity-grouped out-of-fold temperature scaling
    probs_raw = softmax(unshuf_logits)
    probs_oof_global = np.zeros_like(probs_raw)
    probs_oof_per_corpus = np.zeros_like(probs_raw)
    shuf_probs_oof_global = np.zeros_like(probs_raw)
    shuf_probs_oof_per_corpus = np.zeros_like(probs_raw)

    fold_temps: list[dict[str, float]] = []
    for f in range(N_FOLDS):
        val_m = folds == f
        tr_m = ~val_m
        t_glob = fit_temperature_scaling(unshuf_logits[tr_m], labels[tr_m])
        t_ei = fit_temperature_scaling(
            unshuf_logits[tr_m & (corpora == "evidence_inference")],
            labels[tr_m & (corpora == "evidence_inference")],
        )
        t_rt = fit_temperature_scaling(
            unshuf_logits[tr_m & (corpora == "ragtruth")],
            labels[tr_m & (corpora == "ragtruth")],
        )
        fold_temps.append(
            {
                "fold": f,
                "T_global": round(float(t_glob), 4),
                "T_evidence_inference": round(float(t_ei), 4),
                "T_ragtruth": round(float(t_rt), 4),
            }
        )

        probs_oof_global[val_m] = apply_temperature(unshuf_logits[val_m], t_glob)
        shuf_probs_oof_global[val_m] = apply_temperature(shuf_logits[val_m], t_glob)

        val_ei = val_m & (corpora == "evidence_inference")
        val_rt = val_m & (corpora == "ragtruth")
        probs_oof_per_corpus[val_ei] = apply_temperature(unshuf_logits[val_ei], t_ei)
        probs_oof_per_corpus[val_rt] = apply_temperature(unshuf_logits[val_rt], t_rt)
        shuf_probs_oof_per_corpus[val_ei] = apply_temperature(shuf_logits[val_ei], t_ei)
        shuf_probs_oof_per_corpus[val_rt] = apply_temperature(shuf_logits[val_rt], t_rt)

    ei_mask = corpora == "evidence_inference"
    rt_mask = corpora == "ragtruth"
    rt_1024_mask = np.array(
        [
            r["corpus"] == "ragtruth"
            and bool(span_map.get(r["record_id"], {}).get("span_survives_1024", True))
            for r in rows
        ],
        dtype=bool,
    )

    slices = {
        "evidence_inference": ei_mask,
        "ragtruth_all": rt_mask,
        "ragtruth_span_survives_1024": rt_1024_mask,
    }

    risk_coverage: dict[str, dict[str, Any]] = {"global_oof_temp": {}, "per_corpus_oof_temp": {}}
    for sname, mask in slices.items():
        risk_coverage["global_oof_temp"][sname] = _bootstrap_metric_cis(
            probs_oof_global[mask],
            labels[mask],
            entity_ids[mask],
            shuf_probs=shuf_probs_oof_global[mask],
            n_boot=N_BOOT,
            seed=SEED,
        )
        risk_coverage["per_corpus_oof_temp"][sname] = _bootstrap_metric_cis(
            probs_oof_per_corpus[mask],
            labels[mask],
            entity_ids[mask],
            shuf_probs=shuf_probs_oof_per_corpus[mask],
            n_boot=N_BOOT,
            seed=SEED,
        )

    cal_summary = {
        scheme: {
            "overall": _compute_calibration_summary(p_arr, labels),
            "evidence_inference": _compute_calibration_summary(p_arr[ei_mask], labels[ei_mask]),
            "ragtruth_all": _compute_calibration_summary(p_arr[rt_mask], labels[rt_mask]),
            "ragtruth_span_survives_1024": _compute_calibration_summary(
                p_arr[rt_1024_mask], labels[rt_1024_mask]
            ),
        }
        for scheme, p_arr in (
            ("uncalibrated_t1", probs_raw),
            ("global_oof_temp", probs_oof_global),
            ("per_corpus_oof_temp", probs_oof_per_corpus),
        )
    }

    report = {
        "evaluated_split": str(D_VAL_TIER_A.as_posix()),
        "untouched_splits": [
            "data/processed_g2_tier_a/d_t_g2.jsonl",
            "data/processed_g2_tier_a/d_tau_g2.jsonl",
            "data/holdout/g2_tier_a_confirmatory_test.jsonl",
        ],
        "onnx_model_path": str(model_path.as_posix()),
        "used_int8_model": use_int8,
        "deployed_gates": {"p_pass_min": PASS_GATE, "p_fail_min": FAIL_GATE},
        "oof_folds": N_FOLDS,
        "bootstrap_resamples_by_entity_id": N_BOOT,
        "fold_temperatures": fold_temps,
        "mean_temperatures": {
            "T_global": round(float(np.mean([ft["T_global"] for ft in fold_temps])), 4),
            "T_evidence_inference": round(
                float(np.mean([ft["T_evidence_inference"] for ft in fold_temps])), 4
            ),
            "T_ragtruth": round(float(np.mean([ft["T_ragtruth"] for ft in fold_temps])), 4),
        },
        "calibration_metrics": cal_summary,
        "risk_coverage_with_95ci": risk_coverage,
    }
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
