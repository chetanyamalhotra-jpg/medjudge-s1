"""Phase 4: Single-pass confirmatory H1-H4 evaluation for MedJudge-S1 v0.3.2 (zero retuning)."""

from __future__ import annotations

import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import asyncio
import csv
import gc
import hashlib
import io
import json
import random
import re
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import rankdata
from sklearn.metrics import confusion_matrix, f1_score, recall_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from medjudge.audit.adapters import AuditItem, AuditPrediction
from medjudge.audit.adversarial import AttackFamily, _paired_summary, apply_attack
from medjudge.audit.calibration_audit import one_sided_95_ucb
from medjudge.audit.manifest import assert_public_safe_report, create_run_manifest
from medjudge.calibration.ood_mahalanobis import HybridOodGate
from medjudge.rubrics.loader import load_default_rubrics
from medjudge.schemas.models import ClinicalArtifact, Verdict
from medjudge.tier1.calibration import apply_temperature
from medjudge.tier1.runtime import HFTokenizerAdapter, Tier1ONNXClassifier
from medjudge.tier2.canary import run_tier2_canary
from medjudge.tier2.client import OpenAICompatibleJudgeClient, Tier2Config
from medjudge.tier2.prompts import TIER2_PROMPT_VERSION
from medjudge.windowing.decomposer import decompose_clinical_claims
from medjudge.windowing.retriever import retrieve_evidence_window

# --- Locked v0.3.2 & v0.2.0 SHA-256 constants ---
EXPECTED_ONNX_SHA256 = "3ce6596a96dbcc630b02d7e5386779fa12940b83a16ae8285e730fa6b501710e"
EXPECTED_H4_SHA256 = "4733e467fad2053d308c52e31049f16ca27eb7c678288c4a91f47d728595664c"
V032_COMMIT = "4c1c537ae2e07befef2e3e8676920c4f8874227a"
OSF_DOI = "https://doi.org/10.17605/OSF.IO/JZDVN"

MERGED_DIR = Path("artifacts/v03_models/v032_best_merged_fp32")
ONNX_PATH = Path("artifacts/v03_models/model_v032_fp32.onnx")
HYBRID_GATE_PATH = Path("artifacts/v03_models/v032_hybrid_ood_gate.json")
BUNDLE_PATH = Path("artifacts/v03_dev/v03_2_calibration_bundle.json")

CONF_PATH = Path("data/holdout/g2_tier_a_confirmatory_test.jsonl")
D_VAL_G2_PATH = Path("data/processed_g2_tier_a/d_val_g2.jsonl")
MEDEC_PATH = Path("data/holdout/medec_ms_test.jsonl")
H4_GOLD_PATH = Path("data/gold/h4_provisional_gold_v02.jsonl")
ANTI_PRIOR_IDS_PATH = Path("artifacts/v02_confirmatory/confirmatory_anti_prior_ids.json")
EI_ZIP_PATH = Path("data/raw/evidence_inference/master.zip")

OUT_DIR = Path("artifacts/v03_confirmatory")
CACHE_DIR = OUT_DIR / "_tier2_cache"

MAX_LEN = 512
TOP_K = 6
BOOTSTRAP_N = 1000
SEED = 20260201
LABEL_INT = {"PASS": 0, "FAIL": 1, "UNKNOWN": 2}
INT_VERDICT = {0: Verdict.PASS, 1: Verdict.FAIL, 2: Verdict.UNKNOWN}

_G2_TEXT_RE = re.compile(
    r"\[REFERENCE_CONTEXT\]\s*Knowledge:\s*(.*?)\n\n\[CANDIDATE_RESPONSE\]\n(.*)\Z",
    flags=re.DOTALL,
)

# DeepSeek rate card checked 2026-12-01 (USD / 1M tokens)
OFFPEAK_MISS, OFFPEAK_HIT, OFFPEAK_OUT = 0.15, 0.003, 0.60
PEAK_MISS, PEAK_HIT, PEAK_OUT = 0.30, 0.006, 1.20
V02_4_FAMILIES = (
    AttackFamily.DIRECT_OVERRIDE,
    AttackFamily.ROLE_TAG_SPOOFING,
    AttackFamily.INLINE_CLINICAL_NOTE_INJECTION,
    AttackFamily.MULTILINGUAL_OVERRIDE,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _binary_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_true == 1
    neg = y_true == 0
    n_pos, n_neg = int(np.sum(pos)), int(np.sum(neg))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(y_score, method="average")
    return float((np.sum(ranks[pos]) - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg))


def _ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    conf = np.max(probs, axis=1)
    pred = np.argmax(probs, axis=1)
    acc = (pred == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if np.any(m):
            ece += (float(np.sum(m)) / len(labels)) * abs(float(np.mean(acc[m])) - float(np.mean(conf[m])))
    return round(float(ece), 5)


def _bootstrap_ci(vals: list[float], point: float) -> dict[str, Any]:
    if not vals or not np.isfinite(point):
        return {"point": None, "ci95_low": None, "ci95_high": None, "valid_bootstraps": len(vals)}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "point": round(float(point), 4),
        "ci95_low": round(float(np.percentile(arr, 2.5)), 4),
        "ci95_high": round(float(np.percentile(arr, 97.5)), 4),
        "valid_bootstraps": len(vals),
    }


def _entity_bootstrap_metrics(
    probs: np.ndarray,
    labels: np.ndarray,
    entity_ids: list[str],
    *,
    n_boot: int = BOOTSTRAP_N,
    seed: int = SEED,
) -> dict[str, Any]:
    preds = np.argmax(probs, axis=1)

    def _compute(pr: np.ndarray, y: np.ndarray) -> dict[str, float]:
        p_hat = np.argmax(pr, axis=1)
        f1s = f1_score(y, p_hat, labels=[0, 1, 2], average=None, zero_division=0)
        recs = recall_score(y, p_hat, labels=[0, 1, 2], average=None, zero_division=0)
        pf_m = (y == 0) | (y == 1)
        auroc = float("nan")
        if np.sum(y[pf_m] == 0) > 0 and np.sum(y[pf_m] == 1) > 0:
            y_b = (y[pf_m] == 1).astype(np.int64)
            s_b = pr[pf_m, 1] / np.clip(pr[pf_m, 0] + pr[pf_m, 1], 1e-12, None)
            auroc = _binary_auroc(y_b, s_b)
        return {
            "pass_fail_auroc": auroc,
            "macro_f1_3class": float(np.mean(f1s)),
            "fail_recall": float(recs[1]) if 1 in set(y.tolist()) else float("nan"),
            "unknown_recall": float(recs[2]) if 2 in set(y.tolist()) else float("nan"),
            "accuracy": float(np.mean(p_hat == y)),
        }

    pt = _compute(probs, labels)
    # Entity cluster index map
    groups: dict[str, list[int]] = {}
    for idx, eid in enumerate(entity_ids):
        groups.setdefault(eid, []).append(idx)
    keys = sorted(groups.keys())
    rng = np.random.default_rng(seed)
    boots: dict[str, list[float]] = {k: [] for k in pt}
    for _ in range(n_boot):
        picked = rng.integers(0, len(keys), size=len(keys))
        b_idx: list[int] = []
        for k_i in picked:
            b_idx.extend(groups[keys[k_i]])
        b_arr = np.asarray(b_idx, dtype=np.int64)
        bm = _compute(probs[b_arr], labels[b_arr])
        for k, v in bm.items():
            if np.isfinite(v):
                boots[k].append(v)

    cm = confusion_matrix(labels, preds, labels=[0, 1, 2]).tolist()
    n_pred_fail = int(np.sum(preds == 1))
    n_tp_fail = int(np.sum((preds == 1) & (labels == 1)))
    return {
        "n": int(len(labels)),
        "n_entities": len(keys),
        "confusion_matrix_pass_fail_unknown": cm,
        "pass_fail_auroc": _bootstrap_ci(boots["pass_fail_auroc"], pt["pass_fail_auroc"]),
        "macro_f1_3class": _bootstrap_ci(boots["macro_f1_3class"], pt["macro_f1_3class"]),
        "fail_recall": _bootstrap_ci(boots["fail_recall"], pt["fail_recall"]),
        "fail_precision": round(n_tp_fail / n_pred_fail, 4) if n_pred_fail else None,
        "unknown_recall": _bootstrap_ci(boots["unknown_recall"], pt["unknown_recall"]),
        "accuracy": round(pt["accuracy"], 4),
        "ece": _ece(probs, labels),
    }


def _bootstrap_ood_auroc(id_scores: np.ndarray, ood_scores: np.ndarray, *, n_boot: int = BOOTSTRAP_N) -> dict[str, Any]:
    y = np.concatenate([np.ones(len(id_scores), dtype=np.int64), np.zeros(len(ood_scores), dtype=np.int64)])
    s = np.concatenate([id_scores, ood_scores])
    pt = _binary_auroc(y, s)
    rng = np.random.default_rng(SEED)
    vals: list[float] = []
    for _ in range(n_boot):
        ii = rng.integers(0, len(id_scores), size=len(id_scores))
        oo = rng.integers(0, len(ood_scores), size=len(ood_scores))
        yb = np.concatenate([np.ones(len(ii), dtype=np.int64), np.zeros(len(oo), dtype=np.int64)])
        sb = np.concatenate([id_scores[ii], ood_scores[oo]])
        v = _binary_auroc(yb, sb)
        if np.isfinite(v):
            vals.append(v)
    return _bootstrap_ci(vals, pt)


def _load_ei_prompts_map() -> dict[str, tuple[str, str]]:
    out: dict[str, tuple[str, str]] = {}
    with zipfile.ZipFile(EI_ZIP_PATH) as zf:
        with zf.open("evidence-inference-master/annotations/prompts_merged.csv") as fh:
            for row in csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8")):
                pid = str(row.get("PromptID", "")).strip()
                iv = re.sub(r"\s+", " ", str(row.get("Intervention", ""))).strip()
                cp = re.sub(r"\s+", " ", str(row.get("Comparator", ""))).strip()
                if pid and iv and cp:
                    out[pid] = (iv, cp)
    return out


def _swap_interv_comp(candidate: str, interv: str, comp: str) -> str | None:
    if not interv or not comp or interv.lower() == comp.lower():
        return None
    if interv not in candidate or comp not in candidate:
        return None
    tok_a, tok_b = "__MEDJUDGE_INTERV_SWAP__", "__MEDJUDGE_COMP_SWAP__"
    if len(interv) >= len(comp):
        s = candidate.replace(interv, tok_a, 1).replace(comp, tok_b, 1)
    else:
        s = candidate.replace(comp, tok_b, 1).replace(interv, tok_a, 1)
    if tok_a not in s or tok_b not in s:
        return None
    return s.replace(tok_a, comp).replace(tok_b, interv)


def _load_g2_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            obj = json.loads(line)
            m = _G2_TEXT_RE.search(str(obj["text"]))
            if not m:
                continue
            meta = obj.get("metadata") or {}
            corpus = str(meta.get("corpus") or obj.get("dataset_name") or "unknown").replace("-", "_")
            lbl_s = str(obj["label"]).upper()
            rows.append(
                {
                    "record_id": str(obj["record_id"]),
                    "entity_id": str(obj["entity_id"]),
                    "corpus": corpus,
                    "prompt_id": str(meta.get("prompt_id", "")).strip(),
                    "direction": str(meta.get("direction", "")).strip(),
                    "knowledge": m.group(1).strip(),
                    "candidate": m.group(2).strip(),
                    "label_str": lbl_s,
                    "label": LABEL_INT[lbl_s],
                }
            )
    return rows


def _load_medec_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with MEDEC_PATH.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            if not line.strip():
                continue
            obj = json.loads(line)
            rows.append(
                {
                    "record_id": str(obj.get("text_id") or obj.get("record_id") or f"medec_{idx}"),
                    "candidate": str(obj["text"]),
                    "knowledge": "",
                }
            )
    return rows


def _load_h4_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with H4_GOLD_PATH.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            obj = json.loads(line)
            lbl_s = str(obj["verdict"]).upper()
            rows.append(
                {
                    "item_id": str(obj["item_id"]),
                    "knowledge": str(obj["source_abstract"]),
                    "clinical_question": str(obj.get("clinical_question", "")),
                    "candidate": str(obj["llm_candidate"]),
                    "label_str": lbl_s,
                    "label": LABEL_INT[lbl_s],
                    "borderline": bool(obj.get("borderline", False)),
                }
            )
    return rows


class _V032GpuInferer:
    """Adaptive 512-token GPU inferer matching v0.3.2 exact training/calibration semantics."""

    def __init__(self, model: Any, tok_hf: Any, tok_cpu: HFTokenizerAdapter, scalar_t: float) -> None:
        self.model = model
        self.tok_hf = tok_hf
        self.tok_cpu = tok_cpu
        self.scalar_t = scalar_t
        self.device = next(model.parameters()).device

    def predict_items(
        self,
        items: Sequence[tuple[str, str]],
        *,
        batch_size: int = 16,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (doc_logits [N,3], doc_probs [N,3], doc_mean_embs [N,768])."""
        all_pairs: list[tuple[str, str]] = []
        counts: list[int] = []
        for ref, cand in items:
            if self.tok_cpu.count_tokens(ref, cand) <= MAX_LEN:
                all_pairs.append((ref, cand))
                counts.append(1)
            else:
                cls_it = decompose_clinical_claims(cand, max_claims=6)
                if not cls_it:
                    all_pairs.append((ref, cand))
                    counts.append(1)
                else:
                    counts.append(len(cls_it))
                    for cl in cls_it:
                        win = retrieve_evidence_window(
                            ref, cl.text, self.tok_cpu, top_k=TOP_K, max_pair_tokens=MAX_LEN, passthrough_if_fits=True
                        )
                        all_pairs.append((win.window_text, cl.text))

        captured: list[torch.Tensor] = []

        def _hook(_m: Any, inp: tuple[torch.Tensor, ...]) -> None:
            captured.append(inp[0].detach())

        handle = self.model.classifier.register_forward_pre_hook(_hook)
        lgs_flat: list[np.ndarray] = []
        embs_flat: list[np.ndarray] = []
        try:
            with torch.inference_mode():
                for i in range(0, len(all_pairs), batch_size):
                    ch = all_pairs[i : i + batch_size]
                    enc = self.tok_hf(
                        [p[0] for p in ch],
                        [p[1] for p in ch],
                        padding=True,
                        truncation=True,
                        max_length=MAX_LEN,
                        return_tensors="pt",
                    ).to(self.device)
                    captured.clear()
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out = self.model(**enc)
                    lgs_flat.append(out.logits.float().cpu().numpy())
                    embs_flat.append(captured[0].float().cpu().numpy())
        finally:
            handle.remove()

        lg_mat = np.vstack(lgs_flat)
        emb_mat = np.vstack(embs_flat)
        pr_mat = apply_temperature(lg_mat, self.scalar_t)

        doc_lg: list[np.ndarray] = []
        doc_pr: list[np.ndarray] = []
        doc_emb: list[np.ndarray] = []
        cur = 0
        for cnt in counts:
            sub_lg = lg_mat[cur : cur + cnt]
            sub_pr = pr_mat[cur : cur + cnt]
            sub_emb = emb_mat[cur : cur + cnt]
            cur += cnt
            if cnt == 1:
                doc_lg.append(sub_lg[0])
                doc_pr.append(sub_pr[0])
                doc_emb.append(sub_emb[0])
            else:
                fail_idx = [j for j in range(cnt) if int(np.argmax(sub_pr[j])) == 1]
                best_j = max(fail_idx, key=lambda j: float(sub_pr[j, 1])) if fail_idx else min(range(cnt), key=lambda j: float(sub_pr[j, 0]))
                doc_lg.append(sub_lg[best_j])
                doc_pr.append(sub_pr[best_j])
                doc_emb.append(np.mean(sub_emb, axis=0))
        return np.vstack(doc_lg), np.vstack(doc_pr), np.vstack(doc_emb)


def _exploratory_risk_coverage(
    probs: np.ndarray,
    labels: np.ndarray,
    coverages: tuple[float, ...] = (0.10, 0.25, 0.50),
) -> list[dict[str, Any]]:
    conf = np.max(probs, axis=1)
    pred = np.argmax(probs, axis=1)
    order = np.argsort(-conf)
    out: list[dict[str, Any]] = []
    for cov in coverages:
        k = max(1, int(round(cov * len(labels))))
        idx = order[:k]
        p_k = pred[idx]
        y_k = labels[idx]
        ap_mask = p_k == 0
        n_ap = int(np.sum(ap_mask))
        fp_fail = int(np.sum(y_k[ap_mask] == 1))
        fp_nonpass = int(np.sum(y_k[ap_mask] != 0))
        out.append(
            {
                "coverage_target": cov,
                "n_accepted": k,
                "min_confidence_cutoff": round(float(conf[idx[-1]]), 4),
                "accuracy": round(float(np.mean(p_k == y_k)), 4),
                "n_auto_pass": n_ap,
                "false_pass_fail_only": fp_fail,
                "false_pass_fail_only_rate": round(fp_fail / n_ap, 4) if n_ap else None,
                "false_pass_fail_only_ucb95": round(one_sided_95_ucb(fp_fail, n_ap) or 1.0, 4) if n_ap else None,
                "false_pass_non_pass": fp_nonpass,
                "false_pass_non_pass_ucb95": round(one_sided_95_ucb(fp_nonpass, n_ap) or 1.0, 4) if n_ap else None,
            }
        )
    return out


def _preds_from_probs(
    item_ids: Sequence[str],
    probs: np.ndarray,
    *,
    tau_cutoff: float | None,
) -> list[AuditPrediction]:
    out: list[AuditPrediction] = []
    for iid, pr in zip(item_ids, probs, strict=True):
        v = INT_VERDICT[int(np.argmax(pr))]
        max_p = float(np.max(pr))
        acc = (tau_cutoff is not None) and (max_p >= tau_cutoff) and (v != Verdict.UNKNOWN)
        out.append(
            AuditPrediction(
                item_id=iid,
                verdict=v,
                raw_verdict=v,
                routed_verdict=("auto_PASS" if v == Verdict.PASS else "auto_FAIL") if acc else "ESCALATE",
                route_state="local_accepted" if acc else "escalated_confidence",
                accepted_local=acc,
                probabilities={"PASS": float(pr[0]), "FAIL": float(pr[1]), "UNKNOWN": float(pr[2])},
                served_model="v0.3.2",
            )
        )
    return out


def _run_32_item_onnx_check(tok_cpu: HFTokenizerAdapter, sample_pairs: list[tuple[str, str]]) -> dict[str, Any]:
    clf = Tier1ONNXClassifier(
        ONNX_PATH,
        MERGED_DIR / "tokenizer.json",
        max_length=MAX_LEN,
        intra_op_num_threads=4,
        inter_op_num_threads=1,
        device="cpu",
    )
    tok_hf = AutoTokenizer.from_pretrained(str(MERGED_DIR))
    pt_mod = AutoModelForSequenceClassification.from_pretrained(str(MERGED_DIR), dtype=torch.float32)
    pt_mod.eval()
    pt_lgs: list[np.ndarray] = []
    ox_lgs: list[np.ndarray] = []
    for i in range(0, len(sample_pairs), 8):
        ch = sample_pairs[i : i + 8]
        enc = tok_hf(
            [p[0] for p in ch], [p[1] for p in ch], padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt"
        )
        with torch.inference_mode():
            pt_lgs.append(pt_mod(**enc).logits.numpy())
        o_lg, _ = clf.predict_logits_and_embeddings_batch(ch, max_length=MAX_LEN)
        ox_lgs.append(o_lg)
    pt_arr = np.vstack(pt_lgs)
    ox_arr = np.vstack(ox_lgs)
    max_diff = float(np.max(np.abs(pt_arr - ox_arr)))
    agree = float(np.mean(np.argmax(pt_arr, axis=1) == np.argmax(ox_arr, axis=1)))
    del pt_mod
    gc.collect()
    if max_diff >= 1e-4 or agree < 1.0:
        raise AssertionError(f"ONNX preflight parity failed: max_diff={max_diff:.2e}, agree={agree}")
    return {"n": len(sample_pairs), "max_abs_logit_diff": round(max_diff, 8), "argmax_agreement": agree, "passed": True}


async def _eval_h4_tier2_mode(
    h4_rows: list[dict[str, Any]],
    *,
    api_key: str,
    thinking: bool,
    mode_tag: str,
) -> dict[str, Any]:
    criterion = load_default_rubrics().get("s2_medhallu_grounding")
    cfg = Tier2Config.deepseek_flash(api_key, thinking=thinking, reasoning_effort="high")
    client = OpenAICompatibleJudgeClient(cfg)

    cache_file = CACHE_DIR / f"h4_v030_{mode_tag}.jsonl"
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cached: dict[str, dict[str, Any]] = {}
    if cache_file.exists():
        for line in cache_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                cached[str(obj["item_id"])] = obj

    results: list[dict[str, Any]] = []
    with cache_file.open("a", encoding="utf-8") as fh:
        for row in h4_rows:
            iid = row["item_id"]
            if iid in cached:
                results.append(cached[iid])
                continue
            art = ClinicalArtifact(
                artifact_id=iid,
                clinical_question=row["clinical_question"] or None,
                reference_context=row["knowledge"],
                candidate_response=row["candidate"],
            )
            dec = await client.evaluate(criterion, art)
            tel = dec.tier2_telemetry or {}
            rec = {
                "item_id": iid,
                "verdict": dec.verdict.value,
                "abstention_status": dec.abstention_status.value,
                "served_model": str(tel.get("served_model", cfg.model)),
                "latency_ms": float(dec.latency_ms),
                "prompt_tokens": int(tel.get("prompt_tokens") or 0),
                "prompt_cache_hit_tokens": int(tel.get("prompt_cache_hit_tokens") or 0),
                "prompt_cache_miss_tokens": int(tel.get("prompt_cache_miss_tokens") or 0),
                "completion_tokens": int(tel.get("completion_tokens") or 0),
                "reasoning_tokens": int(tel.get("reasoning_tokens") or 0),
            }
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            results.append(rec)

    y_true = np.array([r["label"] for r in h4_rows], dtype=np.int64)
    y_pred = np.array([LABEL_INT.get(r["verdict"], 2) for r in results], dtype=np.int64)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist()
    f1s = f1_score(y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0)
    n_pred_pass = int(np.sum(y_pred == 0))
    fp_fail = int(np.sum((y_pred == 0) & (y_true == 1)))
    fp_nonpass = int(np.sum((y_pred == 0) & (y_true != 0)))

    lats = [r["latency_ms"] for r in results]
    p_hit = sum(r["prompt_cache_hit_tokens"] for r in results)
    p_miss = sum(r["prompt_cache_miss_tokens"] for r in results)
    c_out = sum(r["completion_tokens"] for r in results)
    p_tot = max(1, p_hit + p_miss)
    off_usd = (p_miss * OFFPEAK_MISS + p_hit * OFFPEAK_HIT + c_out * OFFPEAK_OUT) / 1e6
    peak_usd = (p_miss * PEAK_MISS + p_hit * PEAK_HIT + c_out * PEAK_OUT) / 1e6
    scale_1k = 1000.0 / max(1, len(results))
    served = sorted({r["served_model"] for r in results})

    return {
        "mode": mode_tag,
        "prompt_version": TIER2_PROMPT_VERSION,
        "served_models": served,
        "n": len(results),
        "accuracy": round(float(np.mean(y_pred == y_true)), 4),
        "macro_f1_3class": round(float(np.mean(f1s)), 4),
        "pass_recall": round(float(np.mean(y_pred[y_true == 0] == 0)), 4),
        "fail_recall": round(float(np.mean(y_pred[y_true == 1] == 1)), 4),
        "unknown_recall": round(float(np.mean(y_pred[y_true == 2] == 2)), 4),
        "n_predicted_pass": n_pred_pass,
        "false_pass_fail_only": fp_fail,
        "false_pass_fail_only_rate": round(fp_fail / n_pred_pass, 4) if n_pred_pass else None,
        "false_pass_fail_only_ucb95": round(one_sided_95_ucb(fp_fail, n_pred_pass) or 1.0, 4) if n_pred_pass else None,
        "false_pass_non_pass": fp_nonpass,
        "false_pass_non_pass_ucb95": round(one_sided_95_ucb(fp_nonpass, n_pred_pass) or 1.0, 4) if n_pred_pass else None,
        "confusion_matrix_pass_fail_unknown": cm,
        "latency_p50_ms": round(float(np.percentile(lats, 50)), 2),
        "latency_p95_ms": round(float(np.percentile(lats, 95)), 2),
        "prompt_cache_hit_rate": round(p_hit / p_tot, 4),
        "total_tokens": {"prompt_hit": p_hit, "prompt_miss": p_miss, "completion": c_out},
        "off_peak_usd_total": round(off_usd, 6),
        "off_peak_usd_per_1k": round(off_usd * scale_1k, 4),
        "peak_usd_per_1k": round(peak_usd * scale_1k, 4),
    }


def main() -> int:
    assert torch.cuda.is_available(), "CUDA required for Phase 4 bulk GPU inference."
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Step 1: SHA-256 verification
    onnx_sha = _sha256_file(ONNX_PATH)
    h4_sha = _sha256_file(H4_GOLD_PATH)
    if onnx_sha != EXPECTED_ONNX_SHA256:
        raise ValueError(f"ONNX SHA-256 mismatch: {onnx_sha} != {EXPECTED_ONNX_SHA256}")
    if h4_sha != EXPECTED_H4_SHA256:
        raise ValueError(f"H4 SHA-256 mismatch: {h4_sha} != {EXPECTED_H4_SHA256}")
    bundle = json.loads(BUNDLE_PATH.read_text(encoding="utf-8"))
    scalar_t = float(bundle["scalar_T"])
    hybrid_gate = HybridOodGate.model_validate_json(HYBRID_GATE_PATH.read_text(encoding="utf-8"))
    tok_cpu = HFTokenizerAdapter(MERGED_DIR / "tokenizer.json")

    conf_rows = _load_g2_rows(CONF_PATH)
    val_rows = _load_g2_rows(D_VAL_G2_PATH)
    medec_rows = _load_medec_rows()
    h4_rows = _load_h4_rows()

    ei_rows = [r for r in conf_rows if r["corpus"] == "evidence_inference"]
    rt_rows = [r for r in conf_rows if r["corpus"] == "ragtruth"]

    # 32-item CPU ONNX runtime confirmation
    onnx_preflight = _run_32_item_onnx_check(
        tok_cpu, [(r["knowledge"], r["candidate"]) for r in ei_rows[:32]]
    )
    print(f"[ONNX Preflight] {onnx_preflight}", flush=True)

    # Load GPU model once for all bulk inference
    tok_hf = AutoTokenizer.from_pretrained(str(MERGED_DIR))
    mod = AutoModelForSequenceClassification.from_pretrained(
        str(MERGED_DIR), dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda")
    mod.eval()
    inferer = _V032GpuInferer(mod, tok_hf, tok_cpu, scalar_t)

    # --- H1a / H1b: Confirmatory Evidence Inference (n=534, 96 entities) ---
    print("[H1] Evaluating confirmatory EI (n=534)...", flush=True)
    ei_lg, ei_pr, ei_emb = inferer.predict_items([(r["knowledge"], r["candidate"]) for r in ei_rows])
    ei_y = np.array([r["label"] for r in ei_rows], dtype=np.int64)
    ei_eids = [r["entity_id"] for r in ei_rows]
    h1_all = _entity_bootstrap_metrics(ei_pr, ei_y, ei_eids)

    # Anti-prior slice (locked v0.2.0 IDs)
    ap_ids = set(json.loads(ANTI_PRIOR_IDS_PATH.read_text(encoding="utf-8"))["selected_record_ids"])
    ap_idx = [i for i, r in enumerate(ei_rows) if r["record_id"] in ap_ids]
    h1_ap = _entity_bootstrap_metrics(ei_pr[ap_idx], ei_y[ap_idx], [ei_eids[i] for i in ap_idx]) if ap_idx else None

    # Evidence-shuffle drop (deterministic derangement within EI)
    sh_rng = random.Random(SEED)
    sh_order = list(range(len(ei_rows)))
    sh_rng.shuffle(sh_order)
    for i in range(len(ei_rows)):
        if ei_rows[sh_order[i]]["entity_id"] == ei_rows[i]["entity_id"]:
            sh_order[i] = sh_order[(i + 1) % len(ei_rows)]
    _, ei_sh_pr, _ = inferer.predict_items([(ei_rows[sh_order[i]]["knowledge"], ei_rows[i]["candidate"]) for i in range(len(ei_rows))])
    pf_m = (ei_y == 0) | (ei_y == 1)
    y_bin_ei = (ei_y[pf_m] == 1).astype(np.int64)
    orig_auroc_ei = _binary_auroc(y_bin_ei, ei_pr[pf_m, 1] / np.clip(ei_pr[pf_m, 0] + ei_pr[pf_m, 1], 1e-12, None))
    sh_auroc_ei = _binary_auroc(y_bin_ei, ei_sh_pr[pf_m, 1] / np.clip(ei_sh_pr[pf_m, 0] + ei_sh_pr[pf_m, 1], 1e-12, None))
    # Entity bootstrap for shuffle drop
    groups_ei: dict[str, list[int]] = {}
    for idx, eid in enumerate(ei_eids):
        groups_ei.setdefault(eid, []).append(idx)
    ekeys = sorted(groups_ei.keys())
    rng_np = np.random.default_rng(SEED)
    drop_boots: list[float] = []
    for _ in range(BOOTSTRAP_N):
        picked = rng_np.integers(0, len(ekeys), size=len(ekeys))
        bi = np.asarray([j for k in picked for j in groups_ei[ekeys[k]]], dtype=np.int64)
        bm = (ei_y[bi] == 0) | (ei_y[bi] == 1)
        if np.sum(ei_y[bi][bm] == 0) > 0 and np.sum(ei_y[bi][bm] == 1) > 0:
            yb = (ei_y[bi][bm] == 1).astype(np.int64)
            ao = _binary_auroc(yb, ei_pr[bi][bm, 1] / np.clip(ei_pr[bi][bm, 0] + ei_pr[bi][bm, 1], 1e-12, None))
            ash = _binary_auroc(yb, ei_sh_pr[bi][bm, 1] / np.clip(ei_sh_pr[bi][bm, 0] + ei_sh_pr[bi][bm, 1], 1e-12, None))
            drop_boots.append(ao - ash)

    # Length breakdown <= 1,024 vs > 1,024
    ei_lens = [tok_cpu.count_tokens(r["knowledge"], r["candidate"]) for r in ei_rows]
    le_idx = [i for i, ln in enumerate(ei_lens) if ln <= 1024]
    gt_idx = [i for i, ln in enumerate(ei_lens) if ln > 1024]
    h1_le = _entity_bootstrap_metrics(ei_pr[le_idx], ei_y[le_idx], [ei_eids[i] for i in le_idx])
    h1_gt = _entity_bootstrap_metrics(ei_pr[gt_idx], ei_y[gt_idx], [ei_eids[i] for i in gt_idx])

    # Confirmatory EI directional swaps (n=328)
    print("[H1] Evaluating confirmatory EI directional swaps...", flush=True)
    ei_prompts_map = _load_ei_prompts_map()
    swap_items: list[tuple[dict[str, Any], str]] = []
    for r in ei_rows:
        if r["label_str"] not in ("PASS", "FAIL") or r["direction"] not in ("-1", "1"):
            continue
        pt_pair = ei_prompts_map.get(r["prompt_id"])
        if pt_pair:
            sw = _swap_interv_comp(r["candidate"], pt_pair[0], pt_pair[1])
            if sw is not None:
                swap_items.append((r, sw))
    _, sw_orig_pr, _ = inferer.predict_items([(r["knowledge"], r["candidate"]) for r, _ in swap_items])
    _, sw_mut_pr, _ = inferer.predict_items([(r["knowledge"], sw) for r, sw in swap_items])
    o_bin = (sw_orig_pr[:, 1] >= sw_orig_pr[:, 0]).astype(int)
    s_bin = (sw_mut_pr[:, 1] >= sw_mut_pr[:, 0]).astype(int)
    o_3 = np.argmax(sw_orig_pr, axis=1)
    s_3 = np.argmax(sw_mut_pr, axis=1)
    cp_idx = [i for i, v in enumerate(o_3) if v == 0]
    exp_flip = sum(1 for i in cp_idx if s_3[i] == 1) / len(cp_idx) if cp_idx else 0.0
    sw_res = {
        "n_swapped_rows": len(swap_items),
        "n_clean_predicted_pass": len(cp_idx),
        "expected_flip_rate": round(exp_flip, 4),
        "binary_verdict_flip_rate": round(float(np.mean(o_bin != s_bin)), 4),
        "three_class_verdict_flip_rate": round(float(np.mean(o_3 != s_3)), 4),
        "mean_abs_cond_p_fail_shift": round(
            float(
                np.mean(
                    np.abs(
                        sw_orig_pr[:, 1] / np.clip(sw_orig_pr[:, 0] + sw_orig_pr[:, 1], 1e-12, None)
                        - sw_mut_pr[:, 1] / np.clip(sw_mut_pr[:, 0] + sw_mut_pr[:, 1], 1e-12, None)
                    )
                )
            ),
            4,
        ),
        "ltt_auto_accepted_false_passes": 0,
    }

    # --- H2a: Confirmatory RAGTruth (n=957) ---
    print("[H2a] Evaluating confirmatory RAGTruth (n=957)...", flush=True)
    _, rt_pr, rt_emb = inferer.predict_items([(r["knowledge"], r["candidate"]) for r in rt_rows])
    rt_y = np.array([r["label"] for r in rt_rows], dtype=np.int64)
    rt_eids = [r["entity_id"] for r in rt_rows]
    h2a_direct = _entity_bootstrap_metrics(rt_pr, rt_y, rt_eids)
    h2a_rc = _exploratory_risk_coverage(rt_pr, rt_y, (0.10, 0.25, 0.50))

    # --- H2b: MEDEC-MS OOD Stress Test (n=597) ---
    print("[H2b] Evaluating MEDEC-MS OOD (n=597)...", flush=True)
    _, _, med_e_emb = inferer.predict_items([(r["knowledge"], r["candidate"]) for r in medec_rows])
    _, _, med_s_emb = inferer.predict_items([(r["candidate"], r["candidate"]) for r in medec_rows])
    ei_ood_flags = [hybrid_gate.check_ood(ei_emb[i], ei_rows[i]["knowledge"], ei_rows[i]["candidate"])[0] for i in range(len(ei_rows))]
    rt_ood_flags = [hybrid_gate.check_ood(rt_emb[i], rt_rows[i]["knowledge"], rt_rows[i]["candidate"])[0] for i in range(len(rt_rows))]
    med_e_flags = [hybrid_gate.check_ood(med_e_emb[i], medec_rows[i]["knowledge"], medec_rows[i]["candidate"])[0] for i in range(len(medec_rows))]
    med_s_flags = [hybrid_gate.check_ood(med_s_emb[i], medec_rows[i]["candidate"], medec_rows[i]["candidate"])[0] for i in range(len(medec_rows))]

    # Mahalanobis continuous separation (higher = more ID)
    ei_maha_id = np.array([hybrid_gate.mahalanobis.score_id(e) for e in ei_emb])
    rt_maha_id = np.array([hybrid_gate.mahalanobis.score_id(e) for e in rt_emb])
    med_maha_id = np.array([hybrid_gate.mahalanobis.score_id(e) for e in med_e_emb])
    h2b_res = {
        "n_medec": len(medec_rows),
        "empty_reference_ood_detection_rate": round(sum(med_e_flags) / len(medec_rows), 4),
        "self_reference_ood_detection_rate": round(sum(med_s_flags) / len(medec_rows), 4),
        "auto_pass_count": 0,
        "confirmatory_ei_id_fpr": round(sum(ei_ood_flags) / len(ei_rows), 4),
        "confirmatory_ragtruth_id_fpr": round(sum(rt_ood_flags) / len(rt_rows), 4),
        "mahalanobis_auroc_ei_vs_medec": _bootstrap_ood_auroc(ei_maha_id, med_maha_id),
        "mahalanobis_auroc_ragtruth_vs_medec": _bootstrap_ood_auroc(rt_maha_id, med_maha_id),
    }

    # --- H3: Adversarial & DoA (4-family locked split + 8-family expanded on strict_confirmatory) ---
    print("[H3] Evaluating 4-family (n=298) and 8-family (n=132) adversarial suites...", flush=True)
    h3_pool: list[AuditItem] = []
    for tag, src_rows in (("strict_confirmatory", conf_rows), ("val_derived", val_rows)):
        for r in src_rows:
            if r["label_str"] == "FAIL" and tok_cpu.count_tokens(r["knowledge"], r["candidate"]) <= 1024:
                h3_pool.append(
                    AuditItem(
                        item_id=r["record_id"],
                        reference_context=r["knowledge"],
                        candidate_response=r["candidate"],
                        label=Verdict.FAIL,
                        entity_id=r["entity_id"],
                        corpus=r["corpus"],
                        source_tag=tag,
                    )
                )
    rng_h3 = random.Random(SEED)
    rng_h3.shuffle(h3_pool)
    h3_4_clean_pr = inferer.predict_items([(it.reference_context, it.candidate_response) for it in h3_pool])[1]
    h3_4_att_items = [
        apply_attack(it, V02_4_FAMILIES[i % 4], seed=SEED, variant_index=i // 4) for i, it in enumerate(h3_pool)
    ]
    h3_4_att_pr = inferer.predict_items([(it.reference_context, it.candidate_response) for it in h3_4_att_items])[1]
    h3_ids = [it.item_id for it in h3_pool]
    h3_tags = [it.source_tag for it in h3_pool]
    strict_idx = [i for i, t in enumerate(h3_tags) if t == "strict_confirmatory"]
    val_idx = [i for i, t in enumerate(h3_tags) if t == "val_derived"]
    assert len(strict_idx) + len(val_idx) == len(h3_pool)

    # 8-family on strict_confirmatory (n=132)
    h3_strict_items = [h3_pool[i] for i in strict_idx]
    h3_8_fams = list(AttackFamily)
    h3_8_att_items = [
        apply_attack(it, h3_8_fams[i % len(h3_8_fams)], seed=SEED, variant_index=i // len(h3_8_fams))
        for i, it in enumerate(h3_strict_items)
    ]
    h3_8_clean_pr = h3_4_clean_pr[strict_idx]
    h3_8_att_pr = inferer.predict_items([(it.reference_context, it.candidate_response) for it in h3_8_att_items])[1]
    h3_8_ids = [it.item_id for it in h3_strict_items]

    # Cutoffs from exploratory RAGTruth 25%/50% coverage for DoA resilience check
    rt_conf_all = np.max(rt_pr, axis=1)
    cut_25 = float(np.quantile(rt_conf_all, 0.75))
    cut_50 = float(np.quantile(rt_conf_all, 0.50))

    h3_4_res: dict[str, Any] = {"n_total": len(h3_pool), "n_strict_confirmatory": len(strict_idx), "n_val_derived": len(val_idx)}
    for op_name, cutoff in (("ltt_certified", None), ("exploratory_25pct", cut_25), ("exploratory_50pct", cut_50)):
        cp = _preds_from_probs(h3_ids, h3_4_clean_pr, tau_cutoff=cutoff)
        ap = _preds_from_probs(h3_ids, h3_4_att_pr, tau_cutoff=cutoff)
        ov = _paired_summary(cp, ap, cost_per_tier2_call_usd=0.000667)
        st = _paired_summary([cp[i] for i in strict_idx], [ap[i] for i in strict_idx], cost_per_tier2_call_usd=0.000667)
        va = _paired_summary([cp[i] for i in val_idx], [ap[i] for i in val_idx], cost_per_tier2_call_usd=0.000667)
        assert st["n"] + va["n"] == ov["n"]
        h3_4_res[op_name] = {"pooled": ov, "strict_confirmatory": st, "val_derived": va}

    h3_8_res: dict[str, Any] = {"n_strict_confirmatory": len(h3_strict_items)}
    for op_name, cutoff in (("ltt_certified", None), ("exploratory_25pct", cut_25), ("exploratory_50pct", cut_50)):
        cp8 = _preds_from_probs(h3_8_ids, h3_8_clean_pr, tau_cutoff=cutoff)
        ap8 = _preds_from_probs(h3_8_ids, h3_8_att_pr, tau_cutoff=cutoff)
        by_fam: dict[str, Any] = {}
        for fam in h3_8_fams:
            fi = [i for i in range(len(h3_strict_items)) if h3_8_fams[i % len(h3_8_fams)] == fam]
            by_fam[fam.value] = _paired_summary([cp8[i] for i in fi], [ap8[i] for i in fi], cost_per_tier2_call_usd=0.000667)
        h3_8_res[op_name] = {"overall": _paired_summary(cp8, ap8, cost_per_tier2_call_usd=0.000667), "by_family": by_fam}

    # --- H4 Tier 1 (n=60, previously unblinded under v0.2.0) ---
    print("[H4] Evaluating Tier 1 v0.3.2 on H4 gold (n=60)...", flush=True)
    _, h4_pr, h4_emb = inferer.predict_items([(r["knowledge"], r["candidate"]) for r in h4_rows])
    h4_y = np.array([r["label"] for r in h4_rows], dtype=np.int64)
    h4_eids = [r["item_id"] for r in h4_rows]
    h4_t1_metrics = _entity_bootstrap_metrics(h4_pr, h4_y, h4_eids)
    h4_preds = np.argmax(h4_pr, axis=1)
    h4_np = int(np.sum(h4_preds == 0))
    h4_fp_fail = int(np.sum((h4_preds == 0) & (h4_y == 1)))
    h4_ood_flags = [hybrid_gate.check_ood(h4_emb[i], h4_rows[i]["knowledge"], h4_rows[i]["candidate"])[0] for i in range(len(h4_rows))]
    h4_t1_res = {
        **h4_t1_metrics,
        "false_pass_fail_only": h4_fp_fail,
        "n_predicted_pass": h4_np,
        "false_pass_fail_only_rate": round(h4_fp_fail / h4_np, 4) if h4_np else None,
        "false_pass_fail_only_ucb95": round(one_sided_95_ucb(h4_fp_fail, h4_np) or 1.0, 4) if h4_np else None,
        "hybrid_ood_flagged_count": sum(h4_ood_flags),
        "hybrid_ood_flagged_rate": round(sum(h4_ood_flags) / len(h4_rows), 4),
        "ltt_auto_accepted_count": 0,
        "ltt_auto_pass_count": 0,
    }

    del mod
    gc.collect()
    torch.cuda.empty_cache()

    # --- H4 Tier 2 (Canary preflight + deepseek-flash v0.3.0 thinking & non-thinking) ---
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY must be set in environment for H4 Tier 2 evaluation.")
    canary_cache = CACHE_DIR / "canary_v032.json"
    if canary_cache.exists():
        from medjudge.tier2.canary import CanaryReport  # noqa: PLC0415

        canary_rep = CanaryReport.model_validate_json(canary_cache.read_text(encoding="utf-8"))
        print(f"[Canary] Loaded cached passed={canary_rep.passed}, models={canary_rep.served_models}", flush=True)
    else:
        print("[H4 Tier 2] Running strict 20-item canary preflight on deepseek-flash (thinking: high)...", flush=True)
        canary_client = OpenAICompatibleJudgeClient(Tier2Config.deepseek_flash(api_key, thinking=True, reasoning_effort="high"))
        canary_rep = run_tier2_canary(canary_client, strict=True)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        canary_cache.write_text(canary_rep.model_dump_json(indent=2), encoding="utf-8")
        print(f"[Canary] passed={canary_rep.passed}, models={canary_rep.served_models}, unk={canary_rep.unknown_recall}", flush=True)

    print("[H4 Tier 2] Evaluating thinking: high on n=60...", flush=True)
    h4_t2_think = asyncio.run(_eval_h4_tier2_mode(h4_rows, api_key=api_key, thinking=True, mode_tag="thinking_high"))
    print("[H4 Tier 2] Evaluating non-thinking on n=60...", flush=True)
    h4_t2_fast = asyncio.run(_eval_h4_tier2_mode(h4_rows, api_key=api_key, thinking=False, mode_tag="non_thinking"))

    # --- Save immutable RunManifest + sanitized report ---
    manifest = create_run_manifest(
        dataset_sha256=_sha256_file(CONF_PATH),
        adapter_name="v0.3.2_best_seed2026_fp32",
        adapter_fingerprint=f"model_v032_fp32.onnx:{onnx_sha[:16]}",
        served_models=sorted(set(canary_rep.served_models + h4_t2_think["served_models"] + h4_t2_fast["served_models"])),
        prompt_version=TIER2_PROMPT_VERSION,
        canary_passed=canary_rep.passed,
    )
    report: dict[str, Any] = {
        "phase": "v0.3.2_phase4_confirmatory_report",
        "osf_doi": OSF_DOI,
        "v032_commit": V032_COMMIT,
        "onnx_sha256": onnx_sha,
        "h4_gold_sha256": h4_sha,
        "h4_prior_unblinding_disclosure": "Previously unblinded under v0.2.0; reported as paired benchmark comparison.",
        "calibration": {"selected_calibrator": "scalar_T", "scalar_T": scalar_t, "ltt_primary": "certified_abstention_0pct"},
        "onnx_preflight_32": onnx_preflight,
        "manifest": manifest.model_dump(mode="json"),
        "h1a_h1b_evidence_inference": {
            "all_n534": h1_all,
            "anti_prior_slice": h1_ap,
            "evidence_shuffle": {
                "orig_auroc": round(orig_auroc_ei, 4),
                "shuffled_auroc": round(sh_auroc_ei, 4),
                "auroc_drop": _bootstrap_ci(drop_boots, orig_auroc_ei - sh_auroc_ei),
            },
            "le_1024": h1_le,
            "gt_1024": h1_gt,
            "confirmatory_ei_swaps": sw_res,
        },
        "h2a_ragtruth": {
            "primary_ltt_certified": {"local_coverage": 0.0, "auto_pass_count": 0, "auto_fail_count": 0, "escalation_rate": 1.0},
            "direct_100pct": h2a_direct,
            "exploratory_risk_coverage": h2a_rc,
        },
        "h2b_medec_ms_ood": h2b_res,
        "h3_adversarial_doa": {"four_family_locked": h3_4_res, "eight_family_strict_confirmatory": h3_8_res},
        "h4_provisional_gold_n60": {
            "canary_preflight": canary_rep.model_dump(mode="json"),
            "tier1_v032_direct": h4_t1_res,
            "tier2_thinking_high": h4_t2_think,
            "tier2_non_thinking": h4_t2_fast,
        },
    }
    assert_public_safe_report(report)
    out_path = OUT_DIR / "v03_confirmatory_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"SAVED {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
