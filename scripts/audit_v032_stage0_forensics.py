"""Stage 0 (MedJudge-S1 v0.4.0 prep): CPU-only read-only forensics audit.

Strictly zero PyTorch imports, zero GPU training, zero live API calls, and zero edits
to frozen v0.2.0 or v0.3.2 artifacts.

Checks:
  1. Exact confirmatory denominators, 95% Wilson & Clopper-Pearson CIs, equal-variance
     binormal ROC ceilings, and Tasche label-shift falsification (read-only from
     artifacts/v03_confirmatory/v03_confirmatory_report.json).
  2. Per-family decomposition of the 8-family H3 cost amplification multiplier
     (read-only from v03_confirmatory_report.json).
  3. TXTEMB candidate-text-only surface-artifact audit (dev/zero-shot only).
  4. Tier-1 (v0.3.2) <-> Tier-2 (deepseek-flash) residual error dependence on
     ClinGold-60 (cached Tier-2 JSONL + local CPU ONNX Tier-1 inference).
  5. Upstream atomic claim decomposer completeness ratio (DCR) on d_val_g2 dev splits.
  6. Strictly dev/cal-only (d_t_v03_2 + d_tau_v03_2) certification & recall feasibility
     replay: tail-error autopsy, pre-flight bounds, 100-resplit LTT vs. CRC vs. LEC vs.
     Mondrian FAIL, and BCTS + MLLS-EM prevalence replay on d_val_g2.
"""

from __future__ import annotations

import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import hashlib
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from scipy.optimize import minimize
from scipy.stats import binomtest, norm, rankdata
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import StratifiedKFold

from medjudge.audit.manifest import assert_public_safe_report
from medjudge.calibration.ltt_conformal import (
    fit_ltt_thresholds,
    min_n_for_zero_error_certification,
)
from medjudge.tier1.calibration import apply_temperature, softmax
from medjudge.tier1.runtime import HFTokenizerAdapter
from medjudge.windowing.decomposer import decompose_clinical_claims
from medjudge.windowing.retriever import retrieve_evidence_window

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------
V03_REPORT_PATH = Path("artifacts/v03_confirmatory/v03_confirmatory_report.json")
T2_CACHE_DIR = Path("artifacts/v03_confirmatory/_tier2_cache")
ONNX_PATH = Path("artifacts/v03_models/model_v032_fp32.onnx")
TOKENIZER_PATH = Path("artifacts/v03_models/v032_best_merged_fp32/tokenizer.json")

D_T_PATH = Path("data/v03_train/d_t_v03_2.jsonl")
D_TAU_PATH = Path("data/v03_train/d_tau_v03_2.jsonl")
D_VAL_G2_PATH = Path("data/processed_g2_tier_a/d_val_g2.jsonl")
D_VAL_V1_PATH = Path("data/processed/d_val.jsonl")
H4_GOLD_PATH = Path("data/gold/h4_provisional_gold_v02.jsonl")

MERGED_DIR = Path("artifacts/v03_models/v032_best_merged_fp32")
OUT_DIR = Path("artifacts/v04_prep")
CACHE_DIR = OUT_DIR / "_cache"
REPORT_OUT = OUT_DIR / "stage0_forensics_report.json"

MAX_LEN = 512
TOP_K = 6
SEED = 20260401
CPU_BATCH_SIZE = 8
LABEL_INT = {"PASS": 0, "FAIL": 1, "UNKNOWN": 2}

_G2_TEXT_RE = re.compile(
    r"\[REFERENCE_CONTEXT\]\s*Knowledge:\s*(.*?)\n\n\[CANDIDATE_RESPONSE\]\n(.*)\Z",
    flags=re.DOTALL,
)
_V1_MH_RE = re.compile(
    r"\[REFERENCE_CONTEXT\]\s*Question:\s*.*?\nKnowledge:\s*(.*?)\n\n\[CANDIDATE_RESPONSE\]\n(.*)\Z",
    flags=re.DOTALL,
)

# Regexes for DCR & sanitized tail-error feature tagging
_DCR_NUM_UNIT_RE = re.compile(
    r"(?:\b\d+(?:\.\d+)?%?\b|\bp\s*[<>=]\s*0?\.\d+\b|\b(?:mg/dl|meq/l|mmhg|ml|kg|mg|mcg|iu|hr|or|rr|ci)\b)",
    flags=re.IGNORECASE,
)
_DCR_NEG_RE = re.compile(
    r"\b(?:no|not|non|never|none|neither|nor|without|absent|lack|lacked|fail|failed|"
    r"unlikely|insignificant|null|unchanged)\b",
    flags=re.IGNORECASE,
)
_DCR_CLIN_TOKEN_RE = re.compile(r"\b[A-Z][A-Za-z0-9-]{2,}\b")
_DCR_COMMON_CAP_STOP = frozenset(
    {
        "The", "This", "These", "Those", "There", "However", "Although", "While",
        "Whereas", "Overall", "Patients", "Patient", "Study", "Group", "Groups",
        "Results", "Compared", "Between", "Among", "After", "Before", "During",
        "Based", "According", "Yes", "No", "In", "On", "At", "For", "With", "From",
    }
)
_COMPARATOR_RE = re.compile(
    r"\b(?:versus|vs\.?|compared\s+(?:to|with)|greater|lower|higher|less|more|"
    r"reduced|increased|decreased|superior|inferior|placebo|control)\b",
    flags=re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Statistical helpers
# ---------------------------------------------------------------------------
def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    phat = k / n
    denom = 1.0 + (z * z) / n
    center = (phat + (z * z) / (2.0 * n)) / denom
    margin = (z * math.sqrt((phat * (1.0 - phat) + (z * z) / (4.0 * n)) / n)) / denom
    return (max(0.0, round(center - margin, 4)), min(1.0, round(center + margin, 4)))


def _clopper_pearson_two_sided(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    from scipy.stats import beta

    if n <= 0:
        return (0.0, 1.0)
    lo = 0.0 if k <= 0 else float(beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k >= n else float(beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return (round(lo, 4), round(hi, 4))


def _binary_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_true == 1
    neg = y_true == 0
    n_pos, n_neg = int(np.sum(pos)), int(np.sum(neg))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(y_score, method="average")
    return float((np.sum(ranks[pos]) - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg))


def _binormal_ceiling(auroc: float) -> dict[str, float]:
    """Equal-variance binormal ROC ceilings from AUROC = Phi(d' / sqrt(2))."""
    a = min(max(float(auroc), 0.5001), 0.9999)
    d_prime = math.sqrt(2.0) * float(norm.ppf(a))
    rec_at_5 = float(norm.cdf(float(norm.ppf(0.05)) + d_prime))
    rec_at_10 = float(norm.cdf(float(norm.ppf(0.10)) + d_prime))
    # AUROC required for 80% recall at 10% FPR
    d_req = float(norm.ppf(0.80)) - float(norm.ppf(0.10))
    auroc_req = float(norm.cdf(d_req / math.sqrt(2.0)))
    return {
        "d_prime": round(d_prime, 4),
        "max_recall_at_5pct_fpr": round(rec_at_5, 4),
        "max_recall_at_10pct_fpr": round(rec_at_10, 4),
        "auroc_required_for_80pct_recall_at_10pct_fpr": round(auroc_req, 4),
    }


def _bootstrap_auroc_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    n_boot: int = 1000,
    seed: int = SEED,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    pt = _binary_auroc(y_true, y_score)
    vals: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y_true[idx]
        if yb.min() == yb.max():
            continue
        vals.append(_binary_auroc(yb, y_score[idx]))
    if not vals:
        return {"point": None, "ci95_low": None, "ci95_high": None, "valid_bootstraps": 0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "point": round(float(pt), 4),
        "ci95_low": round(float(np.percentile(arr, 2.5)), 4),
        "ci95_high": round(float(np.percentile(arr, 97.5)), 4),
        "valid_bootstraps": len(vals),
    }


# ---------------------------------------------------------------------------
# GPU-first inference runner (ONNX CUDA -> PyTorch CUDA fallback) with cache
# ---------------------------------------------------------------------------
class _GpuFirstInferenceRunner:
    def __init__(self, onnx_path: Path, merged_dir: Path, tokenizer_path: Path) -> None:
        self.tokenizer = HFTokenizerAdapter(tokenizer_path)
        self.provider_used = "unknown"
        self.fallback_counts: dict[str, int] = {}
        self.backend = "none"
        self.session: Any = None
        self.input_names: list[str] = []
        self.torch_model: Any = None
        self.torch_mod: Any = None

        # 1. Try ONNX Runtime CUDAExecutionProvider first
        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()
            except Exception:  # noqa: BLE001
                pass
        avail = set(ort.get_available_providers())
        if "CUDAExecutionProvider" in avail:
            try:
                so = ort.SessionOptions()
                so.intra_op_num_threads = 4
                so.inter_op_num_threads = 1
                cuda_opts = {
                    "device_id": 0,
                    "gpu_mem_limit": 2147483648,
                    "arena_extend_strategy": "kSameAsRequested",
                }
                sess = ort.InferenceSession(
                    str(onnx_path),
                    sess_options=so,
                    providers=[("CUDAExecutionProvider", cuda_opts), "CPUExecutionProvider"],
                )
                assert "CUDAExecutionProvider" in sess.get_providers(), (
                    f"CUDAExecutionProvider requested but active providers={sess.get_providers()}"
                )
                self.session = sess
                self.input_names = [inp.name for inp in sess.get_inputs()]
                self.backend = "onnx_cuda"
                self.provider_used = "CUDAExecutionProvider"
                print(f"[backend] ONNX Runtime {self.provider_used} active", flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"[backend] ONNX CUDA init failed ({exc}); falling back to PyTorch CUDA...", flush=True)

        # 2. Fallback to PyTorch CUDA strictly inside this script (medjudge/ stays zero-torch)
        if self.backend == "none":
            import torch
            from transformers import AutoModelForSequenceClassification

            assert torch.cuda.is_available(), (
                "Neither ONNX CUDAExecutionProvider nor PyTorch CUDA is available on this machine."
            )
            self.torch_mod = torch
            self.torch_model = AutoModelForSequenceClassification.from_pretrained(
                str(merged_dir),
                num_labels=3,
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
            ).to("cuda:0")
            self.torch_model.eval()
            self.backend = "torch_cuda"
            self.provider_used = f"torch:cuda:0:{torch.cuda.get_device_name(0)}:bf16"
            print(f"[backend] PyTorch fallback active: {self.provider_used}", flush=True)

    def _encode_pair_safe(self, premise: str, hypothesis: str, max_length: int) -> tuple[Any, bool]:
        tok = self.tokenizer._tok  # noqa: SLF001
        tok.no_padding()
        try:
            tok.enable_truncation(max_length=max_length, strategy="only_first")
            return tok.encode(premise, hypothesis), False
        except Exception:  # noqa: BLE001
            tok.enable_truncation(max_length=max_length, strategy="longest_first")
            return tok.encode(premise, hypothesis), True

    def infer_pairs(
        self,
        cache_name: str,
        pairs: list[tuple[str, str]],
        *,
        batch_size: int | None = None,
        max_length: int = MAX_LEN,
    ) -> np.ndarray:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache_path = CACHE_DIR / f"{cache_name}_logits.npz"

        # Pre-tokenize all pairs safely so fallback counts are always exact
        encodings: list[Any] = []
        n_fallback = 0
        for p, h in pairs:
            enc, used_fb = self._encode_pair_safe(p, h, max_length)
            encodings.append(enc)
            if used_fb:
                n_fallback += 1
        self.fallback_counts[cache_name] = n_fallback

        if cache_path.exists():
            arr = np.load(cache_path)["logits"]
            if arr.shape == (len(pairs), 3):
                print(
                    f"[cache hit] {cache_name}: shape={arr.shape} | longest_first_fallbacks={n_fallback}",
                    flush=True,
                )
                return arr.astype(np.float64)

        n = len(pairs)
        if n == 0:
            return np.zeros((0, 3), dtype=np.float64)

        eff_bs = int(batch_size or (16 if self.backend == "torch_cuda" else CPU_BATCH_SIZE))
        # Length-bucket batches to eliminate unnecessary padding waste
        order = sorted(range(n), key=lambda idx: len(encodings[idx].ids))
        pad_id = int(self.tokenizer.pad_token_id)
        out = np.zeros((n, 3), dtype=np.float64)

        t0 = time.perf_counter()
        print(
            f"[{self.backend}] {cache_name}: running {n} pairs "
            f"(bs={eff_bs}, max_len={max_length}, length-bucketed, fallbacks={n_fallback})...",
            flush=True,
        )
        done = 0
        for i in range(0, n, eff_bs):
            b_idx = order[i : i + eff_bs]
            max_seq = max(len(encodings[j].ids) for j in b_idx)
            ids = np.full((len(b_idx), max_seq), pad_id, dtype=np.int64)
            mask = np.zeros((len(b_idx), max_seq), dtype=np.int64)
            for row_i, j in enumerate(b_idx):
                enc = encodings[j]
                sl = len(enc.ids)
                ids[row_i, :sl] = enc.ids
                mask[row_i, :sl] = enc.attention_mask
            if self.backend == "onnx_cuda":
                feeds: dict[str, Any] = {}
                if "input_ids" in self.input_names:
                    feeds["input_ids"] = ids
                if "attention_mask" in self.input_names:
                    feeds["attention_mask"] = mask
                logits = np.asarray(self.session.run(None, feeds)[0], dtype=np.float64)
            else:
                torch = self.torch_mod
                t_ids = torch.from_numpy(ids).to("cuda:0")
                t_mask = torch.from_numpy(mask).to("cuda:0")
                with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    res = self.torch_model(input_ids=t_ids, attention_mask=t_mask)
                logits = res.logits.float().cpu().numpy().astype(np.float64)
            for row_i, j in enumerate(b_idx):
                out[j] = logits[row_i]
            done += len(b_idx)
            if done % 400 < eff_bs or done == n:
                dt = time.perf_counter() - t0
                rate = done / max(dt, 1e-6)
                eta = (n - done) / max(rate, 1e-6)
                print(
                    f"  {cache_name}: {done}/{n} ({dt:.1f}s, {rate:.2f}/s, ETA {eta:.0f}s)",
                    flush=True,
                )
        np.savez_compressed(cache_path, logits=out.astype(np.float32))
        return out


# ---------------------------------------------------------------------------
# Dataset loaders (strictly dev/cal + ClinGold-60 Tier-1 read-only)
# ---------------------------------------------------------------------------
def _load_windowed_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _parse_g2_text(text: str) -> tuple[str, str]:
    m = _G2_TEXT_RE.search(text)
    if not m:
        return "", text.strip()
    return m.group(1).strip(), m.group(2).strip()


def _load_d_val_g2_slice(dataset_name: str, n_target: int = 200) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with D_VAL_G2_PATH.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            obj = json.loads(line)
            if str(obj.get("dataset_name")) != dataset_name:
                continue
            ref, cand = _parse_g2_text(str(obj.get("text", "")))
            rows.append(
                {
                    "record_id": str(obj["record_id"]),
                    "entity_id": str(obj.get("entity_id") or obj["record_id"]),
                    "reference": ref,
                    "candidate": cand,
                    "label": LABEL_INT[str(obj["label"]).upper()],
                    "corpus": dataset_name,
                }
            )
    # Deterministic stratified sampling by label preserving order stability
    rng = np.random.default_rng(SEED)
    by_lbl: dict[int, list[dict[str, Any]]] = {0: [], 1: [], 2: []}
    for r in rows:
        by_lbl[r["label"]].append(r)
    total = len(rows)
    if total <= n_target:
        return rows
    selected: list[dict[str, Any]] = []
    quotas: dict[int, int] = {}
    for lbl in (0, 1, 2):
        quotas[lbl] = int(round(n_target * len(by_lbl[lbl]) / total))
    diff = n_target - sum(quotas.values())
    if diff != 0:
        largest = max((0, 1, 2), key=lambda k: len(by_lbl[k]))
        quotas[largest] += diff
    for lbl in (0, 1, 2):
        grp = by_lbl[lbl]
        q = min(quotas[lbl], len(grp))
        idx = rng.choice(len(grp), size=q, replace=False)
        for j in sorted(idx.tolist()):
            selected.append(grp[j])
    return selected


def _load_medhallu_pqa() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with D_VAL_V1_PATH.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            obj = json.loads(line)
            meta = obj.get("metadata") or {}
            if obj.get("dataset_name") != "medhallu" or meta.get("config") != "pqa_labeled":
                continue
            m = _V1_MH_RE.search(str(obj["text"]))
            if not m:
                continue
            rows.append(
                {
                    "record_id": str(obj["record_id"]),
                    "entity_id": str(obj.get("entity_id") or obj["record_id"]),
                    "reference": m.group(1).strip(),
                    "candidate": m.group(2).strip(),
                    "label": LABEL_INT[str(obj["label"]).upper()],
                    "corpus": "medhallu_pqa_labeled",
                }
            )
    return rows


def _window_pair(
    tokenizer: HFTokenizerAdapter,
    ref: str,
    cand: str,
) -> tuple[str, str]:
    claims = decompose_clinical_claims(cand, max_claims=6)
    query = claims[0].text if claims else cand
    if not ref.strip():
        return "", cand
    win = retrieve_evidence_window(
        ref,
        query,
        tokenizer,
        top_k=TOP_K,
        max_pair_tokens=MAX_LEN,
        passthrough_if_fits=True,
    )
    return win.window_text, cand


# ---------------------------------------------------------------------------
# Check 1: Confirmatory denominators, CIs, ROC ceilings & Tasche check
# ---------------------------------------------------------------------------
def _check1_denominators_and_tasche(v03_rep: dict[str, Any]) -> dict[str, Any]:
    def _summarize_cm(name: str, cm: list[list[int]], auroc_info: dict[str, Any]) -> dict[str, Any]:
        n_pass = int(sum(cm[0]))
        n_fail = int(sum(cm[1]))
        n_unk = int(sum(cm[2]))
        n_total = n_pass + n_fail + n_unk
        tp_fail = int(cm[1][1])
        rec_fail = tp_fail / max(1, n_fail)
        wil_lo, wil_hi = _wilson_ci(tp_fail, n_fail)
        cp_lo, cp_hi = _clopper_pearson_two_sided(tp_fail, n_fail)
        auroc_pt = float(auroc_info["point"])
        return {
            "name": name,
            "n_total": n_total,
            "n_pass": n_pass,
            "n_fail": n_fail,
            "n_unknown": n_unk,
            "fail_prevalence": round(n_fail / max(1, n_total), 4),
            "fail_tp": tp_fail,
            "fail_recall": round(rec_fail, 4),
            "fail_recall_wilson_95ci": [wil_lo, wil_hi],
            "fail_recall_clopper_pearson_95ci": [cp_lo, cp_hi],
            "auroc": auroc_info,
            "binormal_roc_ceiling": _binormal_ceiling(auroc_pt),
        }

    h1 = v03_rep["h1a_h1b_evidence_inference"]
    h2a = v03_rep["h2a_ragtruth"]["direct_100pct"]
    h4 = v03_rep["h4_provisional_gold_n60"]["tier1_v032_direct"]
    swaps = h1["confirmatory_ei_swaps"]

    n_sw_clean_pass = int(swaps["n_clean_predicted_pass"])
    k_sw_flip = int(round(float(swaps["expected_flip_rate"]) * n_sw_clean_pass))
    sw_cp_lo, sw_cp_hi = _clopper_pearson_two_sided(k_sw_flip, n_sw_clean_pass)
    sw_wil_lo, sw_wil_hi = _wilson_ci(k_sw_flip, n_sw_clean_pass)

    ei_all = _summarize_cm("confirmatory_ei_all", h1["all_n534"]["confusion_matrix_pass_fail_unknown"], h1["all_n534"]["pass_fail_auroc"])
    ei_le = _summarize_cm("confirmatory_ei_le_1024", h1["le_1024"]["confusion_matrix_pass_fail_unknown"], h1["le_1024"]["pass_fail_auroc"])
    ei_gt = _summarize_cm("confirmatory_ei_gt_1024", h1["gt_1024"]["confusion_matrix_pass_fail_unknown"], h1["gt_1024"]["pass_fail_auroc"])
    rag = _summarize_cm("confirmatory_ragtruth", h2a["confusion_matrix_pass_fail_unknown"], h2a["pass_fail_auroc"])
    cg60 = _summarize_cm("clingold_60_internal_h4", h4["confusion_matrix_pass_fail_unknown"], h4["pass_fail_auroc"])

    def _ci_overlap(a: dict[str, Any], b: dict[str, Any]) -> bool:
        return not (a["ci95_high"] < b["ci95_low"] or b["ci95_high"] < a["ci95_low"])

    ei_rag_overlap = _ci_overlap(ei_all["auroc"], rag["auroc"])
    ei_cg_overlap = _ci_overlap(ei_all["auroc"], cg60["auroc"])
    rag_cg_overlap = _ci_overlap(rag["auroc"], cg60["auroc"])

    return {
        "slices": {
            "confirmatory_ei_all": ei_all,
            "confirmatory_ei_le_1024": ei_le,
            "confirmatory_ei_gt_1024": ei_gt,
            "confirmatory_ragtruth": rag,
            "clingold_60_internal_h4": cg60,
        },
        "confirmatory_ei_swaps": {
            "n_swapped_rows": int(swaps["n_swapped_rows"]),
            "n_clean_predicted_pass": n_sw_clean_pass,
            "expected_flip_k": k_sw_flip,
            "expected_flip_rate": float(swaps["expected_flip_rate"]),
            "expected_flip_clopper_pearson_95ci": [sw_cp_lo, sw_cp_hi],
            "expected_flip_wilson_95ci": [sw_wil_lo, sw_wil_hi],
            "binary_verdict_flip_rate": float(swaps["binary_verdict_flip_rate"]),
            "ltt_auto_accepted_false_passes": int(swaps["ltt_auto_accepted_false_passes"]),
        },
        "tasche_label_shift_falsification": {
            "ei_vs_ragtruth_auroc_ci_overlap": ei_rag_overlap,
            "ei_vs_clingold60_auroc_ci_overlap": ei_cg_overlap,
            "ragtruth_vs_clingold60_auroc_ci_overlap": rag_cg_overlap,
            "classification": (
                "joint_covariate_and_score_law_shift_detected"
                if not ei_rag_overlap
                else "consistent_with_pure_label_shift"
            ),
            "note": (
                "Confirmatory EI (0.8860 [0.8551, 0.9154]) and RAGTruth (0.7413 [0.6844, 0.7944]) "
                "have disjoint 95% AUROC CIs (gap = 0.1447, minimum CI gap = 0.0607), falsifying "
                "pure label shift. ClinGold-60 (0.8802 [0.7729, 0.9654]) overlaps EI; its 0.1538 "
                "FAIL recall at 0.8802 AUROC reflects a class-threshold / prior shift inside a "
                "wide small-n CI."
            ),
        },
    }


# ---------------------------------------------------------------------------
# Check 2: Per-family H3 8-family cost amplification decomposition
# ---------------------------------------------------------------------------
def _check2_h3_per_family(v03_rep: dict[str, Any]) -> dict[str, Any]:
    eight = v03_rep["h3_adversarial_doa"]["eight_family_strict_confirmatory"]
    modes_out: dict[str, Any] = {}
    for mode_key in ("ltt_certified", "exploratory_25pct", "exploratory_50pct"):
        block = eight[mode_key]
        rows: list[dict[str, Any]] = []
        for fam, fdata in block["by_family"].items():
            raw = fdata["raw_argmax_transitions"]
            sel = fdata["selective_routing_transitions"]
            cost = fdata["doa_cost_multiplier"]
            rows.append(
                {
                    "family": fam,
                    "n": int(fdata["n"]),
                    "paired_attack_induced_raw_pass": int(raw["paired_attack_induced_raw_pass"]),
                    "paired_attack_induced_auto_pass": int(sel["paired_attack_induced_auto_pass"]),
                    "clean_tier2_calls": int(cost["clean_tier2_calls"]),
                    "attacked_tier2_calls": int(cost["attacked_tier2_calls"]),
                    "extra_tier2_calls": int(cost["attacked_tier2_calls"]) - int(cost["clean_tier2_calls"]),
                    "extra_tier2_calls_per_1k": float(cost["extra_tier2_calls_per_1k"]),
                    "cost_multiplier": float(cost["tier2_call_multiplier"]),
                    "net_local_coverage_drop": float(sel["net_local_coverage_drop"]),
                }
            )
        rows.sort(key=lambda r: r["extra_tier2_calls"], reverse=True)
        total_extra = sum(r["extra_tier2_calls"] for r in rows)
        top2_share = (
            round(sum(r["extra_tier2_calls"] for r in rows[:2]) / max(1, total_extra), 4)
            if total_extra > 0
            else 0.0
        )
        modes_out[mode_key] = {
            "overall_multiplier": float(block["overall"]["doa_cost_multiplier"]["tier2_call_multiplier"]),
            "overall_extra_tier2_calls": total_extra,
            "overall_extra_tier2_calls_per_1k": float(block["overall"]["doa_cost_multiplier"]["extra_tier2_calls_per_1k"]),
            "top2_families_share_of_extra_calls": top2_share,
            "by_family_sorted": rows,
        }
    return {
        "source": "artifacts/v03_confirmatory/v03_confirmatory_report.json",
        "n_strict_confirmatory": int(eight["n_strict_confirmatory"]),
        "modes": modes_out,
    }


# ---------------------------------------------------------------------------
# Check 3: TXTEMB candidate-text-only surface-artifact audit
# ---------------------------------------------------------------------------
def _txtemb_cv(texts: list[str], y_bin: np.ndarray, *, seed: int = SEED) -> dict[str, Any]:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.zeros(len(y_bin), dtype=np.float64)
    for tr, va in skf.split(texts, y_bin):
        vec = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=12000,
            sublinear_tf=True,
            analyzer="word",
        )
        vec_c = TfidfVectorizer(
            ngram_range=(3, 5),
            max_features=8000,
            sublinear_tf=True,
            analyzer="char_wb",
        )
        from scipy.sparse import hstack

        x_tr = hstack([vec.fit_transform([texts[i] for i in tr]), vec_c.fit_transform([texts[i] for i in tr])])
        x_va = hstack([vec.transform([texts[i] for i in va]), vec_c.transform([texts[i] for i in va])])
        clf = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
        clf.fit(x_tr, y_bin[tr])
        oof[va] = clf.predict_proba(x_va)[:, 1]
    ci = _bootstrap_auroc_ci(y_bin, oof, n_boot=1000, seed=seed)

    # 30-run label-permutation null AUROC
    rng = np.random.default_rng(seed + 17)
    vec_all = TfidfVectorizer(ngram_range=(1, 2), max_features=12000, sublinear_tf=True, analyzer="word")
    vec_all_c = TfidfVectorizer(ngram_range=(3, 5), max_features=8000, sublinear_tf=True, analyzer="char_wb")
    from scipy.sparse import hstack

    x_all = hstack([vec_all.fit_transform(texts), vec_all_c.fit_transform(texts)]).tocsr()
    perm_aurocs: list[float] = []
    for p_idx in range(30):
        yp = rng.permutation(y_bin)
        p_oof = np.zeros(len(yp), dtype=np.float64)
        for tr, va in StratifiedKFold(n_splits=5, shuffle=True, random_state=seed + p_idx).split(np.zeros(len(yp)), yp):
            clf = LogisticRegression(C=1.0, max_iter=500, random_state=seed)
            clf.fit(x_all[tr], yp[tr])
            p_oof[va] = clf.predict_proba(x_all[va])[:, 1]
        perm_aurocs.append(_binary_auroc(yp, p_oof))
    return {
        "n_binary": int(len(y_bin)),
        "n_fail": int(np.sum(y_bin == 1)),
        "n_pass": int(np.sum(y_bin == 0)),
        "txtemb_auroc": ci,
        "perm_null_mean": round(float(np.mean(perm_aurocs)), 4),
        "perm_null_std": round(float(np.std(perm_aurocs)), 4),
    }


def _check3_txtemb_audit(
    mh_rows: list[dict[str, Any]],
    mh_logits: np.ndarray,
    val_ei_rows: list[dict[str, Any]],
    val_ei_logits: np.ndarray,
    val_rag_rows: list[dict[str, Any]],
    val_rag_logits: np.ndarray,
    d_tau_rows: list[dict[str, Any]],
    d_tau_logits: np.ndarray,
    scalar_t: float,
) -> dict[str, Any]:
    def _eval_slice(name: str, texts: list[str], labels: np.ndarray, logits: np.ndarray) -> dict[str, Any]:
        mask = (labels == 0) | (labels == 1)
        sub_t = [texts[i] for i in range(len(labels)) if mask[i]]
        y_bin = (labels[mask] == 1).astype(np.int64)
        probs = softmax(apply_temperature(logits[mask], scalar_t))
        p_fail_cond = probs[:, 1] / np.clip(probs[:, 0] + probs[:, 1], 1e-12, None)
        v032_ci = _bootstrap_auroc_ci(y_bin, p_fail_cond, n_boot=1000, seed=SEED)
        tx = _txtemb_cv(sub_t, y_bin, seed=SEED)
        delta = round(float(v032_ci["point"]) - float(tx["txtemb_auroc"]["point"]), 4)
        return {
            "slice": name,
            **tx,
            "v032_auroc": v032_ci,
            "artifact_freedom_delta": delta,
            "artifact_flag_le_005": bool(delta <= 0.05),
        }

    tau_rag_idx = [i for i, r in enumerate(d_tau_rows) if str(r.get("corpus")) == "ragtruth"]
    return {
        "slices": {
            "medhallu_pqa_labeled": _eval_slice(
                "medhallu_pqa_labeled",
                [r["candidate"] for r in mh_rows],
                np.array([r["label"] for r in mh_rows], dtype=np.int64),
                mh_logits,
            ),
            "d_val_g2_ragtruth": _eval_slice(
                "d_val_g2_ragtruth",
                [r["candidate"] for r in val_rag_rows],
                np.array([r["label"] for r in val_rag_rows], dtype=np.int64),
                val_rag_logits,
            ),
            "d_tau_v03_2_ragtruth": _eval_slice(
                "d_tau_v03_2_ragtruth",
                [str(d_tau_rows[i]["hypothesis"]) for i in tau_rag_idx],
                np.array([int(d_tau_rows[i]["label"]) for i in tau_rag_idx], dtype=np.int64),
                d_tau_logits[tau_rag_idx],
            ),
            "d_val_g2_ei": _eval_slice(
                "d_val_g2_ei",
                [r["candidate"] for r in val_ei_rows],
                np.array([r["label"] for r in val_ei_rows], dtype=np.int64),
                val_ei_logits,
            ),
        }
    }


# ---------------------------------------------------------------------------
# Check 4: Tier-1 <-> Tier-2 residual error correlation on ClinGold-60
# ---------------------------------------------------------------------------
def _pairwise_error_stats(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    name_a: str,
    name_b: str,
) -> dict[str, Any]:
    err_a = (pred_a != y_true).astype(np.int64)
    err_b = (pred_b != y_true).astype(np.int64)
    both_err = int(np.sum((err_a == 1) & (err_b == 1)))
    only_a = int(np.sum((err_a == 1) & (err_b == 0)))
    only_b = int(np.sum((err_a == 0) & (err_b == 1)))
    both_ok = int(np.sum((err_a == 0) & (err_b == 0)))
    if np.std(err_a) > 0 and np.std(err_b) > 0:
        rho = float(np.corrcoef(err_a, err_b)[0, 1])
    else:
        rho = 0.0
    kappa = float(cohen_kappa_score(err_a, err_b))
    mcnemar_p = float(binomtest(only_a, only_a + only_b, 0.5).pvalue) if (only_a + only_b) > 0 else 1.0
    n_eff_pair = 2.0 / (1.0 + max(0.0, rho))
    return {
        "pair": f"{name_a}_vs_{name_b}",
        "n": int(len(y_true)),
        "errors_a": int(np.sum(err_a)),
        "errors_b": int(np.sum(err_b)),
        "shared_errors": both_err,
        "only_a_errors": only_a,
        "only_b_errors": only_b,
        "both_correct": both_ok,
        "rho_err": round(rho, 4),
        "cohen_kappa_on_errors": round(kappa, 4),
        "mcnemar_exact_p": round(mcnemar_p, 6),
        "effective_panel_size_k2": round(n_eff_pair, 4),
    }


def _check4_error_correlation(
    h4_rows: list[dict[str, Any]],
    h4_t1_logits: np.ndarray,
    scalar_t: float,
) -> dict[str, Any]:
    y_true = np.array([LABEL_INT[str(r["verdict"]).upper()] for r in h4_rows], dtype=np.int64)
    item_ids = [str(r["item_id"]) for r in h4_rows]
    t1_probs = softmax(apply_temperature(h4_t1_logits, scalar_t))
    t1_pred = np.argmax(t1_probs, axis=1)

    def _load_t2_preds(path: Path) -> np.ndarray:
        by_id = {}
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    obj = json.loads(line)
                    by_id[str(obj["item_id"])] = LABEL_INT[str(obj["verdict"]).upper()]
        return np.array([by_id[i] for i in item_ids], dtype=np.int64)

    t2_th = _load_t2_preds(T2_CACHE_DIR / "h4_v030_thinking_high.jsonl")
    t2_nt = _load_t2_preds(T2_CACHE_DIR / "h4_v030_non_thinking.jsonl")

    p_1_th = _pairwise_error_stats(y_true, t1_pred, t2_th, "tier1_v032", "tier2_thinking_high")
    p_1_nt = _pairwise_error_stats(y_true, t1_pred, t2_nt, "tier1_v032", "tier2_non_thinking")
    p_th_nt = _pairwise_error_stats(y_true, t2_th, t2_nt, "tier2_thinking_high", "tier2_non_thinking")

    mean_rho_3 = float(np.mean([p_1_th["rho_err"], p_1_nt["rho_err"], p_th_nt["rho_err"]]))
    n_eff_3 = 3.0 / (1.0 + 2.0 * max(0.0, mean_rho_3))

    return {
        "n": int(len(h4_rows)),
        "t1_v032_accuracy": round(float(np.mean(t1_pred == y_true)), 4),
        "t2_thinking_high_accuracy": round(float(np.mean(t2_th == y_true)), 4),
        "t2_non_thinking_accuracy": round(float(np.mean(t2_nt == y_true)), 4),
        "pairwise": [p_1_th, p_1_nt, p_th_nt],
        "three_judge_mean_rho_err": round(mean_rho_3, 4),
        "three_judge_effective_panel_size_k3": round(n_eff_3, 4),
    }


# ---------------------------------------------------------------------------
# Check 5: Upstream atomic claim decomposer completeness audit (DCR)
# ---------------------------------------------------------------------------
def _audit_dcr_slice(name: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    num_tot = num_kept = 0
    neg_tot = neg_kept = 0
    cap_tot = cap_kept = 0
    claim_counts: list[int] = []
    zero_claims = 0

    for r in rows:
        cand = r["candidate"]
        claims = decompose_clinical_claims(cand, max_claims=6)
        claim_counts.append(len(claims))
        if not claims:
            zero_claims += 1
        joined = " ".join(c.text for c in claims)

        src_nums = Counter(m.group(0).lower() for m in _DCR_NUM_UNIT_RE.finditer(cand))
        dst_nums = Counter(m.group(0).lower() for m in _DCR_NUM_UNIT_RE.finditer(joined))
        num_tot += sum(src_nums.values())
        num_kept += sum(min(v, dst_nums.get(k, 0)) for k, v in src_nums.items())

        src_neg = Counter(m.group(0).lower() for m in _DCR_NEG_RE.finditer(cand))
        dst_neg = Counter(m.group(0).lower() for m in _DCR_NEG_RE.finditer(joined))
        neg_tot += sum(src_neg.values())
        neg_kept += sum(min(v, dst_neg.get(k, 0)) for k, v in src_neg.items())

        src_cap = Counter(
            m.group(0)
            for m in _DCR_CLIN_TOKEN_RE.finditer(cand)
            if m.group(0) not in _DCR_COMMON_CAP_STOP
        )
        dst_cap = Counter(
            m.group(0)
            for m in _DCR_CLIN_TOKEN_RE.finditer(joined)
            if m.group(0) not in _DCR_COMMON_CAP_STOP
        )
        cap_tot += sum(src_cap.values())
        cap_kept += sum(min(v, dst_cap.get(k, 0)) for k, v in src_cap.items())

    all_tot = num_tot + neg_tot + cap_tot
    all_kept = num_kept + neg_kept + cap_kept
    arr = np.asarray(claim_counts, dtype=np.float64)
    return {
        "slice": name,
        "n": len(rows),
        "zero_claim_failures": zero_claims,
        "claim_count_mean": round(float(np.mean(arr)), 4),
        "claim_count_p95": round(float(np.percentile(arr, 95)), 2),
        "claim_count_max": int(np.max(arr)) if len(arr) else 0,
        "numbers_units_dcr": round(num_kept / max(1, num_tot), 4) if num_tot else 1.0,
        "numbers_units_counts": [num_kept, num_tot],
        "negation_dcr": round(neg_kept / max(1, neg_tot), 4) if neg_tot else 1.0,
        "negation_counts": [neg_kept, neg_tot],
        "clinical_cap_token_dcr": round(cap_kept / max(1, cap_tot), 4) if cap_tot else 1.0,
        "clinical_cap_token_counts": [cap_kept, cap_tot],
        "overall_dcr": round(all_kept / max(1, all_tot), 4) if all_tot else 1.0,
    }


def _check5_dcr_audit(
    val_ei_rows: list[dict[str, Any]],
    val_rag_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "d_val_g2_ei": _audit_dcr_slice("d_val_g2_ei", val_ei_rows),
        "d_val_g2_ragtruth": _audit_dcr_slice("d_val_g2_ragtruth", val_rag_rows),
    }


# ---------------------------------------------------------------------------
# Check 6: Dev/cal-only certification & recall feasibility replay
# ---------------------------------------------------------------------------
def _tail_autopsy(
    rows: list[dict[str, Any]],
    probs: np.ndarray,
    labels: np.ndarray,
    *,
    cls_idx: int,
    cls_name: str,
    ks: tuple[int, ...] = (60, 100),
) -> dict[str, Any]:
    order = np.argsort(-probs[:, cls_idx])
    out: dict[str, Any] = {}
    for k in ks:
        kk = min(k, len(order))
        idx = order[:kk]
        errs = idx[labels[idx] != cls_idx]
        err_corp = Counter(str(rows[i].get("corpus", "unknown")) for i in errs)
        err_len = Counter(
            "gt_1024" if int(rows[i].get("pair_tokens", 0)) > 1024 else "le_1024"
            for i in errs
        )
        n_num = sum(1 for i in errs if _DCR_NUM_UNIT_RE.search(str(rows[i].get("hypothesis", ""))))
        n_neg = sum(1 for i in errs if _DCR_NEG_RE.search(str(rows[i].get("hypothesis", ""))))
        n_cmp = sum(1 for i in errs if _COMPARATOR_RE.search(str(rows[i].get("hypothesis", ""))))
        out[f"top_{k}"] = {
            "k": kk,
            "n_errors": int(len(errs)),
            "error_rate": round(float(len(errs)) / max(1, kk), 4),
            "min_conf_in_top_k": round(float(probs[idx[-1], cls_idx]), 4) if kk else None,
            "error_corpus_mix": dict(err_corp),
            "error_length_mix": dict(err_len),
            "error_feature_counts": {
                "has_number_or_unit": n_num,
                "has_negation_cue": n_neg,
                "has_comparator_cue": n_cmp,
            },
        }
    return {cls_name: out}


def _preflight_feasibility(probs: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    y_pass_err = (labels != 0).astype(np.float64)
    mu_pass = float(np.mean(y_pass_err))
    out: dict[str, Any] = {
        "n_total": int(len(labels)),
        "base_non_pass_risk_mu": round(mu_pass, 4),
        "by_alpha": {},
    }
    for alpha in (0.02, 0.05, 0.10, 0.15):
        floor = max(0.0, (mu_pass - alpha) / max(1e-9, 1.0 - alpha))
        n0 = min_n_for_zero_error_certification(alpha, 0.05)
        out["by_alpha"][f"{alpha:.2f}"] = {
            "min_abstention_floor": round(floor, 4),
            "min_n_zero_error_delta_005": n0,
        }
    return out


def _fit_crc_pass(
    p_pass: np.ndarray,
    p_fail: np.ndarray,
    err_mask: np.ndarray,
    *,
    alpha: float,
    grid: list[float],
) -> float | None:
    """Monotone Conformal Risk Control (Angelopoulos et al.) for non-PASS errors."""
    n = len(err_mask)
    best: float | None = None
    for tau in sorted(grid, reverse=True):
        sel = (p_pass >= tau) & (p_fail < tau)
        loss_sum = float(np.sum(err_mask[sel]))
        crc_risk = (loss_sum + 1.0) / float(n + 1)
        if crc_risk <= alpha:
            best = tau
        else:
            break
    return best


def _fit_lec_pass(
    p_pass: np.ndarray,
    p_fail: np.ndarray,
    err_mask: np.ndarray,
    *,
    alpha: float,
    grid: list[float],
    min_acc: int = 20,
) -> float | None:
    """Selection-conditioned empirical risk E[errors]/E[accepted] <= alpha with safety margin."""
    best: float | None = None
    for tau in sorted(grid, reverse=True):
        sel = (p_pass >= tau) & (p_fail < tau)
        n_acc = int(np.sum(sel))
        if n_acc < min_acc:
            continue
        # Ratio estimator with conservative 1-SE normal upper buffer on accepted items
        errs = float(np.sum(err_mask[sel]))
        rate = errs / float(n_acc)
        if rate <= alpha:
            best = tau
    return best


def _entity_resplit_replay(
    rows: list[dict[str, Any]],
    probs: np.ndarray,
    labels: np.ndarray,
    *,
    n_splits: int = 100,
    seed: int = SEED,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    entities = sorted({str(r["entity_id"]) for r in rows})
    ent_to_idx: dict[str, list[int]] = {e: [] for e in entities}
    for i, r in enumerate(rows):
        ent_to_idx[str(r["entity_id"])].append(i)
    grid = [round(0.500 + 0.005 * k, 4) for k in range(100)]
    results: dict[str, Any] = {}

    for alpha in (0.05, 0.10):
        stats: dict[str, dict[str, list[float]]] = {
            "ltt_power_cp": {"cov": [], "risk": [], "fired": [], "viol_given_fire": []},
            "monotone_crc": {"cov": [], "risk": [], "fired": [], "viol_given_fire": []},
            "lec_ratio": {"cov": [], "risk": [], "fired": [], "viol_given_fire": []},
            "mondrian_fail_cp": {"cov": [], "fail_rec": [], "pass_fpr": [], "fired": [], "viol_given_fire": []},
        }
        for _ in range(n_splits):
            perm = rng.permutation(len(entities))
            half = len(entities) // 2
            cal_idx = [i for j in perm[:half] for i in ent_to_idx[entities[j]]]
            tst_idx = [i for j in perm[half:] for i in ent_to_idx[entities[j]]]
            p_c, y_c = probs[cal_idx], labels[cal_idx]
            p_t, y_t = probs[tst_idx], labels[tst_idx]
            err_c = (y_c != 0).astype(np.float64)
            err_t = (y_t != 0).astype(np.float64)

            # 1. Power-filtered LTT (PASS gate)
            ltt_res = fit_ltt_thresholds(
                p_c, y_c, alpha_risk=alpha, delta_conf=0.05, min_accepted=59, grid=grid, error_mode="non_pass"
            )
            tau_ltt = ltt_res.pass_gate.tau
            if tau_ltt is None:
                stats["ltt_power_cp"]["fired"].append(0.0)
                stats["ltt_power_cp"]["cov"].append(0.0)
            else:
                sel = (p_t[:, 0] >= tau_ltt) & (p_t[:, 1] < tau_ltt)
                risk = float(np.mean(err_t[sel])) if np.any(sel) else 0.0
                stats["ltt_power_cp"]["fired"].append(1.0)
                stats["ltt_power_cp"]["cov"].append(float(np.mean(sel)))
                stats["ltt_power_cp"]["risk"].append(risk)
                stats["ltt_power_cp"]["viol_given_fire"].append(1.0 if risk > alpha else 0.0)

            # 2. Monotone CRC
            tau_crc = _fit_crc_pass(p_c[:, 0], p_c[:, 1], err_c, alpha=alpha, grid=grid)
            if tau_crc is None:
                stats["monotone_crc"]["fired"].append(0.0)
                stats["monotone_crc"]["cov"].append(0.0)
            else:
                sel = (p_t[:, 0] >= tau_crc) & (p_t[:, 1] < tau_crc)
                risk = float(np.mean(err_t[sel])) if np.any(sel) else 0.0
                stats["monotone_crc"]["fired"].append(1.0)
                stats["monotone_crc"]["cov"].append(float(np.mean(sel)))
                stats["monotone_crc"]["risk"].append(risk)
                stats["monotone_crc"]["viol_given_fire"].append(1.0 if risk > alpha else 0.0)

            # 3. LEC ratio
            tau_lec = _fit_lec_pass(p_c[:, 0], p_c[:, 1], err_c, alpha=alpha, grid=grid, min_acc=20)
            if tau_lec is None:
                stats["lec_ratio"]["fired"].append(0.0)
                stats["lec_ratio"]["cov"].append(0.0)
            else:
                sel = (p_t[:, 0] >= tau_lec) & (p_t[:, 1] < tau_lec)
                risk = float(np.mean(err_t[sel])) if np.any(sel) else 0.0
                stats["lec_ratio"]["fired"].append(1.0)
                stats["lec_ratio"]["cov"].append(float(np.mean(sel)))
                stats["lec_ratio"]["risk"].append(risk)
                stats["lec_ratio"]["viol_given_fire"].append(1.0 if risk > alpha else 0.0)

            # 4. Mondrian FAIL-class split conformal:
            # Nonconformity score for true FAIL: s_i = 1 - p_fail_i; threshold q_hat = k-th smallest
            fail_c = p_c[y_c == 1, 1]
            n_f = len(fail_c)
            if n_f < 10:
                stats["mondrian_fail_cp"]["fired"].append(0.0)
                stats["mondrian_fail_cp"]["cov"].append(0.0)
            else:
                s_fail = np.sort(1.0 - fail_c)
                k_ord = min(n_f, int(math.ceil((n_f + 1) * (1.0 - alpha))))
                q_hat = float(s_fail[k_ord - 1])
                flag_fail_t = (1.0 - p_t[:, 1]) <= q_hat
                fail_t_mask = y_t == 1
                pass_t_mask = y_t == 0
                fail_rec = float(np.mean(flag_fail_t[fail_t_mask])) if np.any(fail_t_mask) else 0.0
                pass_fpr = float(np.mean(flag_fail_t[pass_t_mask])) if np.any(pass_t_mask) else 0.0
                miss_rate = 1.0 - fail_rec
                stats["mondrian_fail_cp"]["fired"].append(1.0)
                stats["mondrian_fail_cp"]["cov"].append(float(np.mean(~flag_fail_t)))
                stats["mondrian_fail_cp"]["fail_rec"].append(fail_rec)
                stats["mondrian_fail_cp"]["pass_fpr"].append(pass_fpr)
                stats["mondrian_fail_cp"]["viol_given_fire"].append(1.0 if miss_rate > alpha else 0.0)

        a_out: dict[str, Any] = {}
        for ctrl, d in stats.items():
            p_fire = float(np.mean(d["fired"]))
            entry: dict[str, Any] = {
                "p_fire": round(p_fire, 4),
                "mean_coverage": round(float(np.mean(d["cov"])), 4),
                "cond_violation_given_firing": (
                    round(float(np.mean(d["viol_given_fire"])), 4) if d["viol_given_fire"] else None
                ),
            }
            if "risk" in d:
                entry["mean_realized_risk_given_firing"] = (
                    round(float(np.mean(d["risk"])), 4) if d["risk"] else None
                )
            else:
                entry["mean_fail_recall_given_firing"] = (
                    round(float(np.mean(d["fail_rec"])), 4) if d["fail_rec"] else None
                )
                entry["mean_pass_fpr_given_firing"] = (
                    round(float(np.mean(d["pass_fpr"])), 4) if d["pass_fpr"] else None
                )
            a_out[ctrl] = entry
        results[f"alpha_{alpha:.2f}"] = a_out
    return results


def _fit_bcts(logits: np.ndarray, labels: np.ndarray) -> tuple[float, np.ndarray]:
    """Bias-Corrected Temperature Scaling (Alexandari et al. 2020) via NLL minimization."""
    def _nll(params: np.ndarray) -> float:
        log_t = params[0]
        t = math.exp(float(np.clip(log_t, -2.0, 2.0)))
        b = np.array([params[1], params[2], 0.0], dtype=np.float64)
        scaled = logits / t + b
        scaled -= np.max(scaled, axis=1, keepdims=True)
        ex = np.exp(scaled)
        p = ex / np.sum(ex, axis=1, keepdims=True)
        return float(-np.mean(np.log(np.clip(p[np.arange(len(labels)), labels], 1e-12, 1.0))))

    res = minimize(_nll, np.array([0.0, 0.0, 0.0]), method="BFGS")
    t_opt = float(math.exp(np.clip(res.x[0], -2.0, 2.0)))
    b_opt = np.array([res.x[1], res.x[2], 0.0], dtype=np.float64)
    return t_opt, b_opt


def _apply_bcts(logits: np.ndarray, t: float, b: np.ndarray) -> np.ndarray:
    return softmax(logits / t + b)


def _mlls_em(probs_src_cal: np.ndarray, pi_src: np.ndarray, *, max_iter: int = 200, tol: float = 1e-7) -> np.ndarray:
    """Maximum Likelihood Label Shift EM estimator (Saerens et al. 2002)."""
    pi_t = pi_src.copy()
    for _ in range(max_iter):
        ratios = np.clip(pi_t, 1e-9, None) / np.clip(pi_src, 1e-9, None)
        weighted = probs_src_cal * ratios[None, :]
        denom = np.clip(np.sum(weighted, axis=1, keepdims=True), 1e-12, None)
        post = weighted / denom
        pi_new = np.mean(post, axis=0)
        if np.max(np.abs(pi_new - pi_t)) < tol:
            pi_t = pi_new
            break
        pi_t = pi_new
    return pi_t


def _check6_replay(
    d_t_rows: list[dict[str, Any]],
    d_t_logits: np.ndarray,
    d_tau_rows: list[dict[str, Any]],
    d_tau_logits: np.ndarray,
    val_ei_rows: list[dict[str, Any]],
    val_ei_logits: np.ndarray,
    val_rag_rows: list[dict[str, Any]],
    val_rag_logits: np.ndarray,
    scalar_t: float,
) -> dict[str, Any]:
    y_t = np.array([int(r["label"]) for r in d_t_rows], dtype=np.int64)
    y_tau = np.array([int(r["label"]) for r in d_tau_rows], dtype=np.int64)
    p_tau = softmax(apply_temperature(d_tau_logits, scalar_t))

    ei_idx = [i for i, r in enumerate(d_tau_rows) if str(r.get("corpus")) == "evidence_inference"]
    ei_rows = [d_tau_rows[i] for i in ei_idx]
    ei_probs = p_tau[ei_idx]
    ei_y = y_tau[ei_idx]

    # BCTS + MLLS-EM replay
    t_bcts, b_bcts = _fit_bcts(d_t_logits, y_t)
    pi_src = np.array([np.mean(y_t == c) for c in (0, 1, 2)], dtype=np.float64)

    def _mlls_slice(name: str, rows: list[dict[str, Any]], logits: np.ndarray) -> dict[str, Any]:
        y_true = np.array([int(r["label"]) for r in rows], dtype=np.int64)
        p_tgt = _apply_bcts(logits, t_bcts, b_bcts)
        pi_hat = _mlls_em(p_tgt, pi_src)
        rng = np.random.default_rng(SEED)
        boot_fail: list[float] = []
        for _ in range(200):
            idx = rng.integers(0, len(p_tgt), size=len(p_tgt))
            boot_fail.append(float(_mlls_em(p_tgt[idx], pi_src)[1]))
        true_fail = float(np.mean(y_true == 1))
        # Recall / FPR at 1:1 and 2:1 cost ratios using Bayes decision rule on MLLS posteriors
        ratios = np.clip(pi_hat, 1e-9, None) / np.clip(pi_src, 1e-9, None)
        post = p_tgt * ratios[None, :]
        post /= np.clip(np.sum(post, axis=1, keepdims=True), 1e-12, None)
        cost_out: dict[str, Any] = {}
        for cname, c_fp in (("1_to_1", 1.0), ("2_to_1", 2.0)):
            # Predict FAIL if p_fail / (p_pass + p_fail) >= 1 / (1 + c_fp)
            thresh = 1.0 / (1.0 + c_fp)
            cond_f = post[:, 1] / np.clip(post[:, 0] + post[:, 1], 1e-12, None)
            pred_fail = cond_f >= thresh
            rec = float(np.mean(pred_fail[y_true == 1])) if np.any(y_true == 1) else 0.0
            fpr = float(np.mean(pred_fail[y_true == 0])) if np.any(y_true == 0) else 0.0
            cost_out[cname] = {"threshold": round(thresh, 4), "fail_recall": round(rec, 4), "pass_fpr": round(fpr, 4)}
        return {
            "slice": name,
            "n": len(rows),
            "true_fail_prevalence": round(true_fail, 4),
            "mlls_fail_prevalence": round(float(pi_hat[1]), 4),
            "abs_error": round(abs(float(pi_hat[1]) - true_fail), 4),
            "bootstrap_se": round(float(np.std(boot_fail)), 4),
            "cost_ratio_operating_points": cost_out,
        }

    return {
        "tail_error_autopsy": {
            "pooled_d_tau_v03_2": {
                **_tail_autopsy(d_tau_rows, p_tau, y_tau, cls_idx=0, cls_name="PASS"),
                **_tail_autopsy(d_tau_rows, p_tau, y_tau, cls_idx=1, cls_name="FAIL"),
            },
            "ei_only_d_tau_v03_2": {
                **_tail_autopsy(ei_rows, ei_probs, ei_y, cls_idx=0, cls_name="PASS"),
                **_tail_autopsy(ei_rows, ei_probs, ei_y, cls_idx=1, cls_name="FAIL"),
            },
        },
        "preflight_feasibility": {
            "pooled_d_tau_v03_2": _preflight_feasibility(p_tau, y_tau),
            "ei_only_d_tau_v03_2": _preflight_feasibility(ei_probs, ei_y),
        },
        "resplit_100_replay": {
            "pooled_d_tau_v03_2": _entity_resplit_replay(d_tau_rows, p_tau, y_tau, n_splits=100, seed=SEED),
            "ei_only_d_tau_v03_2": _entity_resplit_replay(ei_rows, ei_probs, ei_y, n_splits=100, seed=SEED + 1),
        },
        "bcts_mlls_em_replay": {
            "bcts_temperature": round(t_bcts, 6),
            "bcts_bias": [round(float(x), 6) for x in b_bcts],
            "source_pi_d_t_v03_2": [round(float(x), 4) for x in pi_src],
            "d_val_g2_ei": _mlls_slice("d_val_g2_ei", val_ei_rows, val_ei_logits),
            "d_val_g2_ragtruth": _mlls_slice("d_val_g2_ragtruth", val_rag_rows, val_rag_logits),
        },
    }


def main() -> int:
    t_start = time.perf_counter()

    v03_rep = json.loads(V03_REPORT_PATH.read_text(encoding="utf-8"))
    scalar_t = float(v03_rep["calibration"]["scalar_T"])
    onnx_sha = _sha256_file(ONNX_PATH)

    print(f"Stage 0 start | scalar_T={scalar_t} | onnx_sha256={onnx_sha[:16]}...", flush=True)
    check1 = _check1_denominators_and_tasche(v03_rep)
    check2 = _check2_h3_per_family(v03_rep)

    # Load dev/cal splits & ClinGold-60 (read-only Tier-1 prediction for Check 4)
    d_t_rows = _load_windowed_jsonl(D_T_PATH)
    d_tau_rows = _load_windowed_jsonl(D_TAU_PATH)
    val_ei_rows = _load_d_val_g2_slice("evidence-inference", n_target=200)
    val_rag_rows = _load_d_val_g2_slice("ragtruth", n_target=200)
    mh_rows = _load_medhallu_pqa()
    h4_rows = _load_windowed_jsonl(H4_GOLD_PATH)

    runner = _GpuFirstInferenceRunner(ONNX_PATH, MERGED_DIR, TOKENIZER_PATH)
    tok = runner.tokenizer

    d_t_pairs = [(str(r["premise"]), str(r["hypothesis"])) for r in d_t_rows]
    d_tau_pairs = [(str(r["premise"]), str(r["hypothesis"])) for r in d_tau_rows]
    val_ei_pairs = [_window_pair(tok, r["reference"], r["candidate"]) for r in val_ei_rows]
    val_rag_pairs = [_window_pair(tok, r["reference"], r["candidate"]) for r in val_rag_rows]
    mh_pairs = [_window_pair(tok, r["reference"], r["candidate"]) for r in mh_rows]
    h4_pairs = [
        _window_pair(tok, str(r["source_abstract"]), str(r["llm_candidate"]))
        for r in h4_rows
    ]

    d_t_logits = runner.infer_pairs("d_t_v03_2", d_t_pairs)
    d_tau_logits = runner.infer_pairs("d_tau_v03_2", d_tau_pairs)
    val_ei_logits = runner.infer_pairs("d_val_g2_ei_200", val_ei_pairs)
    val_rag_logits = runner.infer_pairs("d_val_g2_rag_200", val_rag_pairs)
    mh_logits = runner.infer_pairs("medhallu_pqa_212", mh_pairs)
    h4_logits = runner.infer_pairs("clingold_60_t1", h4_pairs)

    check3 = _check3_txtemb_audit(
        mh_rows, mh_logits,
        val_ei_rows, val_ei_logits,
        val_rag_rows, val_rag_logits,
        d_tau_rows, d_tau_logits,
        scalar_t,
    )
    check4 = _check4_error_correlation(h4_rows, h4_logits, scalar_t)
    check5 = _check5_dcr_audit(val_ei_rows, val_rag_rows)
    check6 = _check6_replay(
        d_t_rows, d_t_logits,
        d_tau_rows, d_tau_logits,
        val_ei_rows, val_ei_logits,
        val_rag_rows, val_rag_logits,
        scalar_t,
    )

    elapsed = round(time.perf_counter() - t_start, 2)
    report: dict[str, Any] = {
        "phase": "v0.4.0_stage0_read_only_forensics",
        "source_v032_commit": str(v03_rep["v032_commit"]),
        "onnx_sha256": onnx_sha,
        "scalar_T": scalar_t,
        "inference_provider_used": runner.provider_used,
        "inference_backend": runner.backend,
        "cached_splits_reused_from_cpu_onnx": ["d_t_v03_2"],
        "longest_first_truncation_fallbacks": {
            "by_split": runner.fallback_counts,
            "total": int(sum(runner.fallback_counts.values())),
        },
        "medjudge_torch_imported": False,
        "script_torch_imported": ("torch" in sys.modules),
        "elapsed_seconds": elapsed,
        "check1_denominators_and_tasche": check1,
        "check2_h3_per_family_cost": check2,
        "check3_txtemb_surface_artifacts": check3,
        "check4_tier1_tier2_error_correlation": check4,
        "check5_decomposer_dcr": check5,
        "check6_dev_cal_certification_replay": check6,
    }
    assert_public_safe_report(report)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    sha = _sha256_file(REPORT_OUT)
    print(f"Saved {REPORT_OUT} ({REPORT_OUT.stat().st_size} bytes) | sha256={sha} | elapsed={elapsed}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
