"""Phase 6 (MedJudge-S1 v0.5.0 dev): GPU-enforced long-doc retrieval duel & 2048-tok probe.

Strict Guardrails:
  - ZERO confirmatory peeking (alpha_spent = 0.000): never reads g2_tier_a_confirmatory_test.jsonl,
    data/gold/h4_provisional_gold_v02.jsonl, or artifacts/v03_confirmatory/*.
  - GPU-enforced for ALL uncached neural forward passes (RTX 3050 cuda:0, bf16,
    bs=16 for 512-tok, bs=4 for 2048-tok diagnostic, peak VRAM <= 2.4 GB).
  - Keep medjudge/ 100% zero-torch; torch imported strictly in this script.
  - Caches saved under gitignored artifacts/v05_dev/_cache/.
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
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import norm, rankdata
from sklearn.metrics import f1_score
from transformers import AutoModelForSequenceClassification

from medjudge.audit.manifest import assert_public_safe_report
from medjudge.calibration.certify_v04 import apply_3way_policy, fit_pac_mondrian_fail
from medjudge.tier1.calibration import apply_temperature, softmax
from medjudge.tier1.runtime import HFTokenizerAdapter
from medjudge.windowing.bm25l_pico import (
    BM25LWindowResult,
    compile_pico_query,
    retrieve_bm25l_pass2,
    retrieve_bm25l_window,
    should_trigger_pass2,
)
from medjudge.windowing.decomposer import decompose_clinical_claims
from medjudge.windowing.retriever import retrieve_evidence_window

MERGED_DIR = Path("artifacts/v03_models/v032_best_merged_fp32")
TOKENIZER_PATH = MERGED_DIR / "tokenizer.json"
V032_BUNDLE_PATH = Path("artifacts/v03_dev/v03_2_calibration_bundle.json")
CACHE_DIR = Path("artifacts/v05_dev/_cache")
PREP_CACHE_DIR = Path("artifacts/v04_prep/_cache")
REPORT_OUT = Path("artifacts/v05_dev/v05_longdoc_ablation_report.json")

D_TAU_PATH = Path("data/v03_train/d_tau_v03_2.jsonl")
D_VAL_G2_PATH = Path("data/processed_g2_tier_a/d_val_g2.jsonl")
D_VAL_SWAPS_PATH = Path("data/v03_dev/d_val_g2_ei_swaps.jsonl")
FULL_G2_SOURCES = (
    Path("data/processed_g2_tier_a/d_train_g2.jsonl"),
    Path("data/processed_g2_tier_a/d_t_g2.jsonl"),
    Path("data/processed_g2_tier_a/d_tau_g2.jsonl"),
)

MAX_LEN = 512
DIAG_MAX_LEN = 2048
TOP_K_BASE = 6
SEED = 20260501
LABEL_INT = {"PASS": 0, "FAIL": 1, "UNKNOWN": 2}

_G2_TEXT_RE = re.compile(
    r"\[REFERENCE_CONTEXT\]\s*Knowledge:\s*(.*?)\n\n\[CANDIDATE_RESPONSE\]\n(.*)\Z",
    flags=re.DOTALL,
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
    np_, nn = int(np.sum(pos)), int(np.sum(neg))
    if np_ == 0 or nn == 0:
        return float("nan")
    ranks = rankdata(y_score, method="average")
    return float((np.sum(ranks[pos]) - np_ * (np_ + 1) / 2.0) / float(np_ * nn))


def _paired_delong_p(y_true: np.ndarray, s_a: np.ndarray, s_b: np.ndarray) -> float:
    """Fast paired DeLong z-test for correlated AUROCs (Sun & Xu 2014)."""
    pos = np.where(y_true == 1)[0]
    neg = np.where(y_true == 0)[0]
    m, n = len(pos), len(neg)
    if m < 2 or n < 2:
        return 1.0

    def _placements(s: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        sp, sn = s[pos], s[neg]
        # Vectorized pairwise comparisons (m x n)
        diff = sp[:, None] - sn[None, :]
        mat = (diff > 0).astype(np.float64) + 0.5 * (diff == 0).astype(np.float64)
        v10 = np.mean(mat, axis=1)
        v01 = np.mean(mat, axis=0)
        return float(np.mean(v10)), v10, v01

    au_a, v10_a, v01_a = _placements(s_a)
    au_b, v10_b, v01_b = _placements(s_b)
    s10 = np.cov(np.vstack([v10_a, v10_b]))
    s01 = np.cov(np.vstack([v01_a, v01_b]))
    var_diff = (s10[0, 0] + s10[1, 1] - 2.0 * s10[0, 1]) / m + (
        s01[0, 0] + s01[1, 1] - 2.0 * s01[0, 1]
    ) / n
    if var_diff <= 1e-12:
        return 1.0
    z = (au_b - au_a) / math.sqrt(var_diff)
    return float(2.0 * (1.0 - norm.cdf(abs(z))))


def _entity_cluster_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    entities: list[str],
    *,
    n_boot: int = 1000,
    seed: int = SEED,
) -> dict[str, Any]:
    pt = _binary_auroc(y_true, y_score)
    uniq = sorted(set(entities))
    e_map: dict[str, list[int]] = {e: [] for e in uniq}
    for i, e in enumerate(entities):
        e_map[e].append(i)
    rng = np.random.default_rng(seed)
    vals: list[float] = []
    for _ in range(n_boot):
        draw = rng.integers(0, len(uniq), size=len(uniq))
        idx = [i for j in draw for i in e_map[uniq[j]]]
        yb = y_true[idx]
        if yb.min() == yb.max():
            continue
        vals.append(_binary_auroc(yb, y_score[idx]))
    if not vals:
        return {"point": round(pt, 4), "ci95_low": None, "ci95_high": None}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "point": round(float(pt), 4),
        "ci95_low": round(float(np.percentile(arr, 2.5)), 4),
        "ci95_high": round(float(np.percentile(arr, 97.5)), 4),
    }


def _encode_pair_safe(tok: HFTokenizerAdapter, premise: str, hypothesis: str, max_len: int) -> Any:
    raw = tok._tok  # noqa: SLF001
    raw.no_padding()
    try:
        raw.enable_truncation(max_length=max_len, strategy="only_first")
        return raw.encode(premise, hypothesis)
    except Exception:  # noqa: BLE001
        raw.enable_truncation(max_length=max_len, strategy="longest_first")
        return raw.encode(premise, hypothesis)


class _GpuRunner:
    def __init__(self, merged_dir: Path, tok_path: Path) -> None:
        assert torch.cuda.is_available(), "Phase 6 requires CUDA GPU (no silent CPU fallback)!"
        torch.set_num_threads(4)
        self.device_name = torch.cuda.get_device_name(0)
        self.tokenizer = HFTokenizerAdapter(tok_path)
        self.merged_dir = merged_dir
        self.model: Any = None
        torch.cuda.reset_peak_memory_stats(0)

    def _ensure_model(self) -> None:
        if self.model is None:
            self.model = AutoModelForSequenceClassification.from_pretrained(
                str(self.merged_dir),
                num_labels=3,
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
            ).to("cuda:0")
            self.model.eval()
            print(f"[GPU] Loaded {self.merged_dir} on cuda:0 ({self.device_name}, bf16)", flush=True)

    def infer_pairs(
        self,
        cache_name: str,
        pairs: list[tuple[str, str]],
        *,
        max_len: int = MAX_LEN,
        batch_size: int = 16,
        reuse_prep: bool = False,
    ) -> np.ndarray:
        if reuse_prep:
            pp = PREP_CACHE_DIR / f"{cache_name}_logits.npz"
            if pp.exists():
                arr = np.load(pp)["logits"]
                if arr.shape == (len(pairs), 3):
                    print(f"[prep cache hit] {cache_name}: shape={arr.shape}", flush=True)
                    return arr.astype(np.float64)

        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cp = CACHE_DIR / f"{cache_name}_logits.npz"
        if cp.exists():
            arr = np.load(cp)["logits"]
            if arr.shape == (len(pairs), 3):
                print(f"[v05 cache hit] {cache_name}: shape={arr.shape}", flush=True)
                return arr.astype(np.float64)

        self._ensure_model()
        n = len(pairs)
        if n == 0:
            return np.zeros((0, 3), dtype=np.float64)

        encs = [_encode_pair_safe(self.tokenizer, p, h, max_len) for p, h in pairs]
        order = sorted(range(n), key=lambda idx: len(encs[idx].ids))
        pad_id = int(self.tokenizer.pad_token_id)
        out = np.zeros((n, 3), dtype=np.float64)

        t0 = time.perf_counter()
        print(f"[GPU] {cache_name}: inferring {n} pairs (bs={batch_size}, max_len={max_len})...", flush=True)
        for i in range(0, n, batch_size):
            b_idx = order[i : i + batch_size]
            max_seq = max(len(encs[j].ids) for j in b_idx)
            ids = np.full((len(b_idx), max_seq), pad_id, dtype=np.int64)
            mask = np.zeros((len(b_idx), max_seq), dtype=np.int64)
            for ri, j in enumerate(b_idx):
                sl = len(encs[j].ids)
                ids[ri, :sl] = encs[j].ids
                mask[ri, :sl] = encs[j].attention_mask
            t_ids = torch.from_numpy(ids).to("cuda:0")
            t_mask = torch.from_numpy(mask).to("cuda:0")
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = self.model(input_ids=t_ids, attention_mask=t_mask).logits.float().cpu().numpy()
            for ri, j in enumerate(b_idx):
                out[j] = logits[ri]
        dt = time.perf_counter() - t0
        print(f"  {cache_name}: done {n} in {dt:.1f}s ({n / max(dt, 1e-6):.1f}/s)", flush=True)
        np.savez_compressed(cp, logits=out.astype(np.float32))
        return out

    def peak_vram_gb(self) -> float:
        return round(float(torch.cuda.max_memory_allocated(0) / 1e9), 4)


def _parse_g2_text(text: str) -> tuple[str, str]:
    m = _G2_TEXT_RE.search(text)
    if not m:
        return "", text.strip()
    return m.group(1).strip(), m.group(2).strip()


def _load_full_ei_map() -> dict[str, tuple[str, str]]:
    out: dict[str, tuple[str, str]] = {}
    for p in FULL_G2_SOURCES:
        if not p.exists():
            continue
        for line in p.open("r", encoding="utf-8"):
            if not line.strip():
                continue
            o = json.loads(line)
            if o.get("dataset_name") == "evidence-inference":
                out[str(o["record_id"])] = _parse_g2_text(str(o.get("text", "")))
    return out


def _load_d_val_g2_slice(dataset_name: str, n_target: int = 200) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in D_VAL_G2_PATH.open("r", encoding="utf-8"):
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
    rng = np.random.default_rng(20260401)
    by_lbl: dict[int, list[dict[str, Any]]] = {0: [], 1: [], 2: []}
    for r in rows:
        by_lbl[r["label"]].append(r)
    total = len(rows)
    quotas = {lbl: int(round(n_target * len(by_lbl[lbl]) / total)) for lbl in (0, 1, 2)}
    diff = n_target - sum(quotas.values())
    if diff != 0:
        largest = max((0, 1, 2), key=lambda k: len(by_lbl[k]))
        quotas[largest] += diff
    selected: list[dict[str, Any]] = []
    for lbl in (0, 1, 2):
        grp = by_lbl[lbl]
        idx = rng.choice(len(grp), size=min(quotas[lbl], len(grp)), replace=False)
        for j in sorted(idx.tolist()):
            selected.append(grp[j])
    return selected


def _window_a0(tok: HFTokenizerAdapter, ref: str, cand: str) -> str:
    if not ref.strip():
        return ""
    claims = decompose_clinical_claims(cand, max_claims=6)
    query = claims[0].text if claims else cand
    return retrieve_evidence_window(
        ref, query, tok, top_k=TOP_K_BASE, max_pair_tokens=MAX_LEN, passthrough_if_fits=True
    ).window_text


def _coverage_stats(win_texts: list[str], claims: list[str], mask: np.ndarray) -> dict[str, float]:
    suffs: list[float] = []
    dual_hits: list[float] = []
    for i, m in enumerate(mask):
        if not m:
            continue
        pico = compile_pico_query(claims[i])
        slots = sorted(set(pico.entities) | set(pico.numbers_outcomes) | set(pico.intervention_terms) | set(pico.comparator_terms))
        wl = win_texts[i].lower()
        if slots:
            suffs.append(sum(1 for s in slots if s in wl) / float(len(slots)))
        if pico.intervention_terms and pico.comparator_terms:
            has_i = any(t in wl for t in pico.intervention_terms)
            has_c = any(t in wl for t in pico.comparator_terms)
            dual_hits.append(1.0 if (has_i and has_c) else 0.0)
    return {
        "n": int(np.sum(mask)),
        "mean_slot_sufficiency": round(float(np.mean(suffs)), 4) if suffs else 1.0,
        "dual_arm_coverage": round(float(np.mean(dual_hits)), 4) if dual_hits else 1.0,
        "n_dual_arm_applicable": len(dual_hits),
    }


def _eval_arm_slice(
    probs: np.ndarray,
    labels: np.ndarray,
    entities: list[str],
    mask: np.ndarray,
    base_scores_bin: np.ndarray | None = None,
) -> dict[str, Any]:
    p = probs[mask]
    y = labels[mask]
    ents = [entities[i] for i in range(len(entities)) if mask[i]]
    bm = (y == 0) | (y == 1)
    y_bin = (y[bm] == 1).astype(np.int64)
    sc = p[bm, 1] / np.clip(p[bm, 0] + p[bm, 1], 1e-12, None)
    e_bin = [ents[i] for i in range(len(ents)) if bm[i]]
    au_ci = _entity_cluster_ci(y_bin, sc, e_bin, n_boot=1000, seed=SEED)
    preds = np.argmax(p, axis=1)
    mf1 = float(f1_score(y, preds, labels=[0, 1, 2], average="macro", zero_division=0))
    fail_rec = float(np.mean(preds[y == 1] == 1)) if np.any(y == 1) else 0.0
    out: dict[str, Any] = {
        "n": int(len(y)),
        "auroc": au_ci,
        "macro_f1": round(mf1, 4),
        "fail_recall_argmax": round(fail_rec, 4),
    }
    if base_scores_bin is not None:
        base_au = _binary_auroc(y_bin, base_scores_bin)
        out["delta_vs_a0"] = round(float(au_ci["point"]) - base_au, 4)
        out["delong_p_vs_a0"] = round(_paired_delong_p(y_bin, base_scores_bin, sc), 6)
    return out


def _resplit_mondrian(
    rows: list[dict[str, Any]],
    probs: np.ndarray,
    labels: np.ndarray,
    *,
    n_splits: int = 100,
    seed: int = SEED,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    ents = sorted({str(r["entity_id"]) for r in rows})
    e_map: dict[str, list[int]] = {e: [] for e in ents}
    for i, r in enumerate(rows):
        e_map[str(r["entity_id"])].append(i)
    covs: list[float] = []
    viols: list[float] = []
    fired = 0
    for _ in range(n_splits):
        perm = rng.permutation(len(ents))
        half = len(ents) // 2
        c_idx = [i for j in perm[:half] for i in e_map[ents[j]]]
        t_idx = [i for j in perm[half:] for i in e_map[ents[j]]]
        pol = fit_pac_mondrian_fail(probs[c_idx], labels[c_idx], stratum="ei", alpha=0.10, delta=0.05)
        verdicts, _ = apply_3way_policy(probs[t_idx], tau_pass=pol.tau_pass)
        ap = np.array([v == "AUTO_PASS" for v in verdicts], dtype=bool)
        covs.append(float(np.mean(ap)))
        if pol.tau_pass is not None:
            fired += 1
            fm = labels[t_idx] == 1
            fnr = float(np.mean(ap[fm])) if np.any(fm) else 0.0
            viols.append(1.0 if fnr > 0.10 else 0.0)
    return {
        "p_fire": round(fired / float(n_splits), 4),
        "mean_auto_pass_cov": round(float(np.mean(covs)), 4),
        "cond_violation_given_firing": round(float(np.mean(viols)), 4) if viols else None,
    }


def main() -> int:
    t0 = time.perf_counter()
    bundle = json.loads(V032_BUNDLE_PATH.read_text(encoding="utf-8"))
    scalar_t = float(bundle["scalar_T"])
    runner = _GpuRunner(MERGED_DIR, TOKENIZER_PATH)
    tok = runner.tokenizer

    # Load full untruncated d_tau_v03_2 EI (n=813) joined from non-confirmatory Tier A splits
    full_ei_map = _load_full_ei_map()
    tau_ei_rows: list[dict[str, Any]] = []
    for line in D_TAU_PATH.open("r", encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        if str(r.get("corpus")) != "evidence_inference":
            continue
        rid = str(r["record_id"])
        assert rid in full_ei_map, f"Missing full text for d_tau_v03_2 record_id={rid}"
        ref_full, cand_full = full_ei_map[rid]
        tau_ei_rows.append(
            {
                "record_id": rid,
                "entity_id": str(r["entity_id"]),
                "reference": ref_full,
                "candidate": cand_full,
                "label": int(r["label"]),
            }
        )

    val_ei_rows = _load_d_val_g2_slice("evidence-inference", n_target=200)
    val_rag_rows = _load_d_val_g2_slice("ragtruth", n_target=200)
    swaps_raw = [json.loads(line) for line in D_VAL_SWAPS_PATH.open("r", encoding="utf-8") if line.strip()]

    # Compute exact untruncated document token lengths for stratification
    tau_doc_toks = np.array([tok.count_tokens(r["reference"], r["candidate"]) for r in tau_ei_rows], dtype=np.int64)
    val_doc_toks = np.array([tok.count_tokens(r["reference"], r["candidate"]) for r in val_ei_rows], dtype=np.int64)
    tau_gt1024 = tau_doc_toks > 1024
    val_gt1024 = val_doc_toks > 1024
    tau_y = np.array([r["label"] for r in tau_ei_rows], dtype=np.int64)
    tau_ents = [r["entity_id"] for r in tau_ei_rows]
    val_y = np.array([r["label"] for r in val_ei_rows], dtype=np.int64)
    val_ents = [r["entity_id"] for r in val_ei_rows]

    print(
        f"Loaded d_tau EI n={len(tau_ei_rows)} (<=1024:{int((~tau_gt1024).sum())}, >1024:{int(tau_gt1024.sum())}) | "
        f"d_val EI n={len(val_ei_rows)} (<=1024:{int((~val_gt1024).sum())}, >1024:{int(val_gt1024.sum())})",
        flush=True,
    )

    # --- Build windows for A0, A1, A2 on d_tau EI ---
    tau_a0_wins = [_window_a0(tok, r["reference"], r["candidate"]) for r in tau_ei_rows]
    tau_a1_res: list[BM25LWindowResult] = [
        retrieve_bm25l_window(r["reference"], r["candidate"], tok, mode="bm25l_natural", max_pair_tokens=MAX_LEN)
        for r in tau_ei_rows
    ]
    tau_a2_res: list[BM25LWindowResult] = [
        retrieve_bm25l_window(r["reference"], r["candidate"], tok, mode="bm25l_recite", max_pair_tokens=MAX_LEN)
        for r in tau_ei_rows
    ]

    lg_tau_a0 = runner.infer_pairs("tau_ei_a0", list(zip(tau_a0_wins, [r["candidate"] for r in tau_ei_rows], strict=True)))
    lg_tau_a1 = runner.infer_pairs("tau_ei_a1", list(zip([x.window_text for x in tau_a1_res], [r["candidate"] for r in tau_ei_rows], strict=True)))
    lg_tau_a2 = runner.infer_pairs("tau_ei_a2", list(zip([x.window_text for x in tau_a2_res], [r["candidate"] for r in tau_ei_rows], strict=True)))

    p_tau_a0 = softmax(apply_temperature(lg_tau_a0, scalar_t))
    p_tau_a1 = softmax(apply_temperature(lg_tau_a1, scalar_t))
    p_tau_a2 = softmax(apply_temperature(lg_tau_a2, scalar_t))

    # Pick better base between A1 and A2 on >1024 EI AUROC for A3 Pass-2
    bm_gt = tau_gt1024 & ((tau_y == 0) | (tau_y == 1))
    yb_gt = (tau_y[bm_gt] == 1).astype(np.int64)
    au_a1_gt = _binary_auroc(yb_gt, p_tau_a1[bm_gt, 1] / np.clip(p_tau_a1[bm_gt, 0] + p_tau_a1[bm_gt, 1], 1e-12, None))
    au_a2_gt = _binary_auroc(yb_gt, p_tau_a2[bm_gt, 1] / np.clip(p_tau_a2[bm_gt, 0] + p_tau_a2[bm_gt, 1], 1e-12, None))
    best_base_name = "bm25l_natural" if au_a1_gt >= au_a2_gt else "bm25l_recite"
    best_base_nat = best_base_name == "bm25l_natural"
    tau_base_res = tau_a1_res if best_base_nat else tau_a2_res
    lg_tau_base = lg_tau_a1 if best_base_nat else lg_tau_a2
    p_tau_base = p_tau_a1 if best_base_nat else p_tau_a2

    # --- Strictly Budgeted Pass-2 (A3, capped <= 25%) ---
    # Select candidates with doc_tokens > 512 AND (low slot_sufficiency OR tight uncertainty [0.35, 0.65])
    # Rank by lowest slot_sufficiency first so we respect the 25% compute budget deterministically.
    p2_candidates: list[tuple[float, int]] = []
    for i, res in enumerate(tau_base_res):
        if should_trigger_pass2(res, p_pass=float(p_tau_base[i, 0]), max_pair_tokens=MAX_LEN, suff_threshold=0.65, unc_band=(0.35, 0.65)):
            p2_candidates.append((res.slot_sufficiency, i))
    p2_cap = int(0.15 * len(tau_ei_rows))
    p2_candidates.sort(key=lambda x: (x[0], x[1]))
    p2_selected_idx = [i for _, i in p2_candidates[:p2_cap]]

    tau_a3_wins = [x.window_text for x in tau_base_res]
    p2_pairs: list[tuple[str, str]] = []
    for i in p2_selected_idx:
        r2 = retrieve_bm25l_pass2(
            tau_ei_rows[i]["reference"],
            tau_ei_rows[i]["candidate"],
            tok,
            tau_base_res[i],
            max_pair_tokens=MAX_LEN,
            natural_order=best_base_nat,
        )
        tau_a3_wins[i] = r2.window_text
        p2_pairs.append((r2.window_text, tau_ei_rows[i]["candidate"]))
    lg_p2_sub = runner.infer_pairs("tau_ei_a3_p2_subset", p2_pairs)
    lg_tau_a3 = lg_tau_base.copy()
    for k, i in enumerate(p2_selected_idx):
        lg_tau_a3[i] = lg_p2_sub[k]
    p_tau_a3 = softmax(apply_temperature(lg_tau_a3, scalar_t))

    # Retrieval forensics on >1024 EI
    tau_claims = [r["candidate"] for r in tau_ei_rows]
    forensics_tau = {
        "a0_baseline": _coverage_stats(tau_a0_wins, tau_claims, tau_gt1024),
        "a1_bm25l_natural": _coverage_stats([x.window_text for x in tau_a1_res], tau_claims, tau_gt1024),
        "a3_bm25l_pass2": _coverage_stats(tau_a3_wins, tau_claims, tau_gt1024),
    }

    # --- Powered d_tau_v03_2 EI Ablation Ladder ---
    def _bin_scores(p: np.ndarray, m: np.ndarray) -> np.ndarray:
        sub = p[m]
        y_m = tau_y[m]
        bm = (y_m == 0) | (y_m == 1)
        return sub[bm, 1] / np.clip(sub[bm, 0] + sub[bm, 1], 1e-12, None)

    all_m = np.ones(len(tau_ei_rows), dtype=bool)
    le_m = ~tau_gt1024
    ladder: dict[str, Any] = {}
    for name, probs_arr in (
        ("A0_v032_baseline", p_tau_a0),
        ("A1_bm25l_natural", p_tau_a1),
        ("A2_bm25l_recite", p_tau_a2),
        ("A3_bm25l_pass2", p_tau_a3),
    ):
        is_a0 = name == "A0_v032_baseline"
        ladder[name] = {
            "all": _eval_arm_slice(probs_arr, tau_y, tau_ents, all_m, None if is_a0 else _bin_scores(p_tau_a0, all_m)),
            "le_1024": _eval_arm_slice(probs_arr, tau_y, tau_ents, le_m, None if is_a0 else _bin_scores(p_tau_a0, le_m)),
            "gt_1024": _eval_arm_slice(probs_arr, tau_y, tau_ents, tau_gt1024, None if is_a0 else _bin_scores(p_tau_a0, tau_gt1024)),
            "mondrian_100_resplit_alpha010": _resplit_mondrian(tau_ei_rows, probs_arr, tau_y),
        }

    # Length-gap closure
    a0_gap = ladder["A0_v032_baseline"]["le_1024"]["auroc"]["point"] - ladder["A0_v032_baseline"]["gt_1024"]["auroc"]["point"]
    best_arm_key = max(("A1_bm25l_natural", "A2_bm25l_recite", "A3_bm25l_pass2"), key=lambda k: ladder[k]["gt_1024"]["auroc"]["point"])
    best_gap = ladder[best_arm_key]["le_1024"]["auroc"]["point"] - ladder[best_arm_key]["gt_1024"]["auroc"]["point"]
    gap_closure = round((a0_gap - best_gap) / max(1e-6, abs(a0_gap)), 4) if a0_gap > 0 else 0.0

    # --- Secondary d_val_g2 EI (A0 vs best_base vs B0 2048-tok diagnostic) ---
    val_a0_wins = [_window_a0(tok, r["reference"], r["candidate"]) for r in val_ei_rows]
    val_a1_res = [
        retrieve_bm25l_window(r["reference"], r["candidate"], tok, mode=best_base_name, max_pair_tokens=MAX_LEN)  # type: ignore[arg-type]
        for r in val_ei_rows
    ]
    val_b0_res = [
        retrieve_bm25l_window(r["reference"], r["candidate"], tok, mode="bm25l_natural", max_pair_tokens=DIAG_MAX_LEN)
        for r in val_ei_rows
    ]
    lg_val_a0 = runner.infer_pairs("d_val_g2_ei_200", list(zip(val_a0_wins, [r["candidate"] for r in val_ei_rows], strict=True)), reuse_prep=True)
    lg_val_a1 = runner.infer_pairs("val_ei_best_a", list(zip([x.window_text for x in val_a1_res], [r["candidate"] for r in val_ei_rows], strict=True)))
    torch.cuda.reset_peak_memory_stats(0)
    lg_val_b0 = runner.infer_pairs("val_ei_b0_2048", list(zip([x.window_text for x in val_b0_res], [r["candidate"] for r in val_ei_rows], strict=True)), max_len=DIAG_MAX_LEN, batch_size=4)
    b0_peak_vram = runner.peak_vram_gb()

    p_val_a0 = softmax(apply_temperature(lg_val_a0, scalar_t))
    p_val_a1 = softmax(apply_temperature(lg_val_a1, scalar_t))
    p_val_b0 = softmax(apply_temperature(lg_val_b0, scalar_t))
    val_all = np.ones(len(val_ei_rows), dtype=bool)
    val_claims = [r["candidate"] for r in val_ei_rows]
    forensics_val = {
        "a0_baseline": _coverage_stats(val_a0_wins, val_claims, val_gt1024),
        "best_arm_bm25l": _coverage_stats([x.window_text for x in val_a1_res], val_claims, val_gt1024),
    }

    # --- Secondary d_val_g2 RAGTruth (A0 vs BM25L non-RCT non-inferiority) ---
    rag_a0_wins = [_window_a0(tok, r["reference"], r["candidate"]) for r in val_rag_rows]
    rag_a1_res = [
        retrieve_bm25l_window(r["reference"], r["candidate"], tok, mode=best_base_name, max_pair_tokens=MAX_LEN)  # type: ignore[arg-type]
        for r in val_rag_rows
    ]
    lg_rag_a0 = runner.infer_pairs("d_val_g2_rag_200", list(zip(rag_a0_wins, [r["candidate"] for r in val_rag_rows], strict=True)), reuse_prep=True)
    lg_rag_a1 = runner.infer_pairs("val_rag_best_a", list(zip([x.window_text for x in rag_a1_res], [r["candidate"] for r in val_rag_rows], strict=True)))
    p_rag_a0 = softmax(apply_temperature(lg_rag_a0, scalar_t))
    p_rag_a1 = softmax(apply_temperature(lg_rag_a1, scalar_t))
    rag_y = np.array([r["label"] for r in val_rag_rows], dtype=np.int64)
    rag_bm = (rag_y == 0) | (rag_y == 1)
    rag_yb = (rag_y[rag_bm] == 1).astype(np.int64)
    rag_au_a0 = _binary_auroc(rag_yb, p_rag_a0[rag_bm, 1] / np.clip(p_rag_a0[rag_bm, 0] + p_rag_a0[rag_bm, 1], 1e-12, None))
    rag_au_a1 = _binary_auroc(rag_yb, p_rag_a1[rag_bm, 1] / np.clip(p_rag_a1[rag_bm, 0] + p_rag_a1[rag_bm, 1], 1e-12, None))

    # --- Swap non-inferiority (d_val_g2_ei_swaps, n=194) ---
    sw_c_pairs = [
        (retrieve_bm25l_window(str(o["reference_context"]), str(o["clean_candidate"]), tok, mode=best_base_name, max_pair_tokens=MAX_LEN).window_text, str(o["clean_candidate"]))  # type: ignore[arg-type]
        for o in swaps_raw
    ]
    sw_p_pairs = [
        (retrieve_bm25l_window(str(o["reference_context"]), str(o["perturbed_candidate"]), tok, mode=best_base_name, max_pair_tokens=MAX_LEN).window_text, str(o["perturbed_candidate"]))  # type: ignore[arg-type]
        for o in swaps_raw
    ]
    lg_sw_c = runner.infer_pairs("swaps_clean_best_a", sw_c_pairs)
    lg_sw_p = runner.infer_pairs("swaps_pert_best_a", sw_p_pairs)
    pred_c = np.argmax(softmax(apply_temperature(lg_sw_c, scalar_t)), axis=1)
    pred_p = np.argmax(softmax(apply_temperature(lg_sw_p, scalar_t)), axis=1)
    cp_m = pred_c == 0
    swap_flip = float(np.mean(pred_p[cp_m] != 0)) if np.any(cp_m) else 0.0

    # --- Compute budget & Kill-Gate Verdicts ---
    p2_rate = len(p2_selected_idx) / max(1, len(tau_ei_rows))
    eff_mult = 1.0 + p2_rate
    peak_vram = max(runner.peak_vram_gb(), b0_peak_vram)
    best_gt_delta = ladder[best_arm_key]["gt_1024"]["delta_vs_a0"]
    best_le_delta = ladder[best_arm_key]["le_1024"]["delta_vs_a0"]
    rag_delta = round(rag_au_a1 - rag_au_a0, 4)

    gate_e1 = bool(best_gt_delta >= 0.025 or gap_closure >= 0.50)
    gate_e2 = bool(best_le_delta >= -0.005 and rag_delta >= -0.010 and swap_flip >= 0.92)
    gate_e3 = bool(p2_rate <= 0.25 and eff_mult <= 1.15 and peak_vram <= 2.4)

    report: dict[str, Any] = {
        "phase": "v0.5.0_phase6_longdoc_retrieval_duel",
        "alpha_spent": 0.0,
        "device": f"cuda:0:{runner.device_name}:bf16",
        "peak_vram_gb_overall": peak_vram,
        "b0_2048_peak_vram_gb": b0_peak_vram,
        "vram_limit_gb": 2.4,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "best_base_arm": best_base_name,
        "best_overall_arm": best_arm_key,
        "retrieval_forensics_gt1024": {
            "d_tau_v03_2_ei": forensics_tau,
            "d_val_g2_ei": forensics_val,
        },
        "d_tau_v03_2_ei_ablation_ladder": ladder,
        "length_gap_a0": round(a0_gap, 4),
        "length_gap_best": round(best_gap, 4),
        "length_gap_closure_pct": round(gap_closure * 100.0, 2),
        "d_val_g2_ei_secondary": {
            "A0_v032_baseline": {
                "all": _eval_arm_slice(p_val_a0, val_y, val_ents, val_all),
                "le_1024": _eval_arm_slice(p_val_a0, val_y, val_ents, ~val_gt1024),
                "gt_1024": _eval_arm_slice(p_val_a0, val_y, val_ents, val_gt1024),
            },
            "best_arm_bm25l": {
                "all": _eval_arm_slice(p_val_a1, val_y, val_ents, val_all),
                "le_1024": _eval_arm_slice(p_val_a1, val_y, val_ents, ~val_gt1024),
                "gt_1024": _eval_arm_slice(p_val_a1, val_y, val_ents, val_gt1024),
            },
            "B0_diag_2048_probe": {
                "all": _eval_arm_slice(p_val_b0, val_y, val_ents, val_all),
                "le_1024": _eval_arm_slice(p_val_b0, val_y, val_ents, ~val_gt1024),
                "gt_1024": _eval_arm_slice(p_val_b0, val_y, val_ents, val_gt1024),
            },
        },
        "d_val_g2_ragtruth_non_inferiority": {
            "n_binary": int(np.sum(rag_bm)),
            "a0_auroc": round(rag_au_a0, 4),
            "best_arm_auroc": round(rag_au_a1, 4),
            "delta": rag_delta,
        },
        "d_val_g2_ei_swaps": {
            "n_swaps": len(swaps_raw),
            "n_clean_predicted_pass": int(np.sum(cp_m)),
            "expected_flip_rate": round(swap_flip, 4),
        },
        "pass2_budget": {
            "n_triggered": len(p2_selected_idx),
            "n_total": len(tau_ei_rows),
            "trigger_rate": round(p2_rate, 4),
            "effective_cost_multiplier": round(eff_mult, 4),
        },
        "kill_gates": {
            "E1_longdoc_lift": {"passed": gate_e1, "gt1024_delta": best_gt_delta, "gap_closure": gap_closure},
            "E2_non_inferiority": {"passed": gate_e2, "le1024_delta": best_le_delta, "ragtruth_delta": rag_delta, "swap_flip": round(swap_flip, 4)},
            "E3_compute_budget": {"passed": gate_e3, "pass2_rate": round(p2_rate, 4), "eff_cost_mult": round(eff_mult, 4), "peak_vram_gb": peak_vram},
        },
    }
    assert_public_safe_report(report)
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"Saved {REPORT_OUT} ({REPORT_OUT.stat().st_size} bytes) | "
        f"sha256={_sha256_file(REPORT_OUT)} | peak_vram={peak_vram}GB | "
        f"p2_rate={p2_rate:.4f} | E1={gate_e1} E2={gate_e2} E3={gate_e3}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
