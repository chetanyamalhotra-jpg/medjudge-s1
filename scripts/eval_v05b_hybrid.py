"""Phase 6B (MedJudge-S1 v0.5.0): EI length-gated hybrid & RAGTruth scale replication.

Strict Guardrails:
  - ZERO confirmatory peeking (alpha_spent = 0.000).
  - Reuses cached EI logits in artifacts/v05_dev/_cache/ and artifacts/v04_prep/_cache/.
  - Runs ONLY uncached d_tau_v03_2 RAGTruth (n=1,380) bm25l_recite on RTX 3050 GPU
    (assert torch.cuda.is_available(), cuda:0, bf16, bs=16, <=2.2 GB peak VRAM).
  - Single-pass 1.0000x compute only (no Pass-2, no 2048-tok).
  - Keep medjudge/ 100% zero-torch.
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
from transformers import AutoModelForSequenceClassification

from medjudge.audit.manifest import assert_public_safe_report
from medjudge.calibration.certify_v04 import apply_3way_policy, fit_pac_mondrian_fail
from medjudge.tier1.calibration import apply_temperature, softmax
from medjudge.tier1.runtime import HFTokenizerAdapter
from medjudge.windowing.bm25l_pico import retrieve_bm25l_window

MERGED_DIR = Path("artifacts/v03_models/v032_best_merged_fp32")
TOKENIZER_PATH = MERGED_DIR / "tokenizer.json"
V032_BUNDLE_PATH = Path("artifacts/v03_dev/v03_2_calibration_bundle.json")
PREP_CACHE_DIR = Path("artifacts/v04_prep/_cache")
V05_CACHE_DIR = Path("artifacts/v05_dev/_cache")
REPORT_OUT = Path("artifacts/v05_dev/v05b_hybrid_ablation_report.json")

D_TAU_PATH = Path("data/v03_train/d_tau_v03_2.jsonl")
D_VAL_G2_PATH = Path("data/processed_g2_tier_a/d_val_g2.jsonl")
D_VAL_SWAPS_PATH = Path("data/v03_dev/d_val_g2_ei_swaps.jsonl")
FULL_G2_SOURCES = (
    Path("data/processed_g2_tier_a/d_train_g2.jsonl"),
    Path("data/processed_g2_tier_a/d_t_g2.jsonl"),
    Path("data/processed_g2_tier_a/d_tau_g2.jsonl"),
)

MAX_LEN = 512
BATCH_SIZE = 16
SEED = 20260502
TXTEMB_REF_AUROC = 0.6816  # Stage 0 d_tau_v03_2_ragtruth TXTEMB AUROC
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


def _parse_g2_text(text: str) -> tuple[str, str]:
    m = _G2_TEXT_RE.search(text)
    if not m:
        return "", text.strip()
    return m.group(1).strip(), m.group(2).strip()


def _binary_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    pos = y_true == 1
    neg = y_true == 0
    np_, nn = int(np.sum(pos)), int(np.sum(neg))
    if np_ == 0 or nn == 0:
        return None
    ranks = rankdata(y_score, method="average")
    return float((np.sum(ranks[pos]) - np_ * (np_ + 1) / 2.0) / float(np_ * nn))


def _paired_delong_p(y_true: np.ndarray, s_a: np.ndarray, s_b: np.ndarray) -> float:
    pos = np.where(y_true == 1)[0]
    neg = np.where(y_true == 0)[0]
    m, n = len(pos), len(neg)
    if m < 2 or n < 2:
        return 1.0

    def _pl(s: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        diff = s[pos][:, None] - s[neg][None, :]
        mat = (diff > 0).astype(np.float64) + 0.5 * (diff == 0).astype(np.float64)
        v10, v01 = np.mean(mat, axis=1), np.mean(mat, axis=0)
        return float(np.mean(v10)), v10, v01

    au_a, v10_a, v01_a = _pl(s_a)
    au_b, v10_b, v01_b = _pl(s_b)
    s10 = np.cov(np.vstack([v10_a, v10_b]))
    s01 = np.cov(np.vstack([v01_a, v01_b]))
    var_diff = (s10[0, 0] + s10[1, 1] - 2.0 * s10[0, 1]) / m + (
        s01[0, 0] + s01[1, 1] - 2.0 * s01[0, 1]
    ) / n
    if var_diff <= 1e-12:
        return 1.0
    z = (au_b - au_a) / math.sqrt(var_diff)
    return float(2.0 * (1.0 - norm.cdf(abs(z))))


def _bin_scores(probs: np.ndarray) -> np.ndarray:
    return probs[:, 1] / np.clip(probs[:, 0] + probs[:, 1], 1e-12, None)


def _resplit_mondrian(
    rows: list[dict[str, Any]],
    probs: np.ndarray,
    labels: np.ndarray,
    *,
    stratum: str,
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
        pol = fit_pac_mondrian_fail(probs[c_idx], labels[c_idx], stratum=stratum, alpha=0.10, delta=0.05)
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


def _load_full_map(dataset_name: str) -> dict[str, tuple[str, str]]:
    out: dict[str, tuple[str, str]] = {}
    for p in FULL_G2_SOURCES:
        if not p.exists():
            continue
        for line in p.open("r", encoding="utf-8"):
            if not line.strip():
                continue
            o = json.loads(line)
            if o.get("dataset_name") == dataset_name:
                out[str(o["record_id"])] = _parse_g2_text(str(o.get("text", "")))
    return out


def _encode_pair_safe(tok: HFTokenizerAdapter, premise: str, hypothesis: str, max_len: int) -> Any:
    raw = tok._tok  # noqa: SLF001
    raw.no_padding()
    try:
        raw.enable_truncation(max_length=max_len, strategy="only_first")
        return raw.encode(premise, hypothesis)
    except Exception:  # noqa: BLE001
        raw.enable_truncation(max_length=max_len, strategy="longest_first")
        return raw.encode(premise, hypothesis)


def _gpu_infer_cached(
    cache_name: str,
    pairs: list[tuple[str, str]],
    tok: HFTokenizerAdapter,
) -> tuple[np.ndarray, float]:
    V05_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cp = V05_CACHE_DIR / f"{cache_name}_logits.npz"
    if cp.exists():
        arr = np.load(cp)["logits"]
        if arr.shape == (len(pairs), 3):
            print(f"[v05 cache hit] {cache_name}: shape={arr.shape}", flush=True)
            return arr.astype(np.float64), 0.0

    assert torch.cuda.is_available(), "Phase 6B requires CUDA GPU (no silent CPU fallback)!"
    torch.set_num_threads(4)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(MERGED_DIR),
        num_labels=3,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to("cuda:0")
    model.eval()
    torch.cuda.reset_peak_memory_stats(0)
    print(f"[GPU] Loaded model on cuda:0 ({torch.cuda.get_device_name(0)}, bf16)", flush=True)

    n = len(pairs)
    encs = [_encode_pair_safe(tok, p, h, MAX_LEN) for p, h in pairs]
    order = sorted(range(n), key=lambda idx: len(encs[idx].ids))
    pad_id = int(tok.pad_token_id)
    out = np.zeros((n, 3), dtype=np.float64)
    t0 = time.perf_counter()
    print(f"[GPU] {cache_name}: inferring {n} pairs (bs={BATCH_SIZE}, max_len={MAX_LEN})...", flush=True)
    for i in range(0, n, BATCH_SIZE):
        b_idx = order[i : i + BATCH_SIZE]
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
            logits = model(input_ids=t_ids, attention_mask=t_mask).logits.float().cpu().numpy()
        for ri, j in enumerate(b_idx):
            out[j] = logits[ri]
    dt = time.perf_counter() - t0
    peak_gb = round(float(torch.cuda.max_memory_allocated(0) / 1e9), 4)
    print(f"  {cache_name}: done {n} in {dt:.1f}s | peak_vram={peak_gb}GB", flush=True)
    np.savez_compressed(cp, logits=out.astype(np.float32))
    return out, peak_gb


def _band_table(
    doc_toks: np.ndarray,
    y: np.ndarray,
    p_a0: np.ndarray,
    p_a2: np.ndarray,
) -> dict[str, Any]:
    bands = {
        "le_512": doc_toks <= 512,
        "b_513_1024": (doc_toks > 512) & (doc_toks <= 1024),
        "gt_1024": doc_toks > 1024,
        "all": np.ones(len(doc_toks), dtype=bool),
    }
    out: dict[str, Any] = {}
    for bname, bm_len in bands.items():
        bm = bm_len & ((y == 0) | (y == 1))
        yb = (y[bm] == 1).astype(np.int64)
        sc0 = _bin_scores(p_a0[bm])
        sc2 = _bin_scores(p_a2[bm])
        au0 = _binary_auroc(yb, sc0)
        au2 = _binary_auroc(yb, sc2)
        out[bname] = {
            "n_total": int(np.sum(bm_len)),
            "n_binary": int(np.sum(bm)),
            "n_fail": int(np.sum(yb == 1)),
            "a0_auroc": round(au0, 4) if au0 is not None else None,
            "a2_auroc": round(au2, 4) if au2 is not None else None,
            "delta": round(au2 - au0, 4) if (au0 is not None and au2 is not None) else None,
            "delong_p": round(_paired_delong_p(yb, sc0, sc2), 6) if (au0 is not None and au2 is not None) else None,
        }
    return out


def main() -> int:
    t0 = time.perf_counter()
    bundle = json.loads(V032_BUNDLE_PATH.read_text(encoding="utf-8"))
    scalar_t = float(bundle["scalar_T"])
    tok = HFTokenizerAdapter(TOKENIZER_PATH)

    d_tau_all = [json.loads(line) for line in D_TAU_PATH.open("r", encoding="utf-8") if line.strip()]
    tau_ei = [r for r in d_tau_all if str(r.get("corpus")) == "evidence_inference"]
    tau_rag = [r for r in d_tau_all if str(r.get("corpus")) == "ragtruth"]
    rag_idx_in_tau = [i for i, r in enumerate(d_tau_all) if str(r.get("corpus")) == "ragtruth"]

    # -----------------------------------------------------------------------
    # Part 1: EI Length-Gated Hybrid (100% cached logits, zero GPU calls)
    # -----------------------------------------------------------------------
    ei_full = _load_full_map("evidence-inference")
    ei_toks = np.array(
        [tok.count_tokens(*ei_full[str(r["record_id"])]) for r in tau_ei],
        dtype=np.int64,
    )
    ei_y = np.array([int(r["label"]) for r in tau_ei], dtype=np.int64)
    lg_ei_a0 = np.load(V05_CACHE_DIR / "tau_ei_a0_logits.npz")["logits"].astype(np.float64)
    lg_ei_a2 = np.load(V05_CACHE_DIR / "tau_ei_a2_logits.npz")["logits"].astype(np.float64)
    p_ei_a0 = softmax(apply_temperature(lg_ei_a0, scalar_t))
    p_ei_a2 = softmax(apply_temperature(lg_ei_a2, scalar_t))

    ei_hyb_mask = ei_toks > 1024
    lg_ei_hyb = np.where(ei_hyb_mask[:, None], lg_ei_a2, lg_ei_a0)
    p_ei_hyb = softmax(apply_temperature(lg_ei_hyb, scalar_t))

    ei_bands = _band_table(ei_toks, ei_y, p_ei_a0, p_ei_a2)
    ei_hyb_bands = _band_table(ei_toks, ei_y, p_ei_a0, p_ei_hyb)
    a0_gap = ei_bands["le_512"]["a0_auroc"]
    # Gap: <=1,024 vs >1,024
    le1024_m = (ei_toks <= 1024) & ((ei_y == 0) | (ei_y == 1))
    gt1024_m = (ei_toks > 1024) & ((ei_y == 0) | (ei_y == 1))
    a0_le_au = _binary_auroc((ei_y[le1024_m] == 1).astype(np.int64), _bin_scores(p_ei_a0[le1024_m])) or 0.0
    a0_gt_au = _binary_auroc((ei_y[gt1024_m] == 1).astype(np.int64), _bin_scores(p_ei_a0[gt1024_m])) or 0.0
    hyb_gt_au = _binary_auroc((ei_y[gt1024_m] == 1).astype(np.int64), _bin_scores(p_ei_hyb[gt1024_m])) or 0.0
    honest_gap_a0 = a0_le_au - a0_gt_au
    honest_gap_hyb = a0_le_au - hyb_gt_au
    honest_gap_closure = (honest_gap_a0 - honest_gap_hyb) / max(1e-6, abs(honest_gap_a0))

    ei_resplit_a0 = _resplit_mondrian(tau_ei, p_ei_a0, ei_y, stratum="ei")
    ei_resplit_hyb = _resplit_mondrian(tau_ei, p_ei_hyb, ei_y, stratum="ei")

    # Swaps (from Phase 6 cached logits; <=1,024 uses A0, >1,024 uses A2)
    swaps_raw = [json.loads(line) for line in D_VAL_SWAPS_PATH.open("r", encoding="utf-8") if line.strip()]
    lg_sw_c_a2 = np.load(V05_CACHE_DIR / "swaps_clean_best_a_logits.npz")["logits"].astype(np.float64)
    lg_sw_p_a2 = np.load(V05_CACHE_DIR / "swaps_pert_best_a_logits.npz")["logits"].astype(np.float64)
    # Note: dev_ei_swaps cached from Phase 5A (A0) are in artifacts/v04_dev/_cache/
    lg_sw_c_a0 = np.load(Path("artifacts/v04_dev/_cache/dev_ei_swaps_clean_logits.npz"))["logits"].astype(np.float64)
    lg_sw_p_a0 = np.load(Path("artifacts/v04_dev/_cache/dev_ei_swaps_swapped_logits.npz"))["logits"].astype(np.float64)
    sw_gt1024 = np.array(
        [tok.count_tokens(str(o["reference_context"]), str(o["clean_candidate"])) > 1024 for o in swaps_raw],
        dtype=bool,
    )
    pc_sw = softmax(apply_temperature(np.where(sw_gt1024[:, None], lg_sw_c_a2, lg_sw_c_a0), scalar_t))
    pp_sw = softmax(apply_temperature(np.where(sw_gt1024[:, None], lg_sw_p_a2, lg_sw_p_a0), scalar_t))
    cp_m = np.argmax(pc_sw, axis=1) == 0
    sw_hyb_flip = float(np.mean(np.argmax(pp_sw, axis=1)[cp_m] != 0)) if np.any(cp_m) else 0.0

    # -----------------------------------------------------------------------
    # Part 2: RAGTruth Scale Replication (d_tau_v03_2 RAGTruth, n=1,380, GPU)
    # -----------------------------------------------------------------------
    rag_full = _load_full_map("ragtruth")
    rag_toks = np.array(
        [tok.count_tokens(*rag_full[str(r["record_id"])]) for r in tau_rag],
        dtype=np.int64,
    )
    rag_y = np.array([int(r["label"]) for r in tau_rag], dtype=np.int64)
    lg_tau_all_a0 = np.load(PREP_CACHE_DIR / "d_tau_v03_2_logits.npz")["logits"].astype(np.float64)
    lg_rag_a0 = lg_tau_all_a0[rag_idx_in_tau]

    rag_a2_pairs = [
        (
            retrieve_bm25l_window(
                rag_full[str(r["record_id"])][0],
                rag_full[str(r["record_id"])][1],
                tok,
                mode="bm25l_recite",
                max_pair_tokens=MAX_LEN,
            ).window_text,
            rag_full[str(r["record_id"])][1],
        )
        for r in tau_rag
    ]
    lg_rag_a2, peak_vram = _gpu_infer_cached("tau_rag_a2_recite", rag_a2_pairs, tok)

    p_rag_a0 = softmax(apply_temperature(lg_rag_a0, scalar_t))
    p_rag_a2 = softmax(apply_temperature(lg_rag_a2, scalar_t))
    rag_bands = _band_table(rag_toks, rag_y, p_rag_a0, p_rag_a2)

    # Compare (a) bm25l_recite on >512 vs (b) bm25l_recite on >1,024 vs (c) A0
    rag_gt512_m = rag_toks > 512
    rag_gt1024_m = rag_toks > 1024
    p_rag_512 = softmax(apply_temperature(np.where(rag_gt512_m[:, None], lg_rag_a2, lg_rag_a0), scalar_t))
    p_rag_1024 = softmax(apply_temperature(np.where(rag_gt1024_m[:, None], lg_rag_a2, lg_rag_a0), scalar_t))

    rag_bm = (rag_y == 0) | (rag_y == 1)
    rag_yb = (rag_y[rag_bm] == 1).astype(np.int64)
    rag_au_a0 = _binary_auroc(rag_yb, _bin_scores(p_rag_a0[rag_bm])) or 0.0
    rag_au_512 = _binary_auroc(rag_yb, _bin_scores(p_rag_512[rag_bm])) or 0.0
    rag_au_1024 = _binary_auroc(rag_yb, _bin_scores(p_rag_1024[rag_bm])) or 0.0
    rag_au_a2_all = _binary_auroc(rag_yb, _bin_scores(p_rag_a2[rag_bm])) or 0.0

    rag_resplit_a0 = _resplit_mondrian(tau_rag, p_rag_a0, rag_y, stratum="ragtruth")
    rag_resplit_512 = _resplit_mondrian(tau_rag, p_rag_512, rag_y, stratum="ragtruth")
    rag_resplit_1024 = _resplit_mondrian(tau_rag, p_rag_1024, rag_y, stratum="ragtruth")

    # Pick winning RAGTruth cutoff by AUROC on d_tau_v03_2
    rag_policy_options = {
        "a0_only": rag_au_a0,
        "recite_gt_512": rag_au_512,
        "recite_gt_1024": rag_au_1024,
    }
    winning_rag_policy = max(rag_policy_options, key=lambda k: rag_policy_options[k])
    winning_rag_au = rag_policy_options[winning_rag_policy]
    winning_rag_delta = round(winning_rag_au - rag_au_a0, 4)

    # Also inspect d_val_g2 RAGTruth (n=200) token bands from cached Phase 6 logits
    val_rag_rows: list[dict[str, Any]] = []
    for line in D_VAL_G2_PATH.open("r", encoding="utf-8"):
        if not line.strip():
            continue
        o = json.loads(line)
        if str(o.get("dataset_name")) == "ragtruth":
            ref, cand = _parse_g2_text(str(o.get("text", "")))
            val_rag_rows.append({"ref": ref, "cand": cand, "label": LABEL_INT[str(o["label"]).upper()]})
    rng = np.random.default_rng(20260401)
    by_lbl: dict[int, list[dict[str, Any]]] = {0: [], 1: [], 2: []}
    for r in val_rag_rows:
        by_lbl[r["label"]].append(r)
    tot = len(val_rag_rows)
    quotas = {lbl: int(round(200 * len(by_lbl[lbl]) / tot)) for lbl in (0, 1, 2)}
    diff = 200 - sum(quotas.values())
    if diff != 0:
        quotas[max((0, 1, 2), key=lambda k: len(by_lbl[k]))] += diff
    val_rag_sel: list[dict[str, Any]] = []
    for lbl in (0, 1, 2):
        grp = by_lbl[lbl]
        for j in sorted(rng.choice(len(grp), size=min(quotas[lbl], len(grp)), replace=False).tolist()):
            val_rag_sel.append(grp[j])
    vr_toks = np.array([tok.count_tokens(r["ref"], r["cand"]) for r in val_rag_sel], dtype=np.int64)
    vr_y = np.array([r["label"] for r in val_rag_sel], dtype=np.int64)
    p_vr_a0 = softmax(apply_temperature(np.load(PREP_CACHE_DIR / "d_val_g2_rag_200_logits.npz")["logits"].astype(np.float64), scalar_t))
    p_vr_a2 = softmax(apply_temperature(np.load(V05_CACHE_DIR / "val_rag_best_a_logits.npz")["logits"].astype(np.float64), scalar_t))
    val_rag_bands = _band_table(vr_toks, vr_y, p_vr_a0, p_vr_a2)

    # Hard gates
    gate_e1 = bool(honest_gap_closure >= 0.35 or (hyb_gt_au - a0_gt_au) >= 0.01)
    gate_e2 = bool(winning_rag_delta >= -0.010 and sw_hyb_flip >= 0.92)
    rag_win_resplit = (
        rag_resplit_512
        if winning_rag_policy == "recite_gt_512"
        else (rag_resplit_1024 if winning_rag_policy == "recite_gt_1024" else rag_resplit_a0)
    )
    gate_e3 = bool(
        peak_vram <= 2.2
        and (ei_resplit_hyb["cond_violation_given_firing"] or 0.0) <= 0.10
        and (rag_win_resplit["cond_violation_given_firing"] or 0.0) <= 0.10
    )

    _ = a0_gap
    report: dict[str, Any] = {
        "phase": "v0.5.0_phase6b_hybrid_cutoff_and_ragtruth_scale",
        "alpha_spent": 0.0,
        "device": f"cuda:0:{torch.cuda.get_device_name(0)}:bf16" if torch.cuda.is_available() else "cache_only",
        "peak_vram_gb": peak_gb_safe(peak_vram),
        "compute_multiplier": 1.0,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "ei_d_tau_v03_2": {
            "n_total": len(tau_ei),
            "a0_vs_a2_by_band": ei_bands,
            "a0_vs_v05_hybrid_by_band": ei_hyb_bands,
            "honest_gap_a0_le1024_minus_gt1024": round(honest_gap_a0, 4),
            "honest_gap_hybrid": round(honest_gap_hyb, 4),
            "honest_gap_closure_pct": round(honest_gap_closure * 100.0, 2),
            "mondrian_alpha010_a0": ei_resplit_a0,
            "mondrian_alpha010_v05_hybrid": ei_resplit_hyb,
            "d_val_g2_ei_swaps_hybrid": {
                "n_swaps": len(swaps_raw),
                "n_gt1024": int(np.sum(sw_gt1024)),
                "n_clean_predicted_pass": int(np.sum(cp_m)),
                "expected_flip_rate": round(sw_hyb_flip, 4),
            },
        },
        "ragtruth_d_tau_v03_2": {
            "n_total": len(tau_rag),
            "n_binary": int(np.sum(rag_bm)),
            "txtemb_ref_auroc": TXTEMB_REF_AUROC,
            "a0_vs_a2_by_band": rag_bands,
            "policy_comparison": {
                "a0_only": {"auroc": round(rag_au_a0, 4), "delta_vs_txtemb": round(rag_au_a0 - TXTEMB_REF_AUROC, 4), "resplit": rag_resplit_a0},
                "recite_gt_512": {"auroc": round(rag_au_512, 4), "delta_vs_a0": round(rag_au_512 - rag_au_a0, 4), "delta_vs_txtemb": round(rag_au_512 - TXTEMB_REF_AUROC, 4), "resplit": rag_resplit_512},
                "recite_gt_1024": {"auroc": round(rag_au_1024, 4), "delta_vs_a0": round(rag_au_1024 - rag_au_a0, 4), "delta_vs_txtemb": round(rag_au_1024 - TXTEMB_REF_AUROC, 4), "resplit": rag_resplit_1024},
                "a2_all": {"auroc": round(rag_au_a2_all, 4), "delta_vs_a0": round(rag_au_a2_all - rag_au_a0, 4), "delta_vs_txtemb": round(rag_au_a2_all - TXTEMB_REF_AUROC, 4)},
            },
            "winning_ragtruth_policy": winning_rag_policy,
        },
        "ragtruth_d_val_g2_200_by_band": val_rag_bands,
        "kill_gates": {
            "E1_longdoc_lift_hybrid": {"passed": gate_e1, "gt1024_delta": round(hyb_gt_au - a0_gt_au, 4), "honest_gap_closure_pct": round(honest_gap_closure * 100.0, 2)},
            "E2_non_inferiority": {"passed": gate_e2, "ei_le1024_delta": 0.0, "ragtruth_delta": winning_rag_delta, "swap_flip": round(sw_hyb_flip, 4)},
            "E3_budget_and_risk": {"passed": gate_e3, "compute_mult": 1.0, "peak_vram_gb": peak_gb_safe(peak_vram)},
        },
    }
    assert_public_safe_report(report)
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"Saved {REPORT_OUT} | sha256={_sha256_file(REPORT_OUT)} | "
        f"win_rag={winning_rag_policy} | E1={gate_e1} E2={gate_e2} E3={gate_e3}",
        flush=True,
    )
    return 0


def peak_gb_safe(val: float) -> float:
    return round(float(val), 4)


if __name__ == "__main__":
    raise SystemExit(main())
