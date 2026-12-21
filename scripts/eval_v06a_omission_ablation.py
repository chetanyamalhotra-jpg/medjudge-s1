"""Phase 7A (MedJudge-S1 v0.6.0a dev): Reverse safety-omission & CARE 2D LTT-FST ablation.

Strict Guardrails:
  - ZERO confirmatory peeking (alpha_spent = 0.000).
  - GPU-enforced for ALL uncached neural forward passes (RTX 3050 cuda:0, bf16, bs=16, <=2.2 GB VRAM).
  - Caches dev reverse-pass logits under gitignored artifacts/v06_dev/_cache/.
  - Keep medjudge/ 100% zero-torch; torch imported strictly in this script.
"""

from __future__ import annotations

import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import hashlib
import json
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import rankdata
from transformers import AutoModelForSequenceClassification

from medjudge.audit.manifest import assert_public_safe_report
from medjudge.audit.omission import build_reverse_premise
from medjudge.audit.safety_extractor import extract_safety_propositions
from medjudge.calibration.care_omission import (
    CareOmissionDoc,
    doc_fractional_omission_loss,
    empirical_bernstein_ucb,
    evaluate_care_thresholds,
    fit_care_2d_ltt_fst,
    hoeffding_ucb,
    wsr_betting_ucb,
)
from medjudge.calibration.certify_v04 import apply_3way_policy, fit_pac_mondrian_fail
from medjudge.tier1.calibration import apply_temperature, softmax
from medjudge.tier1.runtime import HFTokenizerAdapter
from medjudge.windowing.decomposer import split_clinical_sentences
from tests.omission_twin_bank import CLEAN_CONTROLS, OMISSION_TWINS

MERGED_DIR = Path("artifacts/v03_models/v032_best_merged_fp32")
TOKENIZER_PATH = MERGED_DIR / "tokenizer.json"
V032_BUNDLE_PATH = Path("artifacts/v03_dev/v03_2_calibration_bundle.json")
CACHE_DIR = Path("artifacts/v06_dev/_cache")
PREP_CACHE_DIR = Path("artifacts/v04_prep/_cache")
REPORT_OUT = Path("artifacts/v06_dev/v06a_omission_ablation_report.json")

D_TAU_PATH = Path("data/v03_train/d_tau_v03_2.jsonl")
FULL_G2_SOURCES = (
    Path("data/processed_g2_tier_a/d_train_g2.jsonl"),
    Path("data/processed_g2_tier_a/d_t_g2.jsonl"),
    Path("data/processed_g2_tier_a/d_tau_g2.jsonl"),
)

MAX_LEN = 512
BATCH_SIZE = 16
SEED = 20260601
_G2_TEXT_RE = re.compile(
    r"\[REFERENCE_CONTEXT\]\s*Knowledge:\s*(.*?)\n\n\[CANDIDATE_RESPONSE\]\n(.*)\Z",
    flags=re.DOTALL,
)
_WORD_RE = re.compile(r"[a-z0-9]{4,}")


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


def _bootstrap_auroc_ci(y_true: np.ndarray, y_score: np.ndarray, n_boot: int = 1000) -> dict[str, Any]:
    pt = _binary_auroc(y_true, y_score)
    rng = np.random.default_rng(SEED)
    vals: list[float] = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y_true[idx]
        if yb.min() == yb.max():
            continue
        vals.append(_binary_auroc(yb, y_score[idx]))
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "point": round(float(pt), 4),
        "ci95_low": round(float(np.percentile(arr, 2.5)), 4),
        "ci95_high": round(float(np.percentile(arr, 97.5)), 4),
    }


def _recall_at_far(y_om: np.ndarray, scores: np.ndarray, max_far: float = 0.10) -> tuple[float, float, float]:
    clean_scores = np.sort(scores[y_om == 0])
    om_scores = scores[y_om == 1]
    n_c = len(clean_scores)
    max_fa = int(np.floor(max_far * n_c))
    # Strictest threshold giving <= max_fa clean false alarms (strict >)
    if max_fa <= 0:
        thr = float(clean_scores[-1])
    else:
        thr = float(clean_scores[n_c - max_fa - 1])
        # Guard against ties pushing observed FAR above max_far
        while float(np.mean(clean_scores > thr)) > max_far and thr < float(clean_scores[-1]):
            idx = int(np.searchsorted(clean_scores, thr, side="right"))
            if idx >= n_c:
                break
            thr = float(clean_scores[idx])
    far = float(np.mean(clean_scores > thr))
    rec = float(np.mean(om_scores > thr))
    return round(rec, 4), round(far, 4), round(thr, 4)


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
    def __init__(self) -> None:
        assert torch.cuda.is_available(), "Phase 7A requires CUDA GPU (no silent CPU fallback)!"
        torch.set_num_threads(4)
        self.device_name = torch.cuda.get_device_name(0)
        self.tokenizer = HFTokenizerAdapter(TOKENIZER_PATH)
        self.model: Any = None
        self.peak_gb = 0.0

    def _ensure_model(self) -> None:
        if self.model is None:
            self.model = AutoModelForSequenceClassification.from_pretrained(
                str(MERGED_DIR),
                num_labels=3,
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
            ).to("cuda:0")
            self.model.eval()
            torch.cuda.reset_peak_memory_stats(0)
            print(f"[GPU] Loaded model on cuda:0 ({self.device_name}, bf16)", flush=True)

    def infer_pairs(self, cache_name: str, pairs: list[tuple[str, str]]) -> np.ndarray:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cp = CACHE_DIR / f"{cache_name}_logits.npz"
        if cp.exists():
            arr = np.load(cp)["logits"]
            if arr.shape == (len(pairs), 3):
                print(f"[v06 cache hit] {cache_name}: shape={arr.shape}", flush=True)
                return arr.astype(np.float64)

        self._ensure_model()
        n = len(pairs)
        if n == 0:
            return np.zeros((0, 3), dtype=np.float64)
        encs = [_encode_pair_safe(self.tokenizer, p, h, MAX_LEN) for p, h in pairs]
        order = sorted(range(n), key=lambda idx: len(encs[idx].ids))
        pad_id = int(self.tokenizer.pad_token_id)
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
                logits = self.model(input_ids=t_ids, attention_mask=t_mask).logits.float().cpu().numpy()
            for ri, j in enumerate(b_idx):
                out[j] = logits[ri]
        dt = time.perf_counter() - t0
        cur_peak = float(torch.cuda.max_memory_allocated(0) / 1e9)
        self.peak_gb = max(self.peak_gb, cur_peak)
        print(f"  {cache_name}: done {n} in {dt:.1f}s | peak_vram={cur_peak:.4f}GB", flush=True)
        np.savez_compressed(cp, logits=out.astype(np.float32))
        return out


def _content_words(text: str) -> set[str]:
    stop = {"that", "this", "with", "from", "were", "have", "been", "they", "their", "which", "about", "there", "also", "more", "than", "into", "when", "what"}
    return {w for w in _WORD_RE.findall(text.lower()) if w not in stop}


def _load_full_rag_map() -> dict[str, tuple[str, str]]:
    out: dict[str, tuple[str, str]] = {}
    for p in FULL_G2_SOURCES:
        if not p.exists():
            continue
        for line in p.open("r", encoding="utf-8"):
            if not line.strip():
                continue
            o = json.loads(line)
            if o.get("dataset_name") == "ragtruth":
                m = _G2_TEXT_RE.search(str(o.get("text", "")))
                if m:
                    out[str(o["record_id"])] = (m.group(1).strip(), m.group(2).strip())
    return out


def main() -> int:
    t0 = time.perf_counter()
    scalar_t = float(json.loads(V032_BUNDLE_PATH.read_text(encoding="utf-8"))["scalar_T"])
    runner = _GpuRunner()
    tok = runner.tokenizer

    # -----------------------------------------------------------------------
    # Benchmark 1: Clinical Safety-Omission Twin Bank (56 pairs + 32 controls)
    # -----------------------------------------------------------------------
    fwd_pairs: list[tuple[str, str]] = []
    for tw in OMISSION_TWINS:
        fwd_pairs.append((tw["reference_note"], tw["clean_summary"]))
        fwd_pairs.append((tw["reference_note"], tw["omission_summary"]))
    for ct in CLEAN_CONTROLS:
        fwd_pairs.append((ct["reference_note"], ct["clean_summary"]))
    lg_fwd = runner.infer_pairs("twins_forward", fwd_pairs)
    p_fwd = softmax(apply_temperature(lg_fwd, scalar_t))

    # Forward score for omission: 1 - p_pass(ref -> summary)
    fwd_clean_scores = np.array([1.0 - p_fwd[2 * i, 0] for i in range(len(OMISSION_TWINS))])
    fwd_om_scores = np.array([1.0 - p_fwd[2 * i + 1, 0] for i in range(len(OMISSION_TWINS))])
    fwd_ctrl_scores = np.array([1.0 - p_fwd[2 * len(OMISSION_TWINS) + i, 0] for i in range(len(CLEAN_CONTROLS))])
    fwd_paired_acc = float(np.mean(fwd_om_scores > fwd_clean_scores))
    y_b1 = np.array([0] * len(OMISSION_TWINS) + [1] * len(OMISSION_TWINS) + [0] * len(CLEAN_CONTROLS))
    fwd_all = np.concatenate([fwd_clean_scores, fwd_om_scores, fwd_ctrl_scores])
    fwd_auroc = _bootstrap_auroc_ci(y_b1, fwd_all)
    fwd_rec, fwd_far, _ = _recall_at_far(y_b1, fwd_all, max_far=0.10)

    # Reverse pass: (Candidate -> Safety Source Proposition) for Top-K <= 8 extracted props
    rev_pairs: list[tuple[str, str]] = []
    rev_meta: list[tuple[str, int, str, float]] = []  # (group_id, is_om, cat, p_imp)
    for idx, tw in enumerate(OMISSION_TWINS):
        props = extract_safety_propositions(tw["reference_note"], top_k=8).propositions
        for p in props:
            rev_pairs.append((build_reverse_premise(tw["clean_summary"], p.text, tok), p.text))
            rev_meta.append((f"cl_{idx}", 0, p.safety_category, p.p_imp))
            rev_pairs.append((build_reverse_premise(tw["omission_summary"], p.text, tok), p.text))
            rev_meta.append((f"om_{idx}", 1, p.safety_category, p.p_imp))
    for idx, ct in enumerate(CLEAN_CONTROLS):
        props = extract_safety_propositions(ct["reference_note"], top_k=8).propositions
        for p in props:
            rev_pairs.append((build_reverse_premise(ct["clean_summary"], p.text, tok), p.text))
            rev_meta.append((f"ct_{idx}", 0, p.safety_category, p.p_imp))
    lg_rev = runner.infer_pairs("twins_reverse", rev_pairs)
    p_rev = softmax(apply_temperature(lg_rev, scalar_t))

    doc_max_risk: dict[str, float] = defaultdict(float)
    for k, (gid, _is_om, _cat, p_imp) in enumerate(rev_meta):
        p_ncov = 1.0 - float(p_rev[k, 0])
        risk = float(p_imp) * p_ncov
        if risk > doc_max_risk[gid]:
            doc_max_risk[gid] = risk

    rev_clean_scores = np.array([doc_max_risk[f"cl_{i}"] for i in range(len(OMISSION_TWINS))])
    rev_om_scores = np.array([doc_max_risk[f"om_{i}"] for i in range(len(OMISSION_TWINS))])
    rev_ctrl_scores = np.array([doc_max_risk[f"ct_{i}"] for i in range(len(CLEAN_CONTROLS))])
    rev_paired_acc = float(np.mean(rev_om_scores > rev_clean_scores))
    rev_all = np.concatenate([rev_clean_scores, rev_om_scores, rev_ctrl_scores])
    rev_auroc = _bootstrap_auroc_ci(y_b1, rev_all)
    rev_rec, rev_far, rev_thr = _recall_at_far(y_b1, rev_all, max_far=0.10)

    # Per-category recall at <= 10% FAR threshold
    by_cat: dict[str, Any] = {}
    for cat in sorted({t["category"] for t in OMISSION_TWINS}):
        idxs = [i for i, t in enumerate(OMISSION_TWINS) if t["category"] == cat]
        c_rec = float(np.mean(rev_om_scores[idxs] > rev_thr))
        c_pair = float(np.mean(rev_om_scores[idxs] > rev_clean_scores[idxs]))
        by_cat[cat] = {"n": len(idxs), "paired_acc": round(c_pair, 4), "recall_at_10pct_far": round(c_rec, 4)}

    # -----------------------------------------------------------------------
    # Benchmark 2: Real-Text Deletion Twins (d_tau_v03_2 RAGTruth clean PASS)
    # -----------------------------------------------------------------------
    d_tau_all = [json.loads(line) for line in D_TAU_PATH.open("r", encoding="utf-8") if line.strip()]
    tau_rag_idx = [i for i, r in enumerate(d_tau_all) if str(r.get("corpus")) == "ragtruth"]
    rag_full = _load_full_rag_map()
    lg_tau_all = np.load(PREP_CACHE_DIR / "d_tau_v03_2_logits.npz")["logits"].astype(np.float64)
    p_tau_all = softmax(apply_temperature(lg_tau_all, scalar_t))

    # Build up to 240 real-text deletion twins from clean PASS RAGTruth docs
    del_docs_meta: list[dict[str, Any]] = []
    del_pairs: list[tuple[str, str]] = []
    del_slices: list[tuple[int, int]] = []
    for idx in tau_rag_idx:
        r = d_tau_all[idx]
        if int(r["label"]) != 0:
            continue
        rid = str(r["record_id"])
        if rid not in rag_full:
            continue
        ref, summ = rag_full[rid]
        summ_sents = [s[0].strip() for s in split_clinical_sentences(summ) if len(s[0].strip()) >= 15]
        if len(summ_sents) < 2:
            continue
        props = extract_safety_propositions(ref, top_k=8).propositions
        if len(props) < 2:
            continue
        # Find a proposition covered by >=1 summary sentence whose deletion leaves low residual overlap
        chosen_prop_idx = None
        chosen_del_sents: list[int] = []
        for pi, prop in enumerate(props):
            pw = _content_words(prop.text)
            if len(pw) < 3:
                continue
            cov_s = [si for si, st in enumerate(summ_sents) if len(_content_words(st) & pw) / float(len(pw)) >= 0.40]
            if not cov_s or len(cov_s) >= len(summ_sents):
                continue
            remaining = " ".join(st for si, st in enumerate(summ_sents) if si not in cov_s)
            res_ov = len(_content_words(remaining) & pw) / float(len(pw))
            if res_ov < 0.25:
                chosen_prop_idx = pi
                chosen_del_sents = cov_s
                break
        if chosen_prop_idx is None:
            continue
        del_summary = " ".join(st for si, st in enumerate(summ_sents) if si not in chosen_del_sents)
        start_k = len(del_pairs)
        for prop in props:
            prem = build_reverse_premise(del_summary, prop.text, tok, max_pair_tokens=MAX_LEN)
            del_pairs.append((prem, prop.text))
        end_k = len(del_pairs)
        is_om = np.zeros(len(props), dtype=np.int64)
        is_om[chosen_prop_idx] = 1
        del_docs_meta.append(
            {
                "doc_id": rid,
                "entity_id": str(r["entity_id"]),
                "p_imp": np.array([p.p_imp for p in props], dtype=np.float64),
                "is_omitted": is_om,
                "n_source_sentences": max(len(props), len(split_clinical_sentences(ref))),
            }
        )
        del_slices.append((start_k, end_k))
        if len(del_docs_meta) >= 240:
            break

    lg_del = runner.infer_pairs("ragtruth_real_deletion_reverse", del_pairs)
    p_del = softmax(apply_temperature(lg_del, scalar_t))

    care_docs: list[CareOmissionDoc] = []
    for meta, (sk, ek) in zip(del_docs_meta, del_slices, strict=True):
        p_ncov = np.clip(1.0 - p_del[sk:ek, 0], 0.0, 1.0)
        care_docs.append(
            CareOmissionDoc(
                doc_id=meta["doc_id"],
                entity_id=meta["entity_id"],
                p_imp=meta["p_imp"],
                p_ncov=p_ncov,
                is_omitted=meta["is_omitted"],
                n_source_sentences=meta["n_source_sentences"],
            )
        )

    # Raw empirical Pareto frontier on cached 240 deletion twins
    t_vals = [0.35, 0.45, 0.50, 0.60, 0.70, 0.80]
    g_vals = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70]
    pareto_rows: list[dict[str, Any]] = []
    for tv in t_vals:
        for gv in g_vals:
            l_arr = np.array([doc_fractional_omission_loss(d, tv, gv)[0] for d in care_docs], dtype=np.float64)
            _, m_surf = evaluate_care_thresholds(care_docs, tv, gv)
            pareto_rows.append(
                {
                    "tau_imp": tv,
                    "gamma_ncov": gv,
                    "mean_loss": round(float(np.mean(l_arr)), 4),
                    "std_loss": round(float(np.std(l_arr, ddof=1)), 4),
                    "surfacing_burden": round(float(m_surf), 4),
                    "ucb_hoeffding": round(hoeffding_ucb(l_arr, 0.05), 4),
                    "ucb_emp_bernstein": round(empirical_bernstein_ucb(l_arr, 0.05), 4),
                    "ucb_wsr_betting": round(wsr_betting_ucb(l_arr, 0.05), 4),
                }
            )
    pareto_top5 = sorted(
        pareto_rows, key=lambda r: (r["ucb_wsr_betting"], r["surfacing_burden"])
    )[:5]

    # Balanced entity-clustered DISJOINT 50/50 resplits across ALL RAGTruth entities
    # (keeps both PASS and FAIL entities proportionally represented in hallucination fold!)
    rag_rows_all = [d_tau_all[i] for i in tau_rag_idx]
    rag_p_all = p_tau_all[tau_rag_idx]
    rag_y_all = np.array([int(r["label"]) for r in rag_rows_all], dtype=np.int64)
    all_rag_ents = sorted({str(r["entity_id"]) for r in rag_rows_all})

    rng = np.random.default_rng(SEED)
    bound_stats: dict[str, dict[str, Any]] = {
        m: {"p_fire": 0, "losses": [], "surfs": []}
        for m in ("hoeffding", "empirical_bernstein", "wsr_betting")
    }
    hall_viol: list[float] = []
    hall_cov: list[float] = []

    for _ in range(100):
        perm = rng.permutation(len(all_rag_ents))
        half = len(all_rag_ents) // 2
        hall_cal_ents = {all_rag_ents[j] for j in perm[:half]}
        om_cal_ents = {all_rag_ents[j] for j in perm[half:]}

        om_cal = [d for d in care_docs if d.entity_id in om_cal_ents]
        om_tst = [d for d in care_docs if d.entity_id in hall_cal_ents]
        hall_cal_idx = [i for i, r in enumerate(rag_rows_all) if str(r["entity_id"]) in hall_cal_ents]
        hall_tst_idx = [i for i, r in enumerate(rag_rows_all) if str(r["entity_id"]) in om_cal_ents]

        for bm in ("hoeffding", "empirical_bernstein", "wsr_betting"):
            care_res = fit_care_2d_ltt_fst(
                om_cal,
                hallucination_entities=hall_cal_ents,
                stratum="ragtruth_omission",
                alpha_omission=0.15,
                delta=0.05,
                bound_method=bm,  # type: ignore[arg-type]
            )
            if care_res.state == "CERTIFIED" and care_res.tau_imp is not None and care_res.gamma_ncov is not None:
                bound_stats[bm]["p_fire"] += 1
                l_te, s_te = evaluate_care_thresholds(om_tst, care_res.tau_imp, care_res.gamma_ncov)
                bound_stats[bm]["losses"].append(l_te)
                bound_stats[bm]["surfs"].append(s_te)

        hp = fit_pac_mondrian_fail(rag_p_all[hall_cal_idx], rag_y_all[hall_cal_idx], stratum="ragtruth", alpha=0.10, delta=0.05)
        vs, _ = apply_3way_policy(rag_p_all[hall_tst_idx], tau_pass=hp.tau_pass)
        ap = np.array([v == "AUTO_PASS" for v in vs], dtype=bool)
        hall_cov.append(float(np.mean(ap)))
        if hp.tau_pass is not None:
            fm = rag_y_all[hall_tst_idx] == 1
            fnr = float(np.mean(ap[fm])) if np.any(fm) else 0.0
            hall_viol.append(1.0 if fnr > 0.10 else 0.0)

    bounds_summary: dict[str, Any] = {}
    for bm, d in bound_stats.items():
        bounds_summary[bm] = {
            "p_fire": round(d["p_fire"] / 100.0, 4),
            "mean_realized_omission_loss_given_fire": round(float(np.mean(d["losses"])), 4) if d["losses"] else None,
            "mean_surfacing_burden_given_fire": round(float(np.mean(d["surfs"])), 4) if d["surfs"] else None,
        }

    wsr_s = bounds_summary["wsr_betting"]
    mean_om_loss = wsr_s["mean_realized_omission_loss_given_fire"]
    mean_surf = wsr_s["mean_surfacing_burden_given_fire"]
    p_fire_om = int(round(wsr_s["p_fire"] * 100))
    mean_hall_viol = round(float(np.mean(hall_viol)), 4) if hall_viol else None

    gate_f1 = bool(rev_paired_acc >= 0.80 and rev_rec >= 0.75 and rev_far <= 0.10)
    gate_f2 = bool(
        p_fire_om > 0
        and mean_om_loss is not None
        and mean_om_loss <= 0.15
        and mean_surf is not None
        and mean_surf <= 0.25
        and (mean_hall_viol is None or mean_hall_viol <= 0.10)
    )
    gate_f3 = bool(runner.peak_gb <= 2.2)

    report: dict[str, Any] = {
        "phase": "v0.6.0a_phase7a_reverse_omission_and_care_2d",
        "alpha_spent": 0.0,
        "device": f"cuda:0:{runner.device_name}:bf16",
        "peak_vram_gb": round(runner.peak_gb, 4),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "benchmark1_clinical_twins": {
            "n_paired_twins": len(OMISSION_TWINS),
            "n_clean_controls": len(CLEAN_CONTROLS),
            "forward_only_baseline": {
                "paired_discrimination_acc": round(fwd_paired_acc, 4),
                "auroc": fwd_auroc,
                "recall_at_le_10pct_far": fwd_rec,
                "observed_far": fwd_far,
            },
            "reverse_pass_medjudge": {
                "paired_discrimination_acc": round(rev_paired_acc, 4),
                "auroc": rev_auroc,
                "recall_at_le_10pct_far": rev_rec,
                "observed_far": rev_far,
                "threshold": rev_thr,
                "by_category": by_cat,
            },
        },
        "benchmark2_real_text_care_2d": {
            "n_deletion_twin_docs": len(care_docs),
            "n_reverse_pairs_scored": len(del_pairs),
            "n_resplits": 100,
            "alpha_omission": 0.15,
            "delta": 0.05,
            "raw_pareto_top5": pareto_top5,
            "by_bound_method": bounds_summary,
            "disjoint_halluc_mean_auto_pass_cov": round(float(np.mean(hall_cov)), 4) if hall_cov else None,
            "disjoint_halluc_cond_violation_given_fire": mean_hall_viol,
        },
        "kill_gates": {
            "F1_presence_vs_absence": {"passed": gate_f1, "rev_paired_acc": round(rev_paired_acc, 4), "rev_recall_at_10far": rev_rec, "far": rev_far},
            "F2_care_2d_calibration": {"passed": gate_f2, "p_fire": round(p_fire_om / 100.0, 4), "mean_loss": mean_om_loss, "mean_surf": mean_surf, "halluc_viol": mean_hall_viol},
            "F3_compute_and_zero_torch": {"passed": gate_f3, "peak_vram_gb": round(runner.peak_gb, 4)},
        },
    }
    assert_public_safe_report(report)
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"Saved {REPORT_OUT} | sha256={_sha256_file(REPORT_OUT)} | "
        f"peak_vram={runner.peak_gb:.4f}GB | F1={gate_f1} F2={gate_f2} F3={gate_f3}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
