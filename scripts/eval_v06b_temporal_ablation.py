"""Phase 7B (MedJudge-S1 v0.6.0): Gate F2 entity-disjoint closure + temporal ledger ablation.

Strict Guardrails:
  - ZERO confirmatory peeking (alpha_spent = 0.000).
  - Uses entity-disjoint d_val_g2 clean PASS RAGTruth deletion twins (190 entities, 0 overlap)
    for CARE 2D LTT-FST calibration, keeping intact d_tau_v03_2 RAGTruth (232 entities,
    n=1,380, 124 FAILs) strictly disjoint for the hallucination gate!
  - GPU-enforced ONLY for uncached d_val_g2 reverse deletion twin pairs (RTX 3050, bf16, bs=16).
  - temporal_ledger.py runs 100% deterministic CPU Python (<2 ms/chart, zero torch).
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
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification

from medjudge.audit.manifest import assert_public_safe_report
from medjudge.audit.omission import build_reverse_premise
from medjudge.audit.safety_extractor import extract_safety_propositions
from medjudge.calibration.care_omission import (
    CareOmissionDoc,
    evaluate_care_thresholds,
    fit_care_2d_ltt_fst,
)
from medjudge.calibration.certify_v04 import apply_3way_policy, fit_pac_mondrian_fail
from medjudge.symbolic.temporal_ledger import (
    audit_temporal_consistency,
    check_document_currency,
)
from medjudge.tier1.calibration import apply_temperature, softmax
from medjudge.tier1.runtime import HFTokenizerAdapter
from medjudge.windowing.decomposer import split_clinical_sentences
from tests.temporal_benchmark_bank import (
    CURRENCY_CASES,
    SUPERSEDED_PROGRESSIONS,
    TEMPORAL_AMBIGUITIES,
    TEMPORAL_CONFLICTS,
)

MERGED_DIR = Path("artifacts/v03_models/v032_best_merged_fp32")
TOKENIZER_PATH = MERGED_DIR / "tokenizer.json"
V032_BUNDLE_PATH = Path("artifacts/v03_dev/v03_2_calibration_bundle.json")
PREP_CACHE_DIR = Path("artifacts/v04_prep/_cache")
V06_CACHE_DIR = Path("artifacts/v06_dev/_cache")
F2_REPORT_PATH = Path("artifacts/v06_dev/v06a_omission_ablation_report.json")
TEMP_REPORT_OUT = Path("artifacts/v06_dev/v06b_temporal_ablation_report.json")

D_VAL_G2_PATH = Path("data/processed_g2_tier_a/d_val_g2.jsonl")
D_TAU_PATH = Path("data/v03_train/d_tau_v03_2.jsonl")

MAX_LEN = 512
BATCH_SIZE = 16
SEED = 20260602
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


def _content_words(text: str) -> set[str]:
    stop = {"that", "this", "with", "from", "were", "have", "been", "they", "their", "which", "about", "there", "also", "more", "than", "into", "when", "what"}
    return {w for w in _WORD_RE.findall(text.lower()) if w not in stop}


def _parse_g2_text(text: str) -> tuple[str, str]:
    m = _G2_TEXT_RE.search(text)
    if not m:
        return "", text.strip()
    return m.group(1).strip(), m.group(2).strip()


def _encode_pair_safe(tok: HFTokenizerAdapter, premise: str, hypothesis: str, max_len: int) -> Any:
    raw = tok._tok  # noqa: SLF001
    raw.no_padding()
    try:
        raw.enable_truncation(max_length=max_len, strategy="only_first")
        return raw.encode(premise, hypothesis)
    except Exception:  # noqa: BLE001
        raw.enable_truncation(max_length=max_len, strategy="longest_first")
        return raw.encode(premise, hypothesis)


def _gpu_infer_cached(cache_name: str, pairs: list[tuple[str, str]], tok: HFTokenizerAdapter) -> tuple[np.ndarray, float]:
    V06_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cp = V06_CACHE_DIR / f"{cache_name}_logits.npz"
    if cp.exists():
        arr = np.load(cp)["logits"]
        if arr.shape == (len(pairs), 3):
            print(f"[v06 cache hit] {cache_name}: shape={arr.shape}", flush=True)
            return arr.astype(np.float64), 0.0

    assert torch.cuda.is_available(), "GPU required for uncached Phase 7B reverse deletion twins!"
    torch.set_num_threads(4)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(MERGED_DIR),
        num_labels=3,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to("cuda:0")
    model.eval()
    torch.cuda.reset_peak_memory_stats(0)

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
    peak_gb = round(float(torch.cuda.max_memory_allocated(0) / 1e9), 4)
    print(f"  {cache_name}: done {n} in {time.perf_counter() - t0:.1f}s | peak_vram={peak_gb}GB", flush=True)
    np.savez_compressed(cp, logits=out.astype(np.float32))
    return out, peak_gb


def _build_val_deletion_twins(
    tok: HFTokenizerAdapter,
    *,
    salient_only: bool,
    max_docs: int = 240,
) -> tuple[list[dict[str, Any]], list[tuple[str, str]], list[tuple[int, int]]]:
    docs_meta: list[dict[str, Any]] = []
    pairs: list[tuple[str, str]] = []
    slices: list[tuple[int, int]] = []
    for line in D_VAL_G2_PATH.open("r", encoding="utf-8"):
        if not line.strip():
            continue
        o = json.loads(line)
        if str(o.get("dataset_name")) != "ragtruth" or str(o.get("label")).upper() != "PASS":
            continue
        ref, summ = _parse_g2_text(str(o.get("text", "")))
        summ_sents = [s[0].strip() for s in split_clinical_sentences(summ) if len(s[0].strip()) >= 15]
        if len(summ_sents) < 2:
            continue
        props = extract_safety_propositions(ref, top_k=8).propositions
        if len(props) < 2:
            continue
        chosen_idx = None
        chosen_del: list[int] = []
        for pi, prop in enumerate(props):
            if salient_only and prop.p_imp < 0.35:
                continue
            pw = _content_words(prop.text)
            if len(pw) < 3:
                continue
            cov_s = [si for si, st in enumerate(summ_sents) if len(_content_words(st) & pw) / float(len(pw)) >= 0.40]
            if not cov_s or len(cov_s) >= len(summ_sents):
                continue
            rem = " ".join(st for si, st in enumerate(summ_sents) if si not in cov_s)
            if len(_content_words(rem) & pw) / float(len(pw)) < 0.25:
                chosen_idx = pi
                chosen_del = cov_s
                break
        if chosen_idx is None:
            continue
        del_summ = " ".join(st for si, st in enumerate(summ_sents) if si not in chosen_del)
        sk = len(pairs)
        for prop in props:
            pairs.append((build_reverse_premise(del_summ, prop.text, tok, max_pair_tokens=MAX_LEN), prop.text))
        ek = len(pairs)
        is_om = np.zeros(len(props), dtype=np.int64)
        is_om[chosen_idx] = 1
        docs_meta.append(
            {
                "doc_id": str(o["record_id"]),
                "entity_id": str(o.get("entity_id") or o["record_id"]),
                "p_imp": np.array([p.p_imp for p in props], dtype=np.float64),
                "is_omitted": is_om,
                "n_source_sentences": max(len(props), len(split_clinical_sentences(ref))),
            }
        )
        slices.append((sk, ek))
        if len(docs_meta) >= max_docs:
            break
    return docs_meta, pairs, slices


def _run_care_resplits(
    docs: list[CareOmissionDoc],
    tau_grid: list[float],
    *,
    seed: int = SEED,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    ents = sorted({d.entity_id for d in docs})
    out: dict[str, Any] = {}
    for bm in ("hoeffding", "empirical_bernstein", "wsr_betting"):
        fired = 0
        losses: list[float] = []
        surfs: list[float] = []
        for _ in range(100):
            perm = rng.permutation(len(ents))
            half = len(ents) // 2
            cal_e = {ents[j] for j in perm[:half]}
            tst_e = {ents[j] for j in perm[half:]}
            d_cal = [d for d in docs if d.entity_id in cal_e]
            d_tst = [d for d in docs if d.entity_id in tst_e]
            res = fit_care_2d_ltt_fst(
                d_cal,
                hallucination_entities=tst_e,
                stratum="val_ragtruth_omission",
                alpha_omission=0.15,
                delta=0.05,
                tau_grid=tau_grid,
                bound_method=bm,  # type: ignore[arg-type]
            )
            if res.state == "CERTIFIED" and res.tau_imp is not None and res.gamma_ncov is not None:
                fired += 1
                l_t, s_t = evaluate_care_thresholds(d_tst, res.tau_imp, res.gamma_ncov)
                losses.append(l_t)
                surfs.append(s_t)
        out[bm] = {
            "p_fire": round(fired / 100.0, 4),
            "mean_realized_loss_given_fire": round(float(np.mean(losses)), 4) if losses else None,
            "mean_surfacing_burden_given_fire": round(float(np.mean(surfs)), 4) if surfs else None,
        }
    return out


def main() -> int:
    t0 = time.perf_counter()
    scalar_t = float(json.loads(V032_BUNDLE_PATH.read_text(encoding="utf-8"))["scalar_T"])
    tok = HFTokenizerAdapter(TOKENIZER_PATH)

    # Assert strict entity disjointness between d_val_g2 RAGTruth and d_tau_v03_2 RAGTruth
    d_tau_all = [json.loads(line) for line in D_TAU_PATH.open("r", encoding="utf-8") if line.strip()]
    tau_rag_idx = [i for i, r in enumerate(d_tau_all) if str(r.get("corpus")) == "ragtruth"]
    tau_rag_rows = [d_tau_all[i] for i in tau_rag_idx]
    tau_rag_ents = {str(r["entity_id"]) for r in tau_rag_rows}

    val_rag_ents = {
        str(json.loads(line).get("entity_id"))
        for line in D_VAL_G2_PATH.open("r", encoding="utf-8")
        if line.strip() and str(json.loads(line).get("dataset_name")) == "ragtruth"
    }
    assert val_rag_ents.isdisjoint(tau_rag_ents), "Entity overlap detected between d_val_g2 and d_tau_v03_2!"

    # -----------------------------------------------------------------------
    # Step 1: Close Gate F2 (entity-disjoint d_val_g2 salient vs unfiltered)
    # -----------------------------------------------------------------------
    sal_meta, sal_pairs, sal_slices = _build_val_deletion_twins(tok, salient_only=True, max_docs=240)
    unf_meta, unf_pairs, unf_slices = _build_val_deletion_twins(tok, salient_only=False, max_docs=240)
    lg_sal, peak1 = _gpu_infer_cached("val_rag_salient_del_reverse", sal_pairs, tok)
    lg_unf, peak2 = _gpu_infer_cached("val_rag_unfiltered_del_reverse", unf_pairs, tok)
    peak_vram = max(peak1, peak2)

    p_sal = softmax(apply_temperature(lg_sal, scalar_t))
    p_unf = softmax(apply_temperature(lg_unf, scalar_t))
    sal_docs = [
        CareOmissionDoc(
            doc_id=m["doc_id"],
            entity_id=m["entity_id"],
            p_imp=m["p_imp"],
            p_ncov=np.clip(1.0 - p_sal[sk:ek, 0], 0.0, 1.0),
            is_omitted=m["is_omitted"],
            n_source_sentences=m["n_source_sentences"],
        )
        for m, (sk, ek) in zip(sal_meta, sal_slices, strict=True)
    ]
    unf_docs = [
        CareOmissionDoc(
            doc_id=m["doc_id"],
            entity_id=m["entity_id"],
            p_imp=m["p_imp"],
            p_ncov=np.clip(1.0 - p_unf[sk:ek, 0], 0.0, 1.0),
            is_omitted=m["is_omitted"],
            n_source_sentences=m["n_source_sentences"],
        )
        for m, (sk, ek) in zip(unf_meta, unf_slices, strict=True)
    ]

    sal_res = _run_care_resplits(sal_docs, [0.35, 0.45, 0.50, 0.60, 0.70, 0.80], seed=SEED)
    unf_res = _run_care_resplits(unf_docs, [0.25, 0.35, 0.45, 0.50, 0.60, 0.70, 0.80], seed=SEED + 1)

    # Intact disjoint hallucination gate on FULL d_tau_v03_2 RAGTruth (n=1,380, 124 FAILs, 0 overlap with d_val_g2)
    lg_tau_all = np.load(PREP_CACHE_DIR / "d_tau_v03_2_logits.npz")["logits"].astype(np.float64)
    p_tau_rag = softmax(apply_temperature(lg_tau_all[tau_rag_idx], scalar_t))
    y_tau_rag = np.array([int(r["label"]) for r in tau_rag_rows], dtype=np.int64)
    rng_h = np.random.default_rng(SEED)
    t_ents = sorted(tau_rag_ents)
    h_viols: list[float] = []
    h_covs: list[float] = []
    for _ in range(100):
        perm = rng_h.permutation(len(t_ents))
        half = len(t_ents) // 2
        ce = {t_ents[j] for j in perm[:half]}
        ci = [i for i, r in enumerate(tau_rag_rows) if str(r["entity_id"]) in ce]
        ti = [i for i, r in enumerate(tau_rag_rows) if str(r["entity_id"]) not in ce]
        hp = fit_pac_mondrian_fail(p_tau_rag[ci], y_tau_rag[ci], stratum="ragtruth", alpha=0.10, delta=0.05)
        vs, _ = apply_3way_policy(p_tau_rag[ti], tau_pass=hp.tau_pass)
        ap = np.array([v == "AUTO_PASS" for v in vs], dtype=bool)
        h_covs.append(float(np.mean(ap)))
        if hp.tau_pass is not None:
            fm = y_tau_rag[ti] == 1
            fnr = float(np.mean(ap[fm])) if np.any(fm) else 0.0
            h_viols.append(1.0 if fnr > 0.10 else 0.0)
    halluc_summary = {
        "n_cal_pool": len(tau_rag_rows),
        "n_fail_pool": int(np.sum(y_tau_rag == 1)),
        "entity_overlap_with_omission_pool": 0,
        "mean_auto_pass_cov": round(float(np.mean(h_covs)), 4),
        "cond_violation_given_fire": round(float(np.mean(h_viols)), 4) if h_viols else None,
    }

    wsr_sal = sal_res["wsr_betting"]
    gate_f2_passed = bool(
        wsr_sal["p_fire"] >= 0.85
        and (wsr_sal["mean_realized_loss_given_fire"] or 1.0) <= 0.15
        and (wsr_sal["mean_surfacing_burden_given_fire"] or 1.0) <= 0.25
        and (halluc_summary["cond_violation_given_fire"] or 0.0) <= 0.10
    )

    f2_rep = json.loads(F2_REPORT_PATH.read_text(encoding="utf-8"))
    f2_rep["benchmark2_entity_disjoint_val_g2"] = {
        "n_salient_docs": len(sal_docs),
        "n_unfiltered_docs": len(unf_docs),
        "entity_overlap_val_vs_tau": 0,
        "salient_scope_p_imp_ge_035": sal_res,
        "unfiltered_scope_tau_ge_025": unf_res,
        "intact_disjoint_halluc_d_tau_ragtruth": halluc_summary,
    }
    f2_rep["kill_gates"]["F2_care_2d_calibration"] = {
        "passed": gate_f2_passed,
        "scope": "salient_p_imp_ge_035_wsr_betting",
        "p_fire": wsr_sal["p_fire"],
        "mean_loss": wsr_sal["mean_realized_loss_given_fire"],
        "mean_surf": wsr_sal["mean_surfacing_burden_given_fire"],
        "halluc_viol": halluc_summary["cond_violation_given_fire"],
    }
    f2_rep["peak_vram_gb"] = max(float(f2_rep.get("peak_vram_gb", 0.0)), peak_vram)
    assert_public_safe_report(f2_rep)
    F2_REPORT_PATH.write_text(json.dumps(f2_rep, indent=2), encoding="utf-8")

    # -----------------------------------------------------------------------
    # Step 3: Temporal Ledger Benchmark (55 cases) + d_val_g2 Clean FPR Gate
    # -----------------------------------------------------------------------
    tp = sum(1 for c in TEMPORAL_CONFLICTS if audit_temporal_consistency(c["ref"], c["cand"]).verdict == "TEMPORAL_CONFLICT")
    fp_sup = sum(1 for c in SUPERSEDED_PROGRESSIONS if audit_temporal_consistency(c["ref"], c["cand"]).severity == "HARD_VIOLATION")
    fp_amb = sum(1 for c in TEMPORAL_AMBIGUITIES if audit_temporal_consistency(c["ref"], c["cand"]).severity == "HARD_VIOLATION")
    amb_hit = sum(1 for c in TEMPORAL_AMBIGUITIES if audit_temporal_consistency(c["ref"], c["cand"]).verdict == "TEMPORAL_AMBIGUITY")
    cur_ok = sum(1 for c in CURRENCY_CASES if check_document_currency(c["query_date"], c["record"]).verdict == c["expected"])
    cur_false_in_force = sum(
        1 for c in CURRENCY_CASES
        if c["expected"] == "UNVERIFIED_REGISTRY_GAP"
        and check_document_currency(c["query_date"], c["record"]).verdict == "IN_FORCE"
    )
    conf_rec = tp / len(TEMPORAL_CONFLICTS)
    conf_prec = tp / max(1, tp + fp_sup + fp_amb)
    sup_fpr = fp_sup / len(SUPERSEDED_PROGRESSIONS)
    cur_acc = cur_ok / len(CURRENCY_CASES)

    # Real-world clean FPR on d_val_g2 (200 EI + 200 RAGTruth)
    val_rows: list[tuple[str, str, str]] = []
    for ds in ("evidence-inference", "ragtruth"):
        raw_ds = []
        for line in D_VAL_G2_PATH.open("r", encoding="utf-8"):
            if not line.strip():
                continue
            o = json.loads(line)
            if str(o.get("dataset_name")) != ds:
                continue
            ref, cand = _parse_g2_text(str(o.get("text", "")))
            raw_ds.append((ref, cand, str(o["label"]).upper()))
        rng_d = np.random.default_rng(20260401)
        by_l: dict[str, list[tuple[str, str, str]]] = {"PASS": [], "FAIL": [], "UNKNOWN": []}
        for r in raw_ds:
            by_l[r[2]].append(r)
        tot = len(raw_ds)
        qs = {k: int(round(200 * len(by_l[k]) / tot)) for k in ("PASS", "FAIL", "UNKNOWN")}
        diff = 200 - sum(qs.values())
        if diff != 0:
            qs[max(("PASS", "FAIL", "UNKNOWN"), key=lambda k: len(by_l[k]))] += diff
        for k in ("PASS", "FAIL", "UNKNOWN"):
            grp = by_l[k]
            for j in sorted(rng_d.choice(len(grp), size=min(qs[k], len(grp)), replace=False).tolist()):
                val_rows.append(grp[j])

    n_pass = sum(1 for _, _, lbl in val_rows if lbl == "PASS")
    pass_hard = sum(1 for ref, cand, lbl in val_rows if lbl == "PASS" and audit_temporal_consistency(ref, cand).severity == "HARD_VIOLATION")
    pass_adv = sum(1 for ref, cand, lbl in val_rows if lbl == "PASS" and audit_temporal_consistency(ref, cand).severity == "ADVISORY_FLAG")
    fail_hard = sum(1 for ref, cand, lbl in val_rows if lbl == "FAIL" and audit_temporal_consistency(ref, cand).severity == "HARD_VIOLATION")
    real_pass_hard_fpr = pass_hard / max(1, n_pass)

    temp_rep: dict[str, Any] = {
        "phase": "v0.6.0b_phase7b_temporal_ledger_and_currency",
        "alpha_spent": 0.0,
        "cpu_only": True,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "synthetic_benchmark_55": {
            "n_conflicts": len(TEMPORAL_CONFLICTS),
            "n_superseded": len(SUPERSEDED_PROGRESSIONS),
            "n_ambiguities": len(TEMPORAL_AMBIGUITIES),
            "n_currency": len(CURRENCY_CASES),
            "conflict_tp": tp,
            "conflict_precision": round(conf_prec, 4),
            "conflict_recall": round(conf_rec, 4),
            "superseded_false_fail_rate": round(sup_fpr, 4),
            "ambiguity_detection_rate": round(amb_hit / len(TEMPORAL_AMBIGUITIES), 4),
            "ambiguity_hard_fp": fp_amb,
            "currency_accuracy": round(cur_acc, 4),
            "currency_false_in_force_on_missing": cur_false_in_force,
        },
        "d_val_g2_400_real_world": {
            "n_total": len(val_rows),
            "n_pass": n_pass,
            "pass_hard_violation_count": pass_hard,
            "pass_hard_violation_fpr": round(real_pass_hard_fpr, 4),
            "pass_advisory_flag_count": pass_adv,
            "fail_hard_violation_count": fail_hard,
        },
        "kill_gates": {
            "G1_conflict_prec_rec": {"passed": bool(conf_prec >= 0.85 and conf_rec >= 0.75), "precision": round(conf_prec, 4), "recall": round(conf_rec, 4)},
            "G2_superseded_and_currency": {"passed": bool(sup_fpr <= 0.10 and cur_acc >= 0.90 and cur_false_in_force == 0), "sup_fpr": round(sup_fpr, 4), "cur_acc": round(cur_acc, 4)},
            "G3_real_world_clean_fpr": {"passed": bool(real_pass_hard_fpr <= 0.01), "pass_hard_fpr": round(real_pass_hard_fpr, 4)},
        },
    }
    assert_public_safe_report(temp_rep)
    TEMP_REPORT_OUT.write_text(json.dumps(temp_rep, indent=2), encoding="utf-8")
    print(
        f"Saved {TEMP_REPORT_OUT} | sha256={_sha256_file(TEMP_REPORT_OUT)} | "
        f"F2={gate_f2_passed} G1={temp_rep['kill_gates']['G1_conflict_prec_rec']['passed']} "
        f"G2={temp_rep['kill_gates']['G2_superseded_and_currency']['passed']} "
        f"G3={temp_rep['kill_gates']['G3_real_world_clean_fpr']['passed']} | peak_vram={peak_vram}GB",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
