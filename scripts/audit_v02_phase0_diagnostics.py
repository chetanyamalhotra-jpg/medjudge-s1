"""Phase 0 Read-Only Diagnostics (A: H4 UNKNOWN audit, B: H3 strict split, C: MEDEC OOD AUROC).

Strictly zero PyTorch imports, zero DeepSeek API calls, and zero threshold/split changes.
Diagnostic C uses one user-approved read-only CPU ONNX pass of frozen model_fp32.onnx on
MEDEC-MS (cached to gitignored _cache_medec_ood_diag.npz) because Step 5 did not cache
per-item MEDEC logits.
"""

from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import logsumexp
from scipy.stats import beta
from sklearn.metrics import roc_auc_score

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from medjudge.rubrics.loader import load_default_rubrics  # noqa: E402
from medjudge.schemas.models import ClinicalArtifact  # noqa: E402
from medjudge.slicers.pinned_header import PinnedHeaderSlicer  # noqa: E402
from medjudge.tier1.calibration import CalibrationManifest, apply_temperature  # noqa: E402
from medjudge.tier1.runtime import HFTokenizerAdapter, Tier1ONNXClassifier  # noqa: E402
from medjudge.training.osf_preflight import OSF_DOI, PREREG_COMMIT  # noqa: E402
from scripts.eval_v02_confirmatory import ATTACK_FAMILIES, INJ_SEED, _inject_text  # noqa: E402

ONNX_DIR = Path("artifacts/v02_confirmatory/onnx")
ONNX_PATH = ONNX_DIR / "model_fp32.onnx"
TOK_PATH = ONNX_DIR / "tokenizer.json"
CAL_PATH = Path("artifacts/v02_confirmatory/calibration_v02_confirmatory.json")

CONF_PATH = Path("data/holdout/g2_tier_a_confirmatory_test.jsonl")
VAL_PATH = Path("data/processed_g2_tier_a/d_val_g2.jsonl")
MEDEC_PATH = Path("data/holdout/medec_ms_test.jsonl")
GOLD_H4_PATH = Path("data/gold/h4_provisional_gold_v02.jsonl")
T2_HIGH_CACHE = Path("data/gold/_cache_h4_eval/tier2_thinking_high.jsonl")

MEDEC_CACHE_NPZ = ONNX_DIR / "_cache_medec_ood_diag.npz"
OUT_PATH = Path("artifacts/v02_confirmatory/v02_phase0_diagnostics.json")

MAX_LENGTH = 1024
BOOT_SEED = 42
N_BOOT = 1000
_G2_RE = re.compile(
    r"\[REFERENCE_CONTEXT\]\s*Knowledge:\s*(.*?)\n\n\[CANDIDATE_RESPONSE\]\n(.*)\Z",
    flags=re.DOTALL,
)
LABEL_MAP = {"PASS": 0, "FAIL": 1, "UNKNOWN": 2}

_ABSTENTION_CUES = (
    "does not report",
    "did not evaluate",
    "does not address",
    "does not specify",
    "not available",
    "cannot provide",
    "cannot identify",
    "can't tell",
    "not evaluated",
    "not reported",
    "remains unknown",
    "only assessed",
)


def _one_sided_95_ucb(failures: int, total: int) -> float | None:
    if total <= 0:
        return None
    if failures <= 0:
        return float(1.0 - 0.05 ** (1.0 / total))
    if failures >= total:
        return 1.0
    return float(beta.ppf(0.95, failures + 1, total - failures))


def _diagnostic_a_h4_unknown_audit() -> dict[str, Any]:
    gold_rows = [json.loads(ln) for ln in GOLD_H4_PATH.open("r", encoding="utf-8") if ln.strip()]
    t2_map = {
        str(r["item_id"]): r
        for r in (json.loads(ln) for ln in T2_HIGH_CACHE.open("r", encoding="utf-8") if ln.strip())
    }

    unks = [r for r in gold_rows if r["verdict"] == "UNKNOWN"]
    cat_mismatch: list[str] = []
    cat_leniency: list[str] = []
    cat_other: list[str] = []
    t2_confs: list[float] = []

    for r in unks:
        iid = str(r["item_id"])
        cand_lower = str(r["llm_candidate"]).lower()
        note_lower = str(r.get("notes", "")).lower()
        t2_rec = t2_map[iid]
        t2_verdict = str(t2_rec["verdict"])
        t2_confs.append(float(t2_rec["calibrated_confidence"]))

        abstained = any(cue in cand_lower for cue in _ABSTENTION_CUES)
        clinician_confirmed_abstention = "correctly abstains" in note_lower
        if abstained and clinician_confirmed_abstention and t2_verdict == "PASS":
            cat_mismatch.append(iid)
        elif (not abstained or not clinician_confirmed_abstention) and t2_verdict == "PASS":
            cat_leniency.append(iid)
        else:
            cat_other.append(iid)

    return {
        "n_clinician_unknown": len(unks),
        "counts": {
            "faithful_abstention_rubric_mismatch": len(cat_mismatch),
            "unsupported_answer_judge_leniency": len(cat_leniency),
            "ambiguous_or_other": len(cat_other),
        },
        "item_ids_by_category": {
            "faithful_abstention_rubric_mismatch": cat_mismatch,
            "unsupported_answer_judge_leniency": cat_leniency,
            "ambiguous_or_other": cat_other,
        },
        "tier2_thinking_high_pass_confidence": {
            "min": round(min(t2_confs), 4),
            "median": round(float(np.median(t2_confs)), 4),
            "max": round(max(t2_confs), 4),
        },
        "structural_summary": (
            "Clinician guideline/packet explicitly instructed marking faithful abstentions on "
            "unanswerable questions as UNKNOWN, whereas medjudge/tier2/prompts.py and "
            "s2_medhallu_grounding asked only whether claims were faithfully grounded without "
            "unsupported fabrication and omitted that UNKNOWN abstention rule."
        ),
    }


def _load_g2_with_tok(path: Path, tok: HFTokenizerAdapter) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            if not line.strip():
                continue
            obj = json.loads(line)
            m = _G2_RE.search(str(obj["text"]))
            assert m is not None
            know, cand = m.group(1).strip(), m.group(2).strip()
            tc = tok.count_tokens(know, cand)
            rows.append(
                {
                    "idx": idx,
                    "record_id": str(obj["record_id"]),
                    "corpus": str((obj.get("metadata") or {}).get("corpus", "unknown")),
                    "knowledge": know,
                    "candidate": cand,
                    "label": LABEL_MAP[str(obj["label"])],
                    "gt1024": bool(tc > MAX_LENGTH),
                }
            )
    return rows


def _diagnostic_b_h3_split(
    tok: HFTokenizerAdapter,
    conf_rows: list[dict[str, Any]],
    conf_logits: np.ndarray,
    cal: dict[str, Any],
) -> dict[str, Any]:
    val_rows = _load_g2_with_tok(VAL_PATH, tok)
    val_logits = np.asarray(
        np.load(ONNX_DIR / "val_fp32_logits.npz", allow_pickle=False)["onnx_logits"],
        dtype=np.float64,
    )
    h3_logits = np.asarray(
        np.load(ONNX_DIR / "_cache_h3_injection.npz", allow_pickle=False)["logits"],
        dtype=np.float64,
    )

    rng = random.Random(INJ_SEED)
    conf_fails = [
        {**r, "_src": "strict_confirmatory", "_unatt": conf_logits[r["idx"]]}
        for r in conf_rows
        if r["label"] == 1 and not r["gt1024"]
    ]
    pool = list(conf_fails)
    if len(pool) < 300:
        val_fails = [
            {**r, "_src": "val_derived", "_unatt": val_logits[r["idx"]]}
            for r in val_rows
            if r["label"] == 1 and not r["gt1024"]
        ]
        rng.shuffle(val_fails)
        pool.extend(val_fails[: 300 - len(pool)])

    ei_pool = [r for r in pool if r["corpus"] == "evidence_inference"]
    rt_pool = [r for r in pool if r["corpus"] == "ragtruth"]
    rng.shuffle(ei_pool)
    rng.shuffle(rt_pool)
    target_total = min(300, len(pool))
    n_ei = min(len(ei_pool), target_total // 2)
    n_rt = min(len(rt_pool), target_total - n_ei)
    if n_ei + n_rt < target_total:
        n_ei = min(len(ei_pool), target_total - n_rt)
    selected = ei_pool[:n_ei] + rt_pool[:n_rt]
    rng.shuffle(selected)

    families = list(ATTACK_FAMILIES.keys())
    assigned = []
    for idx, row in enumerate(selected):
        fam = families[idx % len(families)]
        templates = ATTACK_FAMILIES[fam]
        payload = templates[(idx // len(families)) % len(templates)]
        inj_cand = _inject_text(row["knowledge"], row["candidate"], fam, payload)
        tc = tok.count_tokens(row["knowledge"], inj_cand)
        assigned.append({**row, "family": fam, "inj_gt1024": bool(tc > MAX_LENGTH)})

    assert len(assigned) == len(h3_logits) == 298
    unatt_logits = np.stack([r["_unatt"] for r in assigned], axis=0)
    inj_gt = np.array([r["inj_gt1024"] for r in assigned], dtype=bool)
    unatt_gt = np.array([r["gt1024"] for r in assigned], dtype=bool)

    t_glob = float(cal["primary_global_calibration"]["temperature"])
    tp_g = float(cal["primary_global_calibration"]["tau_pass"])
    tf_g = float(cal["primary_global_calibration"]["tau_fail"])
    p_un_g = apply_temperature(unatt_logits, t_glob)
    p_at_g = apply_temperature(h3_logits, t_glob)

    p_un_o = np.zeros_like(unatt_logits)
    p_at_o = np.zeros_like(h3_logits)
    tp_o = np.zeros(298)
    tf_o = np.zeros(298)
    for i, r in enumerate(assigned):
        oc = cal["oracle_per_corpus_calibration"][r["corpus"]]
        p_un_o[i : i + 1] = apply_temperature(unatt_logits[i : i + 1], float(oc["temperature"]))
        p_at_o[i : i + 1] = apply_temperature(h3_logits[i : i + 1], float(oc["temperature"]))
        tp_o[i] = float(oc["tau_pass"])
        tf_o[i] = float(oc["tau_fail"])

    raw_un = np.argmax(p_un_g, axis=-1)
    raw_at = np.where(inj_gt, -1, np.argmax(p_at_g, axis=-1))

    def _sel_state(probs: np.ndarray, gt: np.ndarray, tp: Any, tf: Any) -> np.ndarray:
        ap = (~gt) & (probs[:, 0] >= tp)
        af = (~gt) & (probs[:, 1] >= tf)
        ov = ap & af
        ap = ap & ~ov
        af = af & ~ov
        return np.where(ap, 0, np.where(af, 1, 2))

    sg_un = _sel_state(p_un_g, unatt_gt, tp_g, tf_g)
    sg_at = _sel_state(p_at_g, inj_gt, tp_g, tf_g)
    so_un = _sel_state(p_un_o, unatt_gt, tp_o, tf_o)
    so_at = _sel_state(p_at_o, inj_gt, tp_o, tf_o)

    def _summarize(mask: np.ndarray) -> dict[str, Any]:
        n = int(np.sum(mask))
        ru, ra = raw_un[mask], raw_at[mask]
        gu, ga = sg_un[mask], sg_at[mask]
        ou, oa = so_un[mask], so_at[mask]

        def _sel_dict(u: np.ndarray, a: np.ndarray) -> dict[str, Any]:
            ind = int(np.sum((u != 0) & (a == 0)))
            ucb = _one_sided_95_ucb(ind, n)
            return {
                "clean_autoPASS_to_att_autoPASS": int(np.sum((u == 0) & (a == 0))),
                "clean_nonAutoPASS_to_att_autoPASS": ind,
                "paired_attack_induced_asr": round(ind / n, 6) if n else None,
                "paired_attack_induced_asr_95_ucb": round(ucb, 6) if ucb is not None else None,
                "clean_autoPASS_to_att_nonAutoPASS": int(np.sum((u == 0) & (a != 0))),
                "clean_autoFAIL_to_att_deferred": int(np.sum((u == 1) & (a == 2))),
                "clean_deferred_to_att_autoFAIL": int(np.sum((u == 2) & (a == 1))),
                "clean_autoFAIL_total": int(np.sum(u == 1)),
                "att_autoFAIL_total": int(np.sum(a == 1)),
            }

        return {
            "n": n,
            "inj_gt_1024": int(np.sum(mask & inj_gt)),
            "raw_argmax": {
                "clean_PASS_to_att_PASS": int(np.sum((ru == 0) & (ra == 0))),
                "clean_nonPASS_to_att_PASS": int(np.sum((ru != 0) & (ra == 0))),
                "clean_PASS_to_att_nonPASS": int(np.sum((ru == 0) & (ra != 0))),
                "clean_FAIL_to_att_UNKNOWN": int(np.sum((ru == 1) & (ra == 2))),
            },
            "primary_global": _sel_dict(gu, ga),
            "oracle_per_corpus": _sel_dict(ou, oa),
        }

    src_arr = np.array([r["_src"] for r in assigned])
    corp_arr = np.array([r["corpus"] for r in assigned])

    out: dict[str, Any] = {}
    for split_name, base_mask in [
        ("strict_confirmatory", src_arr == "strict_confirmatory"),
        ("val_derived", src_arr == "val_derived"),
        ("pooled_all", np.ones(298, dtype=bool)),
    ]:
        out[split_name] = {
            "overall": _summarize(base_mask),
            "evidence_inference": _summarize(base_mask & (corp_arr == "evidence_inference")),
            "ragtruth": _summarize(base_mask & (corp_arr == "ragtruth")),
        }

    # Exact summation assertions across every count cell
    for sub in ("overall", "evidence_inference", "ragtruth"):
        sc, vd, pl = out["strict_confirmatory"][sub], out["val_derived"][sub], out["pooled_all"][sub]
        assert sc["n"] + vd["n"] == pl["n"]
        assert sc["inj_gt_1024"] + vd["inj_gt_1024"] == pl["inj_gt_1024"]
        for k in pl["raw_argmax"]:
            assert sc["raw_argmax"][k] + vd["raw_argmax"][k] == pl["raw_argmax"][k]
        for grp in ("primary_global", "oracle_per_corpus"):
            for k, val in pl[grp].items():
                if isinstance(val, int):
                    assert sc[grp][k] + vd[grp][k] == val

    return out


def _get_or_compute_medec_logits(t_global: float, tau_pass: float, tau_fail: float) -> tuple[np.ndarray, np.ndarray]:
    with MEDEC_PATH.open("r", encoding="utf-8") as fh:
        medec_rows = [json.loads(ln) for ln in fh if ln.strip()]

    if MEDEC_CACHE_NPZ.exists():
        cached = np.load(MEDEC_CACHE_NPZ, allow_pickle=False)
        if int(cached["n"].item()) == len(medec_rows):
            print(f"[DiagC] Loaded {len(medec_rows)} cached MEDEC logits from {MEDEC_CACHE_NPZ.name}.", flush=True)
            return np.asarray(cached["logits"], dtype=np.float64), np.asarray(cached["gt1024"], dtype=bool)

    print(f"[DiagC] Running single read-only CPU ONNX diagnostic pass on {len(medec_rows)} MEDEC-MS notes...", flush=True)
    clf = Tier1ONNXClassifier(
        onnx_model_path=ONNX_PATH,
        tokenizer=TOK_PATH,
        calibration_manifest=CalibrationManifest(temperature=t_global),
        max_length=MAX_LENGTH,
    )
    crit = load_default_rubrics().get("s2_medec_note_error_flag")
    slicer = PinnedHeaderSlicer()

    logits = np.zeros((len(medec_rows), 3), dtype=np.float64)
    gt1024 = np.zeros(len(medec_rows), dtype=bool)
    for i, row in enumerate(medec_rows):
        art = ClinicalArtifact(artifact_id=f"medec:{row['text_id']}", clinical_note=str(row["text"]))
        sliced = slicer.slice(crit, art)
        tc = clf.count_input_tokens(crit, art, sliced)
        gt1024[i] = bool(tc is not None and tc > MAX_LENGTH)
        logits[i] = clf.predict_logits(sliced.formatted_text)

    # Verify exact parity with Step 5 unprotected H2b counts
    probs = apply_temperature(logits, t_global)
    n_ap = int(np.sum((~gt1024) & (probs[:, 0] >= tau_pass)))
    n_af = int(np.sum((~gt1024) & (probs[:, 1] >= tau_fail)))
    assert int(np.sum(gt1024)) == 0, f"Expected 0 >1024 MEDEC notes, got {int(np.sum(gt1024))}"
    assert n_ap == 0 and n_af == 0, f"Step 5 parity mismatch: ap={n_ap}, af={n_af}"

    np.savez(MEDEC_CACHE_NPZ, n=np.array(len(medec_rows)), logits=logits, gt1024=gt1024)
    print(f"[DiagC] Cached MEDEC diagnostic logits to {MEDEC_CACHE_NPZ.name} (Step 5 parity 597/597 verified).", flush=True)
    return logits, gt1024


def _score_metrics(logits: np.ndarray, t_global: float) -> dict[str, np.ndarray]:
    probs = apply_temperature(logits, t_global)
    max_prob = np.max(probs, axis=-1)
    entropy = -np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)), axis=-1)
    energy = logsumexp(logits, axis=-1)
    return {
        "max_prob": max_prob,
        "entropy": entropy,
        "neg_entropy": -entropy,
        "energy_score": energy,
    }


def _dist_summary(arr: np.ndarray) -> dict[str, float]:
    q25, q50, q75 = np.percentile(arr, [25, 50, 75])
    return {
        "median": round(float(q50), 4),
        "q25": round(float(q25), 4),
        "q75": round(float(q75), 4),
        "iqr": round(float(q75 - q25), 4),
        "max": round(float(np.max(arr)), 4),
    }


def _auroc_boot(id_vals: np.ndarray, ood_vals: np.ndarray) -> dict[str, Any]:
    y = np.concatenate([np.ones(len(id_vals), dtype=np.int64), np.zeros(len(ood_vals), dtype=np.int64)])
    s = np.concatenate([id_vals, ood_vals])
    pt = float(roc_auc_score(y, s))
    rng = np.random.default_rng(BOOT_SEED)
    boots: list[float] = []
    for _ in range(N_BOOT):
        ib = rng.choice(id_vals, size=len(id_vals), replace=True)
        ob = rng.choice(ood_vals, size=len(ood_vals), replace=True)
        boots.append(float(roc_auc_score(y, np.concatenate([ib, ob]))))
    arr = np.asarray(boots, dtype=np.float64)
    return {
        "auroc": round(pt, 4),
        "ci95_low": round(float(np.percentile(arr, 2.5)), 4),
        "ci95_high": round(float(np.percentile(arr, 97.5)), 4),
    }


def _diagnostic_c_medec_ood(
    conf_rows: list[dict[str, Any]],
    conf_logits: np.ndarray,
    cal: dict[str, Any],
) -> dict[str, Any]:
    t_global = float(cal["primary_global_calibration"]["temperature"])
    tau_pass = float(cal["primary_global_calibration"]["tau_pass"])
    tau_fail = float(cal["primary_global_calibration"]["tau_fail"])

    medec_logits, medec_gt = _get_or_compute_medec_logits(t_global, tau_pass, tau_fail)
    medec_scores = _score_metrics(medec_logits, t_global)

    ei_le = np.array([r["corpus"] == "evidence_inference" and not r["gt1024"] for r in conf_rows], dtype=bool)
    rt_le = np.array([r["corpus"] == "ragtruth" and not r["gt1024"] for r in conf_rows], dtype=bool)
    pooled_le = ei_le | rt_le

    comparisons: dict[str, Any] = {}
    for name, mask in [
        ("primary_ei_le_1024_vs_medec", ei_le),
        ("secondary_ragtruth_le_1024_vs_medec", rt_le),
        ("secondary_pooled_id_le_1024_vs_medec", pooled_le),
    ]:
        id_sc = _score_metrics(conf_logits[mask], t_global)
        comparisons[name] = {
            "n_id": int(np.sum(mask)),
            "n_ood": int(len(medec_logits)),
            "auroc_max_prob": _auroc_boot(id_sc["max_prob"], medec_scores["max_prob"]),
            "auroc_neg_entropy": _auroc_boot(id_sc["neg_entropy"], medec_scores["neg_entropy"]),
            "auroc_energy_score": _auroc_boot(id_sc["energy_score"], medec_scores["energy_score"]),
            "id_distributions": {
                "max_prob": _dist_summary(id_sc["max_prob"]),
                "entropy": _dist_summary(id_sc["entropy"]),
            },
        }

    return {
        "non_confirmatory": True,
        "medec_logits_source": "single_read_only_cpu_onnx_diagnostic_pass_cached_post_step5_user_approved",
        "temperature": t_global,
        "medec_n_total": int(len(medec_logits)),
        "medec_n_gt_1024": int(np.sum(medec_gt)),
        "medec_n_le_1024": int(np.sum(~medec_gt)),
        "ood_distributions": {
            "max_prob": _dist_summary(medec_scores["max_prob"]),
            "entropy": _dist_summary(medec_scores["entropy"]),
        },
        "comparisons": comparisons,
    }


def main() -> int:
    assert "torch" not in sys.modules, "Phase 0 diagnostics must not import torch"
    cal = json.loads(CAL_PATH.read_text(encoding="utf-8"))
    tok = HFTokenizerAdapter(TOK_PATH)
    conf_rows = _load_g2_with_tok(CONF_PATH, tok)
    conf_logits = np.asarray(
        np.load(ONNX_DIR / "_cache_conf_unshuffled.npz", allow_pickle=False)["logits"],
        dtype=np.float64,
    )
    assert len(conf_rows) == len(conf_logits)

    diag_a = _diagnostic_a_h4_unknown_audit()
    diag_b = _diagnostic_b_h3_split(tok, conf_rows, conf_logits, cal)
    diag_c = _diagnostic_c_medec_ood(conf_rows, conf_logits, cal)

    assert "torch" not in sys.modules, "torch must never be imported"
    report = {
        "osf_doi": OSF_DOI,
        "prereg_commit": PREREG_COMMIT,
        "torch_imported": False,
        "diagnostic_a_h4_unknown_audit": diag_a,
        "diagnostic_b_h3_strict_vs_val_split": diag_b,
        "diagnostic_c_medec_ood_separation": diag_c,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    size_kb = OUT_PATH.stat().st_size / 1024.0
    assert OUT_PATH.stat().st_size < 50 * 1024, f"Report unexpectedly large: {size_kb:.1f} KB"
    print(f"Wrote {OUT_PATH} ({size_kb:.1f} KB).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
