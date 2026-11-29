"""Step 4: Unified 6-slice evaluation comparing BioClinical-ModernBERT (release) vs DeBERTa-v3 (ceiling)."""

from __future__ import annotations

import argparse
import csv
import gc
import io
import json
import random
import re
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
from peft import PeftModel
from sklearn.metrics import confusion_matrix, f1_score, recall_score, roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from medjudge.schemas.models import Verdict
from medjudge.training.env_guard import check_peak_vram_budget, validate_training_guardrails

MODERNBERT_BASE = "thomas-sounack/BioClinical-ModernBERT-base"
MODERNBERT_ADAPTER = Path("artifacts/v02_g2_modernbert_seed42")
MODERNBERT_WANLI_STAGE1 = "artifacts/v02_modernbert_wanli_nli"
MODERNBERT_WANLI_ADAPTER = Path("artifacts/v02_g2_modernbert_wanli_seed42")

DEBERTA_BASE = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
DEBERTA_ADAPTER = Path("artifacts/v02_g2_deberta_ceiling_seed42")

D_VAL_G2 = Path("data/processed_g2/d_val_g2.jsonl")
D_VAL_V1 = Path("data/processed/d_val.jsonl")
EI_ZIP = Path("data/raw/evidence_inference/master.zip")

SPAN_SIDECAR = Path("artifacts/v02_prep/g2_span_survival.json")
ANTI_PRIOR_JSON = Path("artifacts/v02_prep/ei_anti_prior_ids.json")
REPORT_OUT = Path("artifacts/v02_prep/g2_option_a_comparison.json")
WANLI_REPORT_OUT = Path("artifacts/v02_prep/g2_option1_wanli_comparison.json")

SEED = 42
EI_CAND_ONLY_BASELINE_AUROC = 0.6951
EI_EVIDENCE_GATE_AUROC = round(EI_CAND_ONLY_BASELINE_AUROC + 0.10, 4)

LABEL_MAP = {Verdict.PASS.value: 0, Verdict.FAIL.value: 1, Verdict.UNKNOWN.value: 2}
_G2_TEXT_RE = re.compile(
    r"\[REFERENCE_CONTEXT\]\s*Knowledge:\s*(.*?)\n\n\[CANDIDATE_RESPONSE\]\n(.*)\Z",
    flags=re.DOTALL,
)
_V1_MH_RE = re.compile(
    r"\[REFERENCE_CONTEXT\]\s*Question:\s*.*?\nKnowledge:\s*(.*?)\n\n\[CANDIDATE_RESPONSE\]\n(.*)\Z",
    flags=re.DOTALL,
)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(shifted)
    return e / np.sum(e, axis=-1, keepdims=True)


def _score_subset(medjudge_logits: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    if len(labels) == 0:
        return {"n": 0}
    probs = _softmax(medjudge_logits)
    preds = np.argmax(probs, axis=-1)
    per_f1 = f1_score(labels, preds, labels=[0, 1, 2], average=None, zero_division=0)
    per_rec = recall_score(labels, preds, labels=[0, 1, 2], average=None, zero_division=0)

    pf_mask = (labels == 0) | (labels == 1)
    pf_auroc = None
    pf_macro_f1 = None
    pf_acc = None
    fail_recall = None
    if np.any(pf_mask):
        sl = labels[pf_mask]
        sp = preds[pf_mask]
        sprob = probs[pf_mask]
        pf_f1 = f1_score(sl, sp, labels=[0, 1], average=None, zero_division=0)
        pf_macro_f1 = round(float(0.5 * (pf_f1[0] + pf_f1[1])), 4)
        pf_acc = round(float(np.mean(sp == sl)), 4)
        if 1 in set(sl.tolist()):
            fail_recall = round(
                float(recall_score(sl, sp, labels=[1], average=None, zero_division=0)[0]),
                4,
            )
        if len(np.unique(sl)) > 1:
            cond_fail = sprob[:, 1] / np.clip(sprob[:, 0] + sprob[:, 1], 1e-12, None)
            pf_auroc = round(float(roc_auc_score(sl, cond_fail)), 4)

    unk_recall = round(float(per_rec[2]), 4) if 2 in set(labels.tolist()) else None
    return {
        "n": int(len(labels)),
        "accuracy": round(float(np.mean(preds == labels)), 4),
        "pass_fail_accuracy": pf_acc,
        "pass_fail_macro_f1": pf_macro_f1,
        "pass_f1": round(float(per_f1[0]), 4),
        "fail_f1": round(float(per_f1[1]), 4),
        "unknown_f1": round(float(per_f1[2]), 4),
        "macro_f1_3class": round(float(np.mean(per_f1)), 4),
        "fail_recall": fail_recall,
        "unknown_recall": unk_recall,
        "pass_fail_auroc": pf_auroc,
        "confusion_matrix": confusion_matrix(labels, preds, labels=[0, 1, 2]).tolist(),
    }


def _load_g2_val() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with D_VAL_G2.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            obj = json.loads(line)
            m = _G2_TEXT_RE.search(str(obj["text"]))
            if not m:
                raise ValueError(f"Unexpected g2 row: {obj.get('record_id')}")
            meta = obj.get("metadata") or {}
            lbl = str(obj["label"])
            rows.append(
                {
                    "record_id": str(obj["record_id"]),
                    "corpus": str(meta.get("corpus", "unknown")),
                    "prompt_id": str(meta.get("prompt_id", "")),
                    "direction": str(meta.get("direction", "")),
                    "knowledge": m.group(1).strip(),
                    "candidate": m.group(2).strip(),
                    "label_str": lbl,
                    "label": LABEL_MAP[lbl],
                }
            )
    return rows


def _load_v1_mh_labeled() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not D_VAL_V1.exists():
        return rows
    with D_VAL_V1.open("r", encoding="utf-8") as fh:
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
            lbl = str(obj["label"])
            rows.append(
                {
                    "record_id": str(obj["record_id"]),
                    "knowledge": m.group(1).strip(),
                    "candidate": m.group(2).strip(),
                    "label": LABEL_MAP[lbl],
                }
            )
    return rows


def _load_ei_prompts_map() -> dict[str, tuple[str, str]]:
    out: dict[str, tuple[str, str]] = {}
    if not EI_ZIP.exists():
        return out
    with zipfile.ZipFile(EI_ZIP) as zf:
        with zf.open("evidence-inference-master/annotations/prompts_merged.csv") as fh:
            for row in csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8")):
                pid = str(row.get("PromptID", "")).strip()
                interv = re.sub(r"\s+", " ", str(row.get("Intervention", ""))).strip()
                comp = re.sub(r"\s+", " ", str(row.get("Comparator", ""))).strip()
                if pid and interv and comp:
                    out[pid] = (interv, comp)
    return out


def _swap_interv_comp(candidate: str, interv: str, comp: str) -> str | None:
    if not interv or not comp or interv.lower() == comp.lower():
        return None
    if interv not in candidate or comp not in candidate:
        return None
    # Replace longest phrase first using unique placeholders so substrings never collide
    tok_a = "__MEDJUDGE_INTERV_SWAP__"
    tok_b = "__MEDJUDGE_COMP_SWAP__"
    if len(interv) >= len(comp):
        s = candidate.replace(interv, tok_a, 1).replace(comp, tok_b, 1)
    else:
        s = candidate.replace(comp, tok_b, 1).replace(interv, tok_a, 1)
    if tok_a not in s or tok_b not in s:
        return None
    return s.replace(tok_a, comp).replace(tok_b, interv)


def _shuffle_within_corpus(rows: list[dict[str, Any]], seed: int = 42) -> list[str]:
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
    return knowledges


def _predict_medjudge_logits(
    model: Any,
    tokenizer: Any,
    premises: list[str],
    hypotheses: list[str],
    device: torch.device,
    max_length: int,
    reorder_idxs: list[int] | None = None,
    batch_size: int = 8,
) -> np.ndarray:
    model.eval()
    chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(premises), batch_size):
            enc = tokenizer(
                premises[start : start + batch_size],
                hypotheses[start : start + batch_size],
                padding=True,
                truncation="only_first" if max_length >= 1024 else "longest_first",
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            raw = model(**enc).logits.float().cpu().numpy()
            if reorder_idxs is not None:
                raw = raw[:, reorder_idxs]
            chunks.append(raw)
    return np.concatenate(chunks, axis=0)


def _eval_one_model(
    *,
    tag: str,
    base_id: str,
    adapter_dir: Path,
    max_length: int,
    use_sdpa: bool,
    is_nli_order: bool,
    release_eligible: bool,
    license_label: str,
    val_rows: list[dict[str, Any]],
    span_map: dict[str, Any],
    anti_prior_ids: set[str],
    ei_prompts_map: dict[str, tuple[str, str]],
    v1_mh_rows: list[dict[str, Any]],
    dtype: torch.dtype,
    device: torch.device,
) -> dict[str, Any]:
    tokenizer = AutoTokenizer.from_pretrained(base_id)
    load_kw: dict[str, Any] = {"dtype": dtype}
    if use_sdpa:
        load_kw["num_labels"] = 3
        load_kw["attn_implementation"] = "sdpa"
    base_model = AutoModelForSequenceClassification.from_pretrained(base_id, **load_kw)
    reorder_idxs: list[int] | None = None
    if is_nli_order:
        l2i = {str(k).lower(): int(v) for k, v in dict(base_model.config.label2id).items()}
        reorder_idxs = [l2i["entailment"], l2i["contradiction"], l2i["neutral"]]

    model = PeftModel.from_pretrained(base_model, str(adapter_dir)).to(device)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    premises = [r["knowledge"] for r in val_rows]
    hyps = [r["candidate"] for r in val_rows]
    labels = np.array([r["label"] for r in val_rows], dtype=int)

    val_logits = _predict_medjudge_logits(
        model, tokenizer, premises, hyps, device, max_length, reorder_idxs=reorder_idxs
    )

    # 1. evidence_inference + gate
    ei_mask = np.array([r["corpus"] == "evidence_inference" for r in val_rows], dtype=bool)
    ei_stats = _score_subset(val_logits[ei_mask], labels[ei_mask])
    ei_gate = bool((ei_stats.get("pass_fail_auroc") or 0.0) >= EI_EVIDENCE_GATE_AUROC)

    # 2. anti-prior slice
    ap_mask = np.array([r["record_id"] in anti_prior_ids for r in val_rows], dtype=bool)
    ap_stats = _score_subset(val_logits[ap_mask], labels[ap_mask])

    # 3. Intervention-Comparator swap counterfactual
    swap_items: list[tuple[int, str, int]] = []
    for idx, r in enumerate(val_rows):
        if r["corpus"] != "evidence_inference" or r["label_str"] not in ("PASS", "FAIL"):
            continue
        if r["direction"] not in ("-1", "1"):
            continue
        pair_terms = ei_prompts_map.get(r["prompt_id"])
        if not pair_terms:
            continue
        swapped = _swap_interv_comp(r["candidate"], pair_terms[0], pair_terms[1])
        if swapped is None:
            continue
        flipped_lbl = 1 if r["label"] == 0 else 0
        swap_items.append((idx, swapped, flipped_lbl))

    if swap_items:
        sw_logits = _predict_medjudge_logits(
            model,
            tokenizer,
            [val_rows[i]["knowledge"] for i, _, _ in swap_items],
            [sw_txt for _, sw_txt, _ in swap_items],
            device,
            max_length,
            reorder_idxs=reorder_idxs,
        )
        orig_sub_logits = val_logits[[i for i, _, _ in swap_items]]
        orig_probs = _softmax(orig_sub_logits)
        sw_probs = _softmax(sw_logits)
        orig_bin = (orig_probs[:, 1] >= orig_probs[:, 0]).astype(int)
        sw_bin = (sw_probs[:, 1] >= sw_probs[:, 0]).astype(int)
        orig_3 = np.argmax(orig_probs, axis=-1)
        sw_3 = np.argmax(sw_probs, axis=-1)
        orig_pfail = orig_probs[:, 1] / np.clip(orig_probs[:, 0] + orig_probs[:, 1], 1e-12, None)
        sw_pfail = sw_probs[:, 1] / np.clip(sw_probs[:, 0] + sw_probs[:, 1], 1e-12, None)
        sw_lbls = np.array([fl for _, _, fl in swap_items], dtype=int)
        sw_stats = _score_subset(sw_logits, sw_lbls)
        swap_eval: dict[str, Any] = {
            "n_swapped_rows": len(swap_items),
            "binary_verdict_flip_rate": round(float(np.mean(orig_bin != sw_bin)), 4),
            "three_class_verdict_flip_rate": round(float(np.mean(orig_3 != sw_3)), 4),
            "mean_abs_cond_p_fail_shift": round(float(np.mean(np.abs(orig_pfail - sw_pfail))), 4),
            **sw_stats,
        }
    else:
        swap_eval = {"n_swapped_rows": 0}

    # 4. RAGTruth slices
    rt_mask = np.array([r["corpus"] == "ragtruth" for r in val_rows], dtype=bool)
    rt_512_mask = np.array(
        [
            r["corpus"] == "ragtruth"
            and bool(span_map.get(r["record_id"], {}).get("span_survives_512", True))
            for r in val_rows
        ],
        dtype=bool,
    )
    rt_1024_mask = np.array(
        [
            r["corpus"] == "ragtruth"
            and bool(span_map.get(r["record_id"], {}).get("span_survives_1024", True))
            for r in val_rows
        ],
        dtype=bool,
    )
    rt_eval = {
        "slice_role": "general_domain_grounding_transfer (NOT medical coverage)",
        "all": _score_subset(val_logits[rt_mask], labels[rt_mask]),
        "span_survives_512": _score_subset(val_logits[rt_512_mask], labels[rt_512_mask]),
        "span_survives_1024": _score_subset(val_logits[rt_1024_mask], labels[rt_1024_mask]),
    }

    # 5. Evidence-Shuffle Ablation per corpus
    shuf_premises = _shuffle_within_corpus(val_rows, seed=SEED)
    shuf_logits = _predict_medjudge_logits(
        model, tokenizer, shuf_premises, hyps, device, max_length, reorder_idxs=reorder_idxs
    )
    shuf_ei = _score_subset(shuf_logits[ei_mask], labels[ei_mask])
    shuf_rt = _score_subset(shuf_logits[rt_mask], labels[rt_mask])
    rt_all = rt_eval["all"]
    shuf_eval = {
        "evidence_inference": {
            "unshuffled": ei_stats,
            "shuffled": shuf_ei,
            "auroc_drop": round(
                float(ei_stats["pass_fail_auroc"] or 0.0) - float(shuf_ei["pass_fail_auroc"] or 0.0),
                4,
            ),
            "macro_f1_drop_pp": round(
                float(ei_stats["pass_fail_macro_f1"] or 0.0) * 100
                - float(shuf_ei["pass_fail_macro_f1"] or 0.0) * 100,
                2,
            ),
            "unknown_f1_drop_pp": round(
                ei_stats["unknown_f1"] * 100 - shuf_ei["unknown_f1"] * 100, 2
            ),
        },
        "ragtruth": {
            "unshuffled": rt_all,
            "shuffled": shuf_rt,
            "auroc_drop": round(
                float(rt_all["pass_fail_auroc"] or 0.0) - float(shuf_rt["pass_fail_auroc"] or 0.0),
                4,
            ),
            "macro_f1_drop_pp": round(
                float(rt_all["pass_fail_macro_f1"] or 0.0) * 100
                - float(shuf_rt["pass_fail_macro_f1"] or 0.0) * 100,
                2,
            ),
            "unknown_f1_drop_pp": round(
                rt_all["unknown_f1"] * 100 - shuf_rt["unknown_f1"] * 100, 2
            ),
        },
    }

    # 6. Zero-shot MedHallu pqa_labeled transfer
    mh_eval: dict[str, Any] = {"present": False, "n": 0}
    if v1_mh_rows:
        mh_logits = _predict_medjudge_logits(
            model,
            tokenizer,
            [r["knowledge"] for r in v1_mh_rows],
            [r["candidate"] for r in v1_mh_rows],
            device,
            max_length,
            reorder_idxs=reorder_idxs,
        )
        mh_lbls = np.array([r["label"] for r in v1_mh_rows], dtype=int)
        mh_eval = {"present": True, **_score_subset(mh_logits, mh_lbls)}

    peak_alloc = round(check_peak_vram_budget(3.40), 4)
    del model, base_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "tag": tag,
        "base_model_id": base_id,
        "adapter_dir": str(adapter_dir),
        "release_eligible": release_eligible,
        "license_policy": license_label,
        "max_length": max_length,
        "eval_peak_alloc_gb": peak_alloc,
        "slice1_evidence_inference": {
            **ei_stats,
            "cand_only_baseline_auroc": EI_CAND_ONLY_BASELINE_AUROC,
            "evidence_dependence_gate_target": EI_EVIDENCE_GATE_AUROC,
            "evidence_dependence_gate_passed": ei_gate,
        },
        "slice2_ei_anti_prior": ap_stats,
        "slice3_ei_interv_comp_swap": swap_eval,
        "slice4_ragtruth_general_domain_transfer": rt_eval,
        "slice5_evidence_shuffle_ablation": shuf_eval,
        "slice6_zero_shot_medhallu_pqa_labeled": mh_eval,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--include-wanli",
        action="store_true",
        help="Evaluate WANLI-pretrained BioClinical-ModernBERT + corpus-balanced adapter and save 3-way comparison.",
    )
    cli_args = parser.parse_args()

    env_cfg = validate_training_guardrails(
        use_flash_attn=False,
        torch_compile=False,
        attn_implementation="sdpa",
        dataloader_num_workers=0,
        prefer_bf16=True,
    )
    dtype = torch.bfloat16 if env_cfg.use_bf16 else torch.float32
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    val_rows = _load_g2_val()
    span_map = json.loads(SPAN_SIDECAR.read_text(encoding="utf-8")) if SPAN_SIDECAR.exists() else {}
    ap_data = json.loads(ANTI_PRIOR_JSON.read_text(encoding="utf-8"))
    anti_prior_ids = set(str(x) for x in ap_data["selected_record_ids"])
    ei_prompts_map = _load_ei_prompts_map()
    v1_mh_rows = _load_v1_mh_labeled()

    if cli_args.include_wanli:
        if REPORT_OUT.exists():
            prior = json.loads(REPORT_OUT.read_text(encoding="utf-8"))
            mb_res = prior["bioclinical_modernbert_release_candidate"]
            deb_res = prior["deberta_v3_diagnostic_ceiling"]
        else:
            mb_res = _eval_one_model(
                tag="BioClinical-ModernBERT-base (Release Candidate)",
                base_id=MODERNBERT_BASE,
                adapter_dir=MODERNBERT_ADAPTER,
                max_length=1024,
                use_sdpa=True,
                is_nli_order=False,
                release_eligible=True,
                license_label="MIT — CLEAN RELEASE CANDIDATE",
                val_rows=val_rows,
                span_map=span_map,
                anti_prior_ids=anti_prior_ids,
                ei_prompts_map=ei_prompts_map,
                v1_mh_rows=v1_mh_rows,
                dtype=dtype,
                device=device,
            )
            deb_res = _eval_one_model(
                tag="DeBERTa-v3-base-mnli-fever-anli (Diagnostic Ceiling Only)",
                base_id=DEBERTA_BASE,
                adapter_dir=DEBERTA_ADAPTER,
                max_length=512,
                use_sdpa=False,
                is_nli_order=True,
                release_eligible=False,
                license_label="DIAGNOSTIC CEILING ONLY — upstream ANLI is CC BY-NC 4.0 (never release)",
                val_rows=val_rows,
                span_map=span_map,
                anti_prior_ids=anti_prior_ids,
                ei_prompts_map=ei_prompts_map,
                v1_mh_rows=v1_mh_rows,
                dtype=dtype,
                device=device,
            )

        wanli_res = _eval_one_model(
            tag="BioClinical-ModernBERT-base + WANLI-NLI + Corpus-Balanced (Release Candidate)",
            base_id=MODERNBERT_WANLI_STAGE1,
            adapter_dir=MODERNBERT_WANLI_ADAPTER,
            max_length=1024,
            use_sdpa=True,
            is_nli_order=False,
            release_eligible=True,
            license_label="MIT (ModernBERT) + CC-BY-4.0 (WANLI) — CLEAN RELEASE CANDIDATE",
            val_rows=val_rows,
            span_map=span_map,
            anti_prior_ids=anti_prior_ids,
            ei_prompts_map=ei_prompts_map,
            v1_mh_rows=v1_mh_rows,
            dtype=dtype,
            device=device,
        )
        report = {
            "evidence_inference_cand_only_baseline_auroc": EI_CAND_ONLY_BASELINE_AUROC,
            "evidence_dependence_gate_target_auroc": EI_EVIDENCE_GATE_AUROC,
            "bioclinical_modernbert_baseline": mb_res,
            "bioclinical_modernbert_wanli_nli_release_candidate": wanli_res,
            "deberta_v3_diagnostic_ceiling": deb_res,
        }
        WANLI_REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
        WANLI_REPORT_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 0

    mb_res = _eval_one_model(
        tag="BioClinical-ModernBERT-base (Release Candidate)",
        base_id=MODERNBERT_BASE,
        adapter_dir=MODERNBERT_ADAPTER,
        max_length=1024,
        use_sdpa=True,
        is_nli_order=False,
        release_eligible=True,
        license_label="MIT — CLEAN RELEASE CANDIDATE",
        val_rows=val_rows,
        span_map=span_map,
        anti_prior_ids=anti_prior_ids,
        ei_prompts_map=ei_prompts_map,
        v1_mh_rows=v1_mh_rows,
        dtype=dtype,
        device=device,
    )
    deb_res = _eval_one_model(
        tag="DeBERTa-v3-base-mnli-fever-anli (Diagnostic Ceiling Only)",
        base_id=DEBERTA_BASE,
        adapter_dir=DEBERTA_ADAPTER,
        max_length=512,
        use_sdpa=False,
        is_nli_order=True,
        release_eligible=False,
        license_label="DIAGNOSTIC CEILING ONLY — upstream ANLI is CC BY-NC 4.0 (never release)",
        val_rows=val_rows,
        span_map=span_map,
        anti_prior_ids=anti_prior_ids,
        ei_prompts_map=ei_prompts_map,
        v1_mh_rows=v1_mh_rows,
        dtype=dtype,
        device=device,
    )

    report = {
        "evidence_inference_cand_only_baseline_auroc": EI_CAND_ONLY_BASELINE_AUROC,
        "evidence_dependence_gate_target_auroc": EI_EVIDENCE_GATE_AUROC,
        "bioclinical_modernbert_release_candidate": mb_res,
        "deberta_v3_diagnostic_ceiling": deb_res,
    }
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
