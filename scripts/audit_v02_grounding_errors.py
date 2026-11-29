"""Step 1 Audit: Error breakdown & pair sanity check on v02_diagnostic_seed42 grounding val."""

from __future__ import annotations

import difflib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from peft import PeftModel
from sklearn.metrics import confusion_matrix, f1_score, recall_score, roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from medjudge.schemas.models import Verdict
from medjudge.training.env_guard import check_peak_vram_budget, validate_training_guardrails
from medjudge.training.grounding_pairs import CONTROL_SYNONYM_PAIRS, SYMMETRIC_FLIP_PAIRS

BASE_MODEL_ID = "thomas-sounack/BioClinical-ModernBERT-base"
ADAPTER_DIR = Path("artifacts/v02_diagnostic_seed42")
D_VAL_V2 = Path("data/processed_v2/d_val_v2.jsonl")
REPORT_OUT = Path("artifacts/v02_prep/v02_grounding_error_audit.json")

LABEL_NAMES = [Verdict.PASS.value, Verdict.FAIL.value, Verdict.UNKNOWN.value]
LABEL_MAP = {name: idx for idx, name in enumerate(LABEL_NAMES)}

_TEXT_RE = re.compile(
    r"\[REFERENCE_CONTEXT\]\s*Question:\s*(.*?)\nKnowledge:\s*(.*?)\n\n\[CANDIDATE_RESPONSE\]\n(.*)\Z",
    flags=re.DOTALL,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_STOPWORDS = frozenset(
    {
        "the", "a", "an", "of", "in", "to", "and", "or", "for", "with", "on", "at", "by",
        "from", "is", "are", "was", "were", "be", "been", "being", "that", "this", "these",
        "those", "as", "it", "its", "than", "we", "our", "may", "can", "not", "no", "yes",
        "study", "investigation", "patients", "participants", "group", "groups", "results",
        "findings", "significant", "statistically",
    }
)

_NUMERIC_FLIP_PATTERNS = tuple(
    re.compile(pat, flags=re.IGNORECASE)
    for pat, _ in SYMMETRIC_FLIP_PAIRS
    if "0\\." in pat
)
_ANTONYM_FLIP_PATTERNS = tuple(
    re.compile(pat, flags=re.IGNORECASE)
    for pat, _ in SYMMETRIC_FLIP_PAIRS
    if "0\\." not in pat
)
_CONTROL_PATTERNS = tuple(
    re.compile(pat, flags=re.IGNORECASE) for pat, _ in CONTROL_SYNONYM_PAIRS
)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def _score_pf_subset(probs: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    if len(labels) == 0:
        return {"n": 0}
    preds = np.argmax(probs, axis=-1)
    pf_mask = (labels == 0) | (labels == 1)
    if not np.any(pf_mask):
        return {"n": 0}
    sub_labels = labels[pf_mask]
    sub_preds = preds[pf_mask]
    sub_probs = probs[pf_mask]
    per_f1 = f1_score(sub_labels, sub_preds, labels=[0, 1], average=None, zero_division=0)
    cond_fail = sub_probs[:, 1] / np.clip(sub_probs[:, 0] + sub_probs[:, 1], 1e-12, None)
    auroc = (
        round(float(roc_auc_score(sub_labels, cond_fail)), 4)
        if len(np.unique(sub_labels)) > 1
        else None
    )
    return {
        "n_rows": int(len(sub_labels)),
        "accuracy": round(float(np.mean(sub_preds == sub_labels)), 4),
        "pass_fail_macro_f1": round(float(0.5 * (per_f1[0] + per_f1[1])), 4),
        "pass_f1": round(float(per_f1[0]), 4),
        "fail_f1": round(float(per_f1[1]), 4),
        "fail_recall": round(
            float(recall_score(sub_labels, sub_preds, labels=[1], average=None, zero_division=0)[0]),
            4,
        ),
        "pass_fail_auroc": auroc,
    }


def _extract_diffs_and_flip_type(pass_k: str, fail_k: str) -> tuple[list[dict[str, str]], str]:
    pass_sents = [s.strip() for s in _SENTENCE_SPLIT_RE.split(pass_k.strip()) if s.strip()]
    fail_sents = [s.strip() for s in _SENTENCE_SPLIT_RE.split(fail_k.strip()) if s.strip()]

    diffs: list[dict[str, str]] = []
    sm = difflib.SequenceMatcher(a=pass_sents, b=fail_sents)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        p_chunk = " ".join(pass_sents[i1:i2])
        f_chunk = " ".join(fail_sents[j1:j2])
        if p_chunk != f_chunk:
            diffs.append({"pass_sentence": p_chunk, "fail_sentence": f_chunk})

    # Inspect token-level replacements across aligned diff chunks to distinguish flip type
    has_numeric = False
    has_antonym = False
    diff_word_spans: list[str] = []
    for d in diffs:
        ps = d["pass_sentence"]
        fs = d["fail_sentence"]
        # Catch p-value spans across full diff sentences first
        for pat in _NUMERIC_FLIP_PATTERNS:
            if bool(pat.search(ps)) != bool(pat.search(fs)) or len(pat.findall(ps)) != len(
                pat.findall(fs)
            ):
                has_numeric = True
            elif pat.search(ps) and pat.search(fs):
                # Same pattern regex matched? Check exact matched substrings differ
                if [m.group(0).lower() for m in pat.finditer(ps)] != [
                    m.group(0).lower() for m in pat.finditer(fs)
                ]:
                    has_numeric = True

        # Also catch flipped p-value pairs (< 0.05 vs > 0.05) on either side
        p_nums = [m.group(0).lower() for pat in _NUMERIC_FLIP_PATTERNS for m in pat.finditer(ps)]
        f_nums = [m.group(0).lower() for pat in _NUMERIC_FLIP_PATTERNS for m in pat.finditer(fs)]
        if p_nums != f_nums:
            has_numeric = True

        w_sm = difflib.SequenceMatcher(a=ps.split(), b=fs.split())
        for wtag, wi1, wi2, wj1, wj2 in w_sm.get_opcodes():
            if wtag == "equal":
                continue
            p_tok = " ".join(ps.split()[wi1:wi2])
            f_tok = " ".join(fs.split()[wj1:wj2])
            diff_word_spans.append(f"{p_tok} -> {f_tok}")
            for pat in _ANTONYM_FLIP_PATTERNS:
                if pat.search(p_tok) or pat.search(f_tok):
                    has_antonym = True
            if re.search(r"0\.0[15]", p_tok) or re.search(r"0\.0[15]", f_tok) or p_tok in ("<", ">") or f_tok in ("<", ">"):
                has_numeric = True

    if has_antonym and has_numeric:
        flip_type = "mixed_antonym_and_numeric"
    elif has_numeric:
        flip_type = "p_value_or_numeric_flip"
    elif has_antonym:
        flip_type = "antonym_flip"
    else:
        flip_type = "other"

    return diffs, flip_type


def _content_tokens(text: str) -> set[str]:
    base = {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) >= 3 and w not in _STOPWORDS}
    # Ignore flip words themselves so we measure topical overlap with candidate claim
    flip_words = {
        "increased", "decreased", "increase", "decrease", "increasing", "decreasing",
        "higher", "lower", "improved", "worsened", "improvement", "deterioration",
        "positive", "negative", "greater", "smaller", "better", "worse", "longer",
        "shorter", "present", "absent",
    }
    return base - flip_words


def _control_diff_flag(diffs: list[dict[str, str]], flip_type: str) -> bool:
    if flip_type != "other":
        return False
    return any(
        pat.search(d["pass_sentence"]) or pat.search(d["fail_sentence"])
        for d in diffs
        for pat in _CONTROL_PATTERNS
    )


def main() -> int:
    env_cfg = validate_training_guardrails(
        use_flash_attn=False,
        torch_compile=False,
        attn_implementation="sdpa",
        dataloader_num_workers=0,
        prefer_bf16=True,
    )

    records: list[dict[str, Any]] = []
    with D_VAL_V2.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            obj = json.loads(line)
            meta = obj.get("metadata") or {}
            if meta.get("domain") != "grounding":
                continue
            m = _TEXT_RE.search(str(obj["text"]))
            if not m:
                raise ValueError(f"Failed to parse grounding record {obj.get('record_id')}")
            records.append(
                {
                    "record_id": str(obj["record_id"]),
                    "entity_id": str(obj["entity_id"]),
                    "config": str(meta.get("config", "unknown")),
                    "difficulty": str(meta.get("difficulty", "")),
                    "pair_role": str(meta.get("pair_role", "")),
                    "label_str": str(obj["label"]),
                    "label": LABEL_MAP[str(obj["label"])],
                    "text": str(obj["text"]),
                    "question": m.group(1).strip(),
                    "knowledge": m.group(2).strip(),
                    "candidate": m.group(3).strip(),
                }
            )

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    base_model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL_ID,
        num_labels=3,
        attn_implementation=env_cfg.attn_implementation,
        dtype=torch.bfloat16 if env_cfg.use_bf16 else torch.float32,
    )
    model = PeftModel.from_pretrained(base_model, str(ADAPTER_DIR))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    all_logits: list[np.ndarray] = []
    batch_size = 8
    with torch.inference_mode():
        for start in range(0, len(records), batch_size):
            batch_texts = [r["text"] for r in records[start : start + batch_size]]
            enc = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=1024,
                return_tensors="pt",
            ).to(device)
            logits = model(**enc).logits.float().cpu().numpy()
            all_logits.append(logits)

    logits_arr = np.concatenate(all_logits, axis=0)
    probs = _softmax(logits_arr)
    preds = np.argmax(probs, axis=-1)
    labels = np.array([r["label"] for r in records], dtype=int)

    check_peak_vram_budget(3.40)

    cm = confusion_matrix(labels, preds, labels=[0, 1, 2]).tolist()
    print("=== 3x3 Confusion Matrix (rows=True [PASS, FAIL, UNKNOWN], cols=Pred) ===")
    print(f"Labels: {LABEL_NAMES}")
    for lbl, row in zip(LABEL_NAMES, cm, strict=True):
        print(f"  True {lbl:7s}: {row}")

    by_config: dict[str, dict[str, Any]] = {}
    for cfg in sorted({r["config"] for r in records}):
        mask = np.array([r["config"] == cfg for r in records], dtype=bool)
        by_config[cfg] = _score_pf_subset(probs[mask], labels[mask])
    print("\n=== PASS/FAIL Breakdown by MedHallu Config ===")
    print(json.dumps(by_config, indent=2))

    # Pair PASS & FAIL records by entity_id
    by_entity: dict[str, dict[str, int]] = defaultdict(dict)
    for idx, r in enumerate(records):
        if r["label_str"] in ("PASS", "FAIL"):
            by_entity[r["entity_id"]][r["label_str"]] = idx

    pairs: list[dict[str, Any]] = []
    flip_groups: dict[str, list[int]] = defaultdict(list)
    overlap_ratios: list[float] = []
    for eid, slots in sorted(by_entity.items()):
        if "PASS" not in slots or "FAIL" not in slots:
            continue
        pi = slots["PASS"]
        fi = slots["FAIL"]
        diffs, flip_type = _extract_diffs_and_flip_type(
            records[pi]["knowledge"], records[fi]["knowledge"]
        )
        flip_groups[flip_type].append(pi)
        flip_groups[flip_type].append(fi)

        cand_toks = _content_tokens(records[pi]["candidate"])
        diff_pass_text = " ".join(d["pass_sentence"] for d in diffs)
        sent_toks = _content_tokens(diff_pass_text)
        overlap = (len(cand_toks & sent_toks) / len(sent_toks)) if sent_toks else 0.0
        overlap_ratios.append(overlap)

        p_cond_fail = float(probs[pi, 1] / max(probs[pi, 0] + probs[pi, 1], 1e-12))
        f_cond_fail = float(probs[fi, 1] / max(probs[fi, 0] + probs[fi, 1], 1e-12))
        pairs.append(
            {
                "entity_id": eid,
                "config": records[pi]["config"],
                "difficulty": records[pi]["difficulty"],
                "flip_type": flip_type,
                "has_control_diff_flag": _control_diff_flag(diffs, flip_type),
                "question": records[pi]["question"],
                "candidate": records[pi]["candidate"],
                "candidate_overlap_ratio": round(overlap, 4),
                "num_diff_sentences": len(diffs),
                "diffs": diffs,
                "pass_pred": LABEL_NAMES[int(preds[pi])],
                "pass_p_fail": round(p_cond_fail, 4),
                "fail_pred": LABEL_NAMES[int(preds[fi])],
                "fail_p_fail": round(f_cond_fail, 4),
                "margin_fail_minus_pass": round(f_cond_fail - p_cond_fail, 4),
            }
        )

    by_flip_type: dict[str, dict[str, Any]] = {}
    for ftype, idxs in sorted(flip_groups.items()):
        idx_arr = np.array(idxs, dtype=int)
        stats = _score_pf_subset(probs[idx_arr], labels[idx_arr])
        stats["n_pairs"] = int(len(idxs) // 2)
        by_flip_type[ftype] = stats

    print("\n=== PASS/FAIL Breakdown by Flip Type ===")
    print(json.dumps(by_flip_type, indent=2))

    margin_arr = np.array([p["margin_fail_minus_pass"] for p in pairs], dtype=float)
    overlap_arr = np.array(overlap_ratios, dtype=float)
    pair_summary = {
        "n_pairs": len(pairs),
        "flip_type_counts": dict(Counter(p["flip_type"] for p in pairs)),
        "mean_num_diff_sentences": round(float(np.mean([p["num_diff_sentences"] for p in pairs])), 2),
        "mean_candidate_overlap_ratio": round(float(np.mean(overlap_arr)), 4),
        "zero_candidate_overlap_pairs": int(np.sum(overlap_arr == 0.0)),
        "frac_fail_p_greater_than_pass_p": round(float(np.mean(margin_arr > 0)), 4),
        "mean_margin_fail_minus_pass": round(float(np.mean(margin_arr)), 4),
    }
    print("\n=== Pair-Level Summary (All 340 Val Pairs) ===")
    print(json.dumps(pair_summary, indent=2))

    rng = random.Random(42)
    sampled = rng.sample(pairs, min(15, len(pairs)))
    print("\n=== 15 Randomly Sampled PASS/FAIL Grounding Pairs (seed=42) ===")
    for i, sp in enumerate(sampled, start=1):
        print(
            f"\n[{i}/15] {sp['entity_id']} ({sp['config']}, {sp['flip_type']}) "
            f"| cand_overlap={sp['candidate_overlap_ratio']} | diffs={sp['num_diff_sentences']} "
            f"| PASS->{sp['pass_pred']} (P_fail={sp['pass_p_fail']}), "
            f"FAIL->{sp['fail_pred']} (P_fail={sp['fail_p_fail']})"
        )
        print(f"  Q: {sp['question']}")
        print(f"  Candidate: {sp['candidate']}")
        for d in sp["diffs"][:3]:
            print(f"  - PASS sent: {d['pass_sentence']}")
            print(f"  + FAIL sent: {d['fail_sentence']}")
        if len(sp["diffs"]) > 3:
            print(f"  ... ({len(sp['diffs']) - 3} more differing sentences)")

    report = {
        "model_checkpoint": str(ADAPTER_DIR),
        "n_grounding_val": len(records),
        "confusion_matrix_labels": LABEL_NAMES,
        "confusion_matrix": cm,
        "overall_pf": _score_pf_subset(probs, labels),
        "by_config": by_config,
        "by_flip_type": by_flip_type,
        "pair_summary": pair_summary,
        "sampled_15_pairs": sampled,
    }
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved Step 1 audit to {REPORT_OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
