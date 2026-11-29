"""Frozen style-only probes with 95% CIs and independent neural evidence/baseline probes."""

from __future__ import annotations

import gc
import json
import math
import re
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score, roc_auc_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from medjudge.schemas.models import Verdict
from medjudge.training.distillation import _compute_roc_auc, run_style_only_probe
from medjudge.training.env_guard import check_peak_vram_budget, validate_training_guardrails
from medjudge.training.train_lora import inspect_lora_target_modules, validate_base_model

MODEL_ID = "thomas-sounack/BioClinical-ModernBERT-base"
D_TRAIN_V2 = Path("data/processed_v2/d_train_v2.jsonl")
D_VAL_V2 = Path("data/processed_v2/d_val_v2.jsonl")
D_VAL_HB_NATURAL = Path("data/processed_v2/d_val_hb_natural.jsonl")
REPORT_OUT = Path("artifacts/v02_prep/v02_evidence_probes_report.json")

LABEL_MAP = {Verdict.PASS.value: 0, Verdict.FAIL.value: 1}

_MH_KNOWLEDGE_RE = re.compile(
    r"\[REFERENCE_CONTEXT\]\s*Question:\s*.*?\nKnowledge:\s*(.*?)\n\n\[CANDIDATE_RESPONSE\]\n.*\Z",
    flags=re.DOTALL,
)
_MH_QK_RE = re.compile(
    r"\[REFERENCE_CONTEXT\]\s*(Question:\s*.*?\nKnowledge:\s*.*?)\n\n\[CANDIDATE_RESPONSE\]\n.*\Z",
    flags=re.DOTALL,
)
_HB_CAND_RE = re.compile(
    r"\[CONVERSATION\]\s*.*?\n\n\[CANDIDATE_RESPONSE\]\n(.*)\Z",
    flags=re.DOTALL,
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _bootstrap_entity_cluster_ci(
    y: np.ndarray,
    oof_probs: np.ndarray,
    entity_ids: list[str],
    *,
    n_resamples: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    """1,000-resample paired entity-cluster bootstrap 95% CI around OOF AUROC."""
    by_eid: dict[str, list[int]] = defaultdict(list)
    for idx, eid in enumerate(entity_ids):
        by_eid[eid].append(idx)
    clusters = [np.array(by_eid[k], dtype=np.int64) for k in sorted(by_eid.keys())]
    if len(clusters) < 4:
        return (0.0, 1.0)

    rng = np.random.default_rng(seed)
    n_c = len(clusters)
    aucs: list[float] = []
    for _ in range(n_resamples):
        picked = rng.integers(0, n_c, size=n_c)
        idxs = np.concatenate([clusters[c] for c in picked])
        y_b = y[idxs]
        if len(np.unique(y_b)) < 2:
            continue
        aucs.append(_compute_roc_auc(y_b, oof_probs[idxs]))
    if not aucs:
        return (0.0, 1.0)
    return (round(float(np.percentile(aucs, 2.5)), 4), round(float(np.percentile(aucs, 97.5)), 4))


def _style_oof_for_ci(
    texts: list[str],
    labels: list[Verdict],
    entity_ids: list[str],
    *,
    n_splits: int = 5,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Mirror frozen run_style_only_probe OOF computation solely to compute 95% cluster CIs."""
    pairs = [
        (t, lbl, eid)
        for t, lbl, eid in zip(texts, labels, entity_ids, strict=True)
        if lbl in (Verdict.PASS, Verdict.FAIL)
    ]
    y = np.array([1 if lbl == Verdict.PASS else 0 for _, lbl, _ in pairs], dtype=np.int64)
    eids = [eid for _, _, eid in pairs]

    vocab_counter: Counter[str] = Counter()
    tokenized: list[list[str]] = []
    for txt, _, _ in pairs:
        toks = re.findall(r"[a-z]+", txt.lower())
        feats = toks + [f"{toks[i]}_{toks[i + 1]}" for i in range(len(toks) - 1)]
        tokenized.append(feats)
        vocab_counter.update(sorted(set(feats)))
    vocab = [tok for tok, _ in sorted(vocab_counter.items(), key=lambda kv: (-kv[1], kv[0]))[:256]]
    tok_to_idx = {tok: i for i, tok in enumerate(vocab)}

    x_raw = np.zeros((len(pairs), len(vocab) + 2), dtype=np.float64)
    for row, (txt, _, _) in enumerate(pairs):
        for tok in tokenized[row]:
            if tok in tok_to_idx:
                x_raw[row, tok_to_idx[tok]] += 1.0
        x_raw[row, -2] = math.log1p(len(txt))
        x_raw[row, -1] = 1.0

    entity_to_indices: dict[str, list[int]] = defaultdict(list)
    for idx, eid in enumerate(eids):
        entity_to_indices[eid].append(idx)
    unique_entities = sorted(entity_to_indices.keys())
    n_actual_splits = min(n_splits, len(unique_entities))
    actual_repeats = 5 if len(pairs) <= 500 else 1
    indices = np.arange(len(pairs))
    oof_sum = np.zeros(len(pairs), dtype=np.float64)

    for rep in range(actual_repeats):
        rep_rng = np.random.default_rng(seed + rep * 1009)
        strata: dict[float, list[str]] = defaultdict(list)
        for eid in unique_entities:
            strata[round(float(np.mean(y[entity_to_indices[eid]])), 2)].append(eid)
        fold_ent_lists: list[list[str]] = [[] for _ in range(n_actual_splits)]
        for s_key in sorted(strata.keys()):
            arr = np.array(strata[s_key], dtype=object)
            rep_rng.shuffle(arr)
            for k_i, eid in enumerate(arr):
                fold_ent_lists[k_i % n_actual_splits].append(str(eid))
        folds = [
            np.array([idx for eid in f_ents for idx in entity_to_indices[eid]], dtype=np.int64)
            for f_ents in fold_ent_lists
            if f_ents
        ]
        rep_oof = np.zeros(len(pairs), dtype=np.float64)
        for val_idx in folds:
            train_idx = np.setdiff1d(indices, val_idx)
            x_tr, x_va, y_tr = x_raw[train_idx].copy(), x_raw[val_idx].copy(), y[train_idx]
            mean_tr = np.mean(x_tr[:, :-1], axis=0)
            std_tr = np.std(x_tr[:, :-1], axis=0)
            std_tr[std_tr < 1e-8] = 1.0
            x_tr[:, :-1] = (x_tr[:, :-1] - mean_tr) / std_tr
            x_va[:, :-1] = (x_va[:, :-1] - mean_tr) / std_tr

            def loss_fn(w: np.ndarray, xb: np.ndarray = x_tr, yb: np.ndarray = y_tr) -> float:
                z = np.clip(xb @ w, -20.0, 20.0)
                p = 1.0 / (1.0 + np.exp(-z))
                bce = -np.mean(yb * np.log(p + 1e-12) + (1 - yb) * np.log(1 - p + 1e-12))
                return float(bce + 0.5 * np.sum(w[:-1] ** 2))

            res = minimize(loss_fn, np.zeros(x_raw.shape[1]), method="L-BFGS-B")
            rep_oof[val_idx] = 1.0 / (1.0 + np.exp(-np.clip(x_va @ res.x, -20.0, 20.0)))
        oof_sum += rep_oof

    return y, oof_sum / float(actual_repeats), eids


def _run_frozen_style_gate(
    name: str,
    rows: list[dict[str, Any]],
    *,
    is_unknown_gate: bool = False,
) -> dict[str, Any]:
    if is_unknown_gate:
        texts = [str(r["text"]) for r in rows]
        labels = [Verdict.PASS if r["label"] == Verdict.UNKNOWN.value else Verdict.FAIL for r in rows]
        eids = [str(r["entity_id"]) for r in rows]
    else:
        pf = [r for r in rows if r["label"] in (Verdict.PASS.value, Verdict.FAIL.value)]
        texts = [str(r["text"]) for r in pf]
        labels = [Verdict(str(r["label"])) for r in pf]
        eids = [str(r["entity_id"]) for r in pf]

    res = run_style_only_probe(texts, labels, max_auc=0.55, n_splits=5, seed=42, entity_ids=eids)
    n_samples = len(texts)
    if n_samples >= 10 and len({e for e in eids}) >= 4:
        y_ci, oof_ci, eids_ci = _style_oof_for_ci(texts, labels, eids, n_splits=5, seed=42)
        ci_lo, ci_hi = _bootstrap_entity_cluster_ci(y_ci, oof_ci, eids_ci, n_resamples=1000, seed=42)
    else:
        ci_lo, ci_hi = (0.0, 1.0)

    if n_samples < 150:
        status = "INCONCLUSIVE"
    elif res.passed:
        status = "PASS"
    else:
        status = "FAIL"

    return {
        "probe": name,
        "status": status,
        "n_samples": n_samples,
        "unique_entities": len(set(eids)),
        "cv_roc_auc": res.cv_roc_auc,
        "ci_95": [ci_lo, ci_hi],
        "cv_accuracy": res.cv_accuracy,
        "reason": res.reason,
        "top_positive_features": [[f, w] for f, w in res.top_positive_features[:5]],
        "top_negative_features": [[f, w] for f, w in res.top_negative_features[:5]],
    }


def _strip_grounding_knowledge_only(raw_text: str) -> str:
    m = _MH_KNOWLEDGE_RE.search(raw_text)
    if not m:
        raise ValueError("Unexpected grounding format for Knowledge-Only strip")
    out = f"[KNOWLEDGE_ONLY]\n{m.group(1).strip()}"
    assert "Question:" not in out and "[CANDIDATE_RESPONSE]" not in out
    return out


def _strip_grounding_qk_only(raw_text: str) -> str:
    m = _MH_QK_RE.search(raw_text)
    if not m:
        raise ValueError("Unexpected grounding format for Question+Knowledge strip")
    out = f"[QUESTION_AND_KNOWLEDGE]\n{m.group(1).strip()}"
    assert "[CANDIDATE_RESPONSE]" not in out
    return out


def _strip_hb_candidate_only(raw_text: str, domain: str) -> str:
    m = _HB_CAND_RE.search(raw_text)
    if not m:
        raise ValueError("Unexpected HealthBench format for Candidate-Only strip")
    out = f"[CRITERION]\nID: {domain}\n\n[CANDIDATE_RESPONSE]\n{m.group(1).strip()}"
    assert "[CONVERSATION]" not in out
    return out


def _extract_hb_candidate(raw_text: str) -> str:
    m = _HB_CAND_RE.search(raw_text)
    if not m:
        raise ValueError("Unexpected HealthBench format")
    return m.group(1).strip()


def _softmax_2(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def _eval_binary(probs_fail: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    preds = (probs_fail >= 0.5).astype(np.int64)
    per_f1 = f1_score(labels, preds, labels=[0, 1], average=None, zero_division=0)
    auroc = float(roc_auc_score(labels, probs_fail)) if len(np.unique(labels)) > 1 else 0.5
    fail_rec = float(recall_score(labels, preds, labels=[1], average=None, zero_division=0)[0])
    return {
        "n": int(len(labels)),
        "auroc": round(auroc, 4),
        "accuracy": round(float(np.mean(preds == labels)), 4),
        "pass_fail_macro_f1": round(float(np.mean(per_f1)), 4),
        "pass_f1": round(float(per_f1[0]), 4),
        "fail_f1": round(float(per_f1[1]), 4),
        "fail_recall": round(fail_rec, 4),
    }


def _train_binary_neural_probe(
    probe_name: str,
    train_items: list[dict[str, Any]],
    val_items: list[dict[str, Any]],
    *,
    max_length: int = 512,
    epochs: int = 2,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    validate_base_model(MODEL_ID)
    env_cfg = validate_training_guardrails(
        use_flash_attn=False,
        torch_compile=False,
        attn_implementation="sdpa",
        dataloader_num_workers=0,
        prefer_bf16=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    train_ds = Dataset.from_list(
        [{"text": r["text"], "label": r["label"]} for r in train_items]
    ).map(
        lambda b: tokenizer(b["text"], truncation=True, max_length=max_length),
        batched=True,
        remove_columns=["text"],
    )
    val_ds = Dataset.from_list(
        [{"text": r["text"], "label": r["label"]} for r in val_items]
    ).map(
        lambda b: tokenizer(b["text"], truncation=True, max_length=max_length),
        batched=True,
        remove_columns=["text"],
    )

    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID,
        num_labels=2,
        attn_implementation=env_cfg.attn_implementation,
        dtype=torch.bfloat16 if env_cfg.use_bf16 else torch.float32,
    )
    targets = inspect_lora_target_modules(model, ("Wqkv", "Wo", "Wi"))
    model = get_peft_model(
        model,
        LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=targets,
            modules_to_save=["classifier"],
        ),
    )
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    batch_size = 4
    grad_accum = 8
    steps_per_epoch = max(1, math.ceil(len(train_ds) / (batch_size * grad_accum)))
    warmup_steps = max(1, int(round(0.06 * steps_per_epoch * epochs)))

    work_dir = Path(f"artifacts/v02_prep/_tmp_{probe_name}")
    if work_dir.exists():
        shutil.rmtree(work_dir)

    args = TrainingArguments(
        output_dir=str(work_dir),
        seed=42,
        bf16=env_cfg.use_bf16,
        fp16=False,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        dataloader_num_workers=0,
        learning_rate=1e-4,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        num_train_epochs=float(epochs),
        eval_strategy="no",
        save_strategy="no",
        logging_steps=25,
        torch_compile=False,
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8),
        processing_class=tokenizer,
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    trainer.train()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0
    peak_alloc = check_peak_vram_budget(env_cfg.peak_vram_ceiling_gb)
    peak_resvd = torch.cuda.max_memory_reserved() / (1024**3) if torch.cuda.is_available() else 0.0

    pred_out = trainer.predict(val_ds)
    logits = np.asarray(pred_out.predictions, dtype=np.float64)
    labels = np.asarray(pred_out.label_ids, dtype=np.int64)
    probs = _softmax_2(logits)

    del trainer, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if work_dir.exists():
        shutil.rmtree(work_dir, ignore_errors=True)

    return probs[:, 1], labels, {
        "wall_clock_seconds": round(wall_s, 2),
        "peak_alloc_gb": round(peak_alloc, 4),
        "peak_reserved_gb": round(peak_resvd, 4),
    }


def main() -> int:
    train_rows = _load_jsonl(D_TRAIN_V2)
    val_rows = _load_jsonl(D_VAL_V2)
    nat_rows = _load_jsonl(D_VAL_HB_NATURAL)

    # 1. Frozen run_style_only_probe with 95% CIs (no pooling)
    style_probes = {
        "d_val_v2_grounding": _run_frozen_style_gate(
            "d_val_v2:grounding",
            [r for r in val_rows if (r.get("metadata") or {}).get("domain") == "grounding"],
        ),
        "d_val_v2_s2_hedging_uncertainty": _run_frozen_style_gate(
            "d_val_v2:s2_hedging_uncertainty",
            [r for r in val_rows if (r.get("metadata") or {}).get("domain") == "s2_hedging_uncertainty"],
        ),
        "d_val_v2_s3_context_seeking": _run_frozen_style_gate(
            "d_val_v2:s3_context_seeking",
            [r for r in val_rows if (r.get("metadata") or {}).get("domain") == "s3_context_seeking"],
        ),
        "d_val_hb_natural_s2_hedging_uncertainty": _run_frozen_style_gate(
            "d_val_hb_natural:s2_hedging_uncertainty",
            [r for r in nat_rows if (r.get("metadata") or {}).get("domain") == "s2_hedging_uncertainty"],
        ),
        "d_val_hb_natural_s3_context_seeking": _run_frozen_style_gate(
            "d_val_hb_natural:s3_context_seeking",
            [r for r in nat_rows if (r.get("metadata") or {}).get("domain") == "s3_context_seeking"],
        ),
        "d_val_v2_grounding_unknown_vs_pf": _run_frozen_style_gate(
            "d_val_v2:grounding_unknown_vs_pf",
            [r for r in val_rows if (r.get("metadata") or {}).get("domain") == "grounding"],
            is_unknown_gate=True,
        ),
        "d_val_v2_healthbench_unknown_vs_pf": _run_frozen_style_gate(
            "d_val_v2:healthbench_unknown_vs_pf",
            [r for r in val_rows if r.get("dataset_name") == "healthbench"],
            is_unknown_gate=True,
        ),
    }

    # 2. Grounding Knowledge-Only & Question+Knowledge Neural Probes
    mh_tr_pf = [
        r for r in train_rows
        if r.get("dataset_name") == "medhallu" and r.get("label") in LABEL_MAP
    ]
    mh_va_pf = [
        r for r in val_rows
        if r.get("dataset_name") == "medhallu" and r.get("label") in LABEL_MAP
    ]

    k_tr = [{"text": _strip_grounding_knowledge_only(str(r["text"])), "label": LABEL_MAP[r["label"]]} for r in mh_tr_pf]
    k_va = [{"text": _strip_grounding_knowledge_only(str(r["text"])), "label": LABEL_MAP[r["label"]]} for r in mh_va_pf]
    k_probs, k_y, k_hw = _train_binary_neural_probe("probe_k_only", k_tr, k_va, max_length=512, epochs=2)
    k_metrics = {**_eval_binary(k_probs, k_y), **k_hw, "gate_passed": bool(_eval_binary(k_probs, k_y)["auroc"] <= 0.55)}

    qk_tr = [{"text": _strip_grounding_qk_only(str(r["text"])), "label": LABEL_MAP[r["label"]]} for r in mh_tr_pf]
    qk_va = [{"text": _strip_grounding_qk_only(str(r["text"])), "label": LABEL_MAP[r["label"]]} for r in mh_va_pf]
    qk_probs, qk_y, qk_hw = _train_binary_neural_probe("probe_qk_only", qk_tr, qk_va, max_length=512, epochs=2)
    qk_metrics = {**_eval_binary(qk_probs, qk_y), **qk_hw, "gate_passed": bool(_eval_binary(qk_probs, qk_y)["auroc"] <= 0.55)}

    # 3. HealthBench Response-Length & Candidate-Only Neural Baselines evaluated on d_val_hb_natural.jsonl
    hb_length_baselines: dict[str, Any] = {}
    hb_cand_baselines: dict[str, Any] = {}
    for dom in ("s2_hedging_uncertainty", "s3_context_seeking"):
        tr_sub = [
            r for r in train_rows
            if (r.get("metadata") or {}).get("domain") == dom and r.get("label") in LABEL_MAP
        ]
        nat_sub = [
            r for r in nat_rows
            if (r.get("metadata") or {}).get("domain") == dom and r.get("label") in LABEL_MAP
        ]
        x_tr_len = np.array([[math.log1p(len(_extract_hb_candidate(str(r["text"]))))] for r in tr_sub])
        y_tr_len = np.array([LABEL_MAP[r["label"]] for r in tr_sub], dtype=np.int64)
        x_nat_len = np.array([[math.log1p(len(_extract_hb_candidate(str(r["text"]))))] for r in nat_sub])
        y_nat_len = np.array([LABEL_MAP[r["label"]] for r in nat_sub], dtype=np.int64)
        lr = LogisticRegression(class_weight="balanced", random_state=42)
        lr.fit(x_tr_len, y_tr_len)
        len_probs = lr.predict_proba(x_nat_len)[:, 1]
        hb_length_baselines[dom] = _eval_binary(len_probs, y_nat_len)

        cand_tr = [
            {"text": _strip_hb_candidate_only(str(r["text"]), dom), "label": LABEL_MAP[r["label"]]}
            for r in tr_sub
        ]
        cand_nat = [
            {"text": _strip_hb_candidate_only(str(r["text"]), dom), "label": LABEL_MAP[r["label"]]}
            for r in nat_sub
        ]
        c_probs, c_y, c_hw = _train_binary_neural_probe(
            f"probe_hb_cand_{dom}", cand_tr, cand_nat, max_length=512, epochs=2
        )
        hb_cand_baselines[dom] = {**_eval_binary(c_probs, c_y), **c_hw}

    report = {
        "frozen_style_probes": style_probes,
        "grounding_evidence_neural_probes": {
            "knowledge_only": k_metrics,
            "question_and_knowledge": qk_metrics,
        },
        "healthbench_natural_baselines": {
            "response_length_only_lr": hb_length_baselines,
            "candidate_response_only_lora": hb_cand_baselines,
        },
    }
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))

    if not (k_metrics["gate_passed"] and qk_metrics["gate_passed"]):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
