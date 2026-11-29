"""1-seed diagnostic training (seed=42), natural HB eval, gold eval, & grounding shuffle ablation."""

from __future__ import annotations

import gc
import json
import math
import random
import re
import shutil
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from sklearn.metrics import f1_score, recall_score, roc_auc_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

from medjudge.schemas.models import Verdict
from medjudge.training.env_guard import check_peak_vram_budget, validate_training_guardrails
from medjudge.training.train_lora import inspect_lora_target_modules, validate_base_model

MODEL_ID = "thomas-sounack/BioClinical-ModernBERT-base"
D_TRAIN_V2 = Path("data/processed_v2/d_train_v2.jsonl")
D_VAL_V2 = Path("data/processed_v2/d_val_v2.jsonl")
D_VAL_HB_NATURAL = Path("data/processed_v2/d_val_hb_natural.jsonl")
PROVISIONAL_GOLD_PATH = Path("data/gold/provisional_gold_v02.jsonl")

CHECKPOINT_OUT = Path("artifacts/v02_diagnostic_seed42")
REPORT_OUT = Path("artifacts/v02_prep/v02_diagnostic_seed42_report.json")

LABEL_MAP = {Verdict.PASS.value: 0, Verdict.FAIL.value: 1, Verdict.UNKNOWN.value: 2}
DOMAINS = ("grounding", "s2_hedging_uncertainty", "s3_context_seeking")
DOMAIN_MULTIPLIERS = {
    "grounding": 1,
    "s3_context_seeking": 3,
    "s2_hedging_uncertainty": 4,
}
SEED = 42

_MH_SWAP_RE = re.compile(
    r"(.*\[REFERENCE_CONTEXT\]\s*Question:\s*.*?\nKnowledge:\s*)(.*?)(\n\n\[CANDIDATE_RESPONSE\]\n.*\Z)",
    flags=re.DOTALL,
)


class _NanGuardCallback(TrainerCallback):
    def on_log(
        self,
        args: Any,
        state: Any,
        control: Any,
        logs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if not logs:
            return
        for key in ("loss", "grad_norm", "eval_loss"):
            if key in logs and isinstance(logs[key], (int, float)):
                if not math.isfinite(float(logs[key])):
                    raise FloatingPointError(f"Non-finite training metric {key}={logs[key]}")


def _load_v2_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            obj = json.loads(line)
            domain = str((obj.get("metadata") or {}).get("domain", obj.get("criterion_id", "unknown")))
            lbl_str = str(obj.get("label") or obj.get("verdict"))
            rows.append(
                {
                    "text": str(obj["text"]),
                    "label": LABEL_MAP[lbl_str],
                    "domain": domain,
                }
            )
    return rows


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def _compute_metrics_trainer(eval_pred: Any) -> dict[str, float]:
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    per_f1 = f1_score(labels, preds, labels=[0, 1, 2], average=None, zero_division=0)
    per_rec = recall_score(labels, preds, labels=[0, 1, 2], average=None, zero_division=0)
    return {
        "macro_f1": float(np.mean(per_f1)),
        "pass_f1": float(per_f1[0]),
        "fail_f1": float(per_f1[1]),
        "unknown_f1": float(per_f1[2]),
        "fail_recall": float(per_rec[1]),
    }


def _score_subset(logits: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    if len(labels) == 0:
        return {"n": 0}
    probs = _softmax(logits)
    preds = np.argmax(probs, axis=-1)
    per_f1 = f1_score(labels, preds, labels=[0, 1, 2], average=None, zero_division=0)
    fail_rec = (
        float(recall_score(labels, preds, labels=[1], average=None, zero_division=0)[0])
        if 1 in set(labels.tolist())
        else None
    )
    pf_mask = (labels == 0) | (labels == 1)
    pf_auroc = None
    if np.any(pf_mask) and len(np.unique(labels[pf_mask])) > 1:
        cond_fail = probs[pf_mask, 1] / np.clip(probs[pf_mask, 0] + probs[pf_mask, 1], 1e-12, None)
        pf_auroc = round(float(roc_auc_score(labels[pf_mask], cond_fail)), 4)

    return {
        "n": int(len(labels)),
        "accuracy": round(float(np.mean(preds == labels)), 4),
        "pass_fail_macro_f1": round(float(0.5 * (per_f1[0] + per_f1[1])), 4),
        "unknown_f1": round(float(per_f1[2]), 4),
        "macro_f1_3class": round(float(np.mean(per_f1)), 4),
        "fail_recall": round(fail_rec, 4) if fail_rec is not None else None,
        "pass_fail_auroc": pf_auroc,
        "pass_f1": round(float(per_f1[0]), 4),
        "fail_f1": round(float(per_f1[1]), 4),
    }


def _build_shuffled_grounding_rows(rows: list[dict[str, Any]], seed: int = 42) -> list[dict[str, Any]]:
    knowledges: list[str] = []
    parsed: list[tuple[str, str, dict[str, Any]]] = []
    for row in rows:
        m = _MH_SWAP_RE.search(str(row["text"]))
        if not m:
            raise ValueError("Unexpected grounding record format for evidence-shuffle ablation")
        parsed.append((m.group(1), m.group(3), row))
        knowledges.append(m.group(2))

    n = len(knowledges)
    if n < 2:
        return rows
    perm = list(range(n))
    rng = random.Random(seed)
    while True:
        rng.shuffle(perm)
        if all(perm[i] != i for i in range(n)):
            break

    shuffled: list[dict[str, Any]] = []
    for idx, (prefix, suffix, row) in enumerate(parsed):
        shuffled.append(
            {
                "text": prefix + knowledges[perm[idx]] + suffix,
                "label": row["label"],
                "domain": row["domain"],
            }
        )
    return shuffled


def main() -> int:
    validate_base_model(MODEL_ID)
    env_cfg = validate_training_guardrails(
        use_flash_attn=False,
        torch_compile=False,
        attn_implementation="sdpa",
        dataloader_num_workers=0,
        prefer_bf16=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    train_raw = _load_v2_rows(D_TRAIN_V2)
    val_rows = _load_v2_rows(D_VAL_V2)
    nat_rows = _load_v2_rows(D_VAL_HB_NATURAL)

    oversampled: list[dict[str, Any]] = []
    for r in train_raw:
        mult = DOMAIN_MULTIPLIERS.get(r["domain"], 1)
        for _ in range(mult):
            oversampled.append(dict(r))
    random.Random(SEED).shuffle(oversampled)

    def _tok_ds(items: list[dict[str, Any]]) -> Dataset:
        return Dataset.from_list([{"text": r["text"], "label": r["label"]} for r in items]).map(
            lambda b: tokenizer(b["text"], truncation=True, max_length=1024),
            batched=True,
            remove_columns=["text"],
        )

    train_ds = _tok_ds(oversampled)
    val_ds = _tok_ds(val_rows)
    nat_ds = _tok_ds(nat_rows)

    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    np.random.seed(SEED)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID,
        num_labels=3,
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
    steps_per_epoch = math.ceil(len(train_ds) / (batch_size * grad_accum))
    warmup_steps = max(1, int(round(0.06 * steps_per_epoch * 3)))

    tmp_dir = Path("artifacts/_tmp_v02_diag_ckpts")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)

    args = TrainingArguments(
        output_dir=str(tmp_dir),
        seed=SEED,
        data_seed=SEED,
        bf16=env_cfg.use_bf16,
        fp16=False,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        dataloader_num_workers=0,
        learning_rate=1e-4,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        num_train_epochs=3.0,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=1,
        logging_steps=25,
        torch_compile=False,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8),
        processing_class=tokenizer,
        compute_metrics=_compute_metrics_trainer,
        callbacks=[_NanGuardCallback()],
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

    if CHECKPOINT_OUT.exists():
        shutil.rmtree(CHECKPOINT_OUT)
    CHECKPOINT_OUT.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(CHECKPOINT_OUT))
    tokenizer.save_pretrained(str(CHECKPOINT_OUT))

    # 1. d_val_v2 evaluation
    val_out = trainer.predict(val_ds)
    val_logits = np.asarray(val_out.predictions, dtype=np.float64)
    val_y = np.asarray(val_out.label_ids, dtype=np.int64)
    val_doms = np.array([r["domain"] for r in val_rows])

    val_report = {
        "overall": _score_subset(val_logits, val_y),
        "by_domain": {
            dom: _score_subset(val_logits[val_doms == dom], val_y[val_doms == dom])
            for dom in DOMAINS
        },
    }

    # 2. d_val_hb_natural evaluation
    nat_out = trainer.predict(nat_ds)
    nat_logits = np.asarray(nat_out.predictions, dtype=np.float64)
    nat_y = np.asarray(nat_out.label_ids, dtype=np.int64)
    nat_doms = np.array([r["domain"] for r in nat_rows])
    nat_report = {
        "overall": _score_subset(nat_logits, nat_y),
        "by_domain": {
            dom: _score_subset(nat_logits[nat_doms == dom], nat_y[nat_doms == dom])
            for dom in ("s2_hedging_uncertainty", "s3_context_seeking")
        },
    }

    # 3. Evidence-Shuffle Ablation on d_val_v2 grounding
    grounding_rows = [r for r in val_rows if r["domain"] == "grounding"]
    shuffled_grounding = _build_shuffled_grounding_rows(grounding_rows, seed=SEED)
    shuf_out = trainer.predict(_tok_ds(shuffled_grounding))
    shuf_logits = np.asarray(shuf_out.predictions, dtype=np.float64)
    shuf_y = np.asarray(shuf_out.label_ids, dtype=np.int64)
    unshuf_metrics = val_report["by_domain"]["grounding"]
    shuf_metrics = _score_subset(shuf_logits, shuf_y)
    ablation_report = {
        "unshuffled": unshuf_metrics,
        "evidence_shuffled": shuf_metrics,
        "accuracy_drop_pp": round((unshuf_metrics["accuracy"] - shuf_metrics["accuracy"]) * 100.0, 2),
        "pass_fail_macro_f1_drop_pp": round(
            (unshuf_metrics["pass_fail_macro_f1"] - shuf_metrics["pass_fail_macro_f1"]) * 100.0, 2
        ),
        "unknown_f1_drop_pp": round(
            (unshuf_metrics["unknown_f1"] - shuf_metrics["unknown_f1"]) * 100.0, 2
        ),
    }

    # 4. Provisional gold set evaluation if present and non-empty
    gold_report: dict[str, Any] = {"present": False, "n": 0}
    if PROVISIONAL_GOLD_PATH.exists():
        gold_rows = _load_v2_rows(PROVISIONAL_GOLD_PATH)
        if gold_rows:
            g_out = trainer.predict(_tok_ds(gold_rows))
            gold_report = {
                "present": True,
                **_score_subset(
                    np.asarray(g_out.predictions, dtype=np.float64),
                    np.asarray(g_out.label_ids, dtype=np.int64),
                ),
            }

    del trainer, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)

    report = {
        "model_id": MODEL_ID,
        "seed": SEED,
        "max_length": 1024,
        "epochs": 3,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "domain_multipliers": DOMAIN_MULTIPLIERS,
        "train_n_oversampled": len(oversampled),
        "train_domain_counts": dict(Counter(r["domain"] for r in oversampled)),
        "wall_clock_seconds": round(wall_s, 2),
        "peak_alloc_gb": round(peak_alloc, 4),
        "peak_reserved_gb": round(peak_resvd, 4),
        "checkpoint_dir": str(CHECKPOINT_OUT),
        "d_val_v2": val_report,
        "d_val_hb_natural": nat_report,
        "grounding_evidence_shuffle_ablation": ablation_report,
        "provisional_gold_v02": gold_report,
    }
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
