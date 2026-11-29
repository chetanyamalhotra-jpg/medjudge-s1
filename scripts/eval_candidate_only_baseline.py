"""Candidate-only grounding shortcut baseline (strips Knowledge abstract completely)."""

from __future__ import annotations

import gc
import json
import math
import re
import shutil
import time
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
    TrainingArguments,
)

from medjudge.eval.benchmarks import compute_brier_score, compute_ece
from medjudge.schemas.models import Verdict
from medjudge.training.env_guard import check_peak_vram_budget, validate_training_guardrails
from medjudge.training.train_lora import inspect_lora_target_modules, validate_base_model

MODEL_ID = "thomas-sounack/BioClinical-ModernBERT-base"
D_TRAIN_PATH = Path("data/processed/d_train.jsonl")
D_VAL_PATH = Path("data/processed/d_val.jsonl")
OUT_REPORT = Path("artifacts/v02_prep/candidate_only_baseline_report.json")
LABEL_MAP = {Verdict.PASS.value: 0, Verdict.FAIL.value: 1}

_MH_RE = re.compile(
    r"\[REFERENCE_CONTEXT\]\s*Question:\s*(.*?)\nKnowledge:\s*.*?\n\n\[CANDIDATE_RESPONSE\]\n(.*)\Z",
    flags=re.DOTALL,
)

CANONICAL_FULL_EVIDENCE = {
    "medhallu_overall": {"accuracy": 0.9657, "pass_fail_macro_f1": 0.9639},
    "pqa_labeled": {"accuracy": 0.9670, "pass_fail_macro_f1": 0.9643},
    "pqa_artificial": {"accuracy": 0.9656, "pass_fail_macro_f1": 0.9639},
}


def _strip_knowledge_to_candidate_only(raw_text: str) -> str:
    m = _MH_RE.search(raw_text)
    if not m:
        raise ValueError("Unexpected MedHallu record text format; cannot strip Knowledge")
    question = m.group(1).strip()
    candidate = m.group(2).strip()
    formatted = (
        "[RUBRIC_CRITERION]\n"
        "ID: s2_medhallu_grounding_candidate_only\n"
        "Prompt: Evaluate candidate response without reference abstract.\n\n"
        f"Question: {question}\n\n"
        f"[CANDIDATE_RESPONSE]\n{candidate}"
    )
    assert "Knowledge:" not in formatted, "Source abstract leaked into candidate-only input!"
    return formatted


def _load_candidate_only(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("dataset_name") != "medhallu":
                continue
            if obj.get("label") not in LABEL_MAP:
                continue
            rows.append(
                {
                    "text": _strip_knowledge_to_candidate_only(obj["text"]),
                    "label": LABEL_MAP[obj["label"]],
                    "config": str(obj.get("metadata", {}).get("config", "")),
                }
            )
    return rows


def _softmax_2(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def _eval_split(logits: np.ndarray, labels: np.ndarray, ref_key: str) -> dict[str, Any]:
    probs = _softmax_2(logits)
    preds = np.argmax(probs, axis=-1)
    per_f1 = f1_score(labels, preds, labels=[0, 1], average=None, zero_division=0)
    macro_f1 = float(np.mean(per_f1))
    acc = float(np.mean(preds == labels))
    auroc = float(roc_auc_score(labels, probs[:, 1]))
    fail_rec = float(recall_score(labels, preds, labels=[1], average=None, zero_division=0)[0])
    ref = CANONICAL_FULL_EVIDENCE[ref_key]
    return {
        "n": int(len(labels)),
        "auroc": round(auroc, 4),
        "accuracy": round(acc, 4),
        "pass_fail_macro_f1": round(macro_f1, 4),
        "pass_f1": round(float(per_f1[0]), 4),
        "fail_f1": round(float(per_f1[1]), 4),
        "fail_recall": round(fail_rec, 4),
        "ece": round(compute_ece(probs, labels), 4),
        "brier_score": round(compute_brier_score(probs, labels), 4),
        "full_evidence_ref_accuracy": ref["accuracy"],
        "full_evidence_ref_macro_f1": ref["pass_fail_macro_f1"],
        "accuracy_gap_vs_full_evidence_pp": round((ref["accuracy"] - acc) * 100.0, 2),
        "macro_f1_gap_vs_full_evidence_pp": round((ref["pass_fail_macro_f1"] - macro_f1) * 100.0, 2),
        "shortcut_detected": bool(auroc > 0.60),
    }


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

    train_rows = _load_candidate_only(D_TRAIN_PATH)
    val_rows = _load_candidate_only(D_VAL_PATH)

    train_ds = Dataset.from_list([{"text": r["text"], "label": r["label"]} for r in train_rows]).map(
        lambda b: tokenizer(b["text"], truncation=True, max_length=512),
        batched=True,
        remove_columns=["text"],
    )
    val_ds = Dataset.from_list([{"text": r["text"], "label": r["label"]} for r in val_rows]).map(
        lambda b: tokenizer(b["text"], truncation=True, max_length=512),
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
    total_steps = steps_per_epoch * 2
    warmup_steps = max(1, int(round(0.06 * total_steps)))

    work_dir = Path("artifacts/v02_prep/_tmp_candidate_only")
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
        num_train_epochs=2.0,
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
    configs = np.array([str(r["config"]) for r in val_rows])

    overall_res = _eval_split(logits, labels, "medhallu_overall")
    lab_mask = configs == "pqa_labeled"
    art_mask = configs == "pqa_artificial"
    labeled_res = _eval_split(logits[lab_mask], labels[lab_mask], "pqa_labeled")
    artificial_res = _eval_split(logits[art_mask], labels[art_mask], "pqa_artificial")

    del trainer, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if work_dir.exists():
        shutil.rmtree(work_dir, ignore_errors=True)

    any_shortcut = bool(
        labeled_res["shortcut_detected"] or artificial_res["shortcut_detected"]
    )
    report = {
        "model_id": MODEL_ID,
        "train_n": len(train_rows),
        "val_n": len(val_rows),
        "max_length": 512,
        "epochs": 2,
        "wall_clock_seconds": round(wall_s, 2),
        "peak_alloc_gb": round(peak_alloc, 4),
        "peak_reserved_gb": round(peak_resvd, 4),
        "gate_auroc_threshold": 0.60,
        "shortcut_detected": any_shortcut,
        "gate_passed": not any_shortcut,
        "results": {
            "medhallu_overall": overall_res,
            "pqa_labeled": labeled_res,
            "pqa_artificial": artificial_res,
        },
    }
    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
