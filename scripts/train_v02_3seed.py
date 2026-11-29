"""3-seed LoRA training of BioClinical-ModernBERT-base with domain-weighted sampling on v0.2."""

from __future__ import annotations

import gc
import json
import math
import random
import shutil
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from sklearn.metrics import f1_score, recall_score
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

LABEL_MAP = {Verdict.PASS.value: 0, Verdict.FAIL.value: 1, Verdict.UNKNOWN.value: 2}
MODEL_ID = "thomas-sounack/BioClinical-ModernBERT-base"
D_TRAIN_V2 = Path("data/processed_v2/d_train_v2.jsonl")
D_VAL_V2 = Path("data/processed_v2/d_val_v2.jsonl")
BEST_LORA_DIR = Path("artifacts/v02_bioclinical_lora")
REPORT_PATH = Path("artifacts/v02_bioclinical_int8/three_seed_report.json")

SEEDS = (42, 1337, 2026)
DOMAIN_MULTIPLIERS: dict[str, int] = {
    "grounding": 1,
    "s3_context_seeking": 3,
    "s2_hedging_uncertainty": 6,
}
DOMAINS = ("grounding", "s2_hedging_uncertainty", "s3_context_seeking")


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
            domain = str((obj.get("metadata") or {}).get("domain", "unknown"))
            rows.append(
                {
                    "text": str(obj["text"]),
                    "label": LABEL_MAP[str(obj["label"])],
                    "domain": domain,
                }
            )
    return rows


def _oversample_train_rows(
    train_rows: list[dict[str, Any]], seed: int
) -> list[dict[str, Any]]:
    oversampled: list[dict[str, Any]] = []
    for row in train_rows:
        mult = DOMAIN_MULTIPLIERS.get(row["domain"], 1)
        for _ in range(mult):
            oversampled.append({"text": row["text"], "label": row["label"], "domain": row["domain"]})
    rng = random.Random(seed)
    rng.shuffle(oversampled)
    return oversampled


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
    preds = np.argmax(logits, axis=-1)
    per_f1 = f1_score(labels, preds, labels=[0, 1, 2], average=None, zero_division=0)
    fail_rec = float(recall_score(labels, preds, labels=[1], average=None, zero_division=0)[0])
    acc = float(np.mean(preds == labels))
    pf_macro_f1 = float(0.5 * (per_f1[0] + per_f1[1]))
    return {
        "n": int(len(labels)),
        "accuracy": round(acc, 4),
        "pass_fail_macro_f1": round(pf_macro_f1, 4),
        "unknown_f1": round(float(per_f1[2]), 4),
        "macro_f1_3class": round(float(np.mean(per_f1)), 4),
        "fail_recall": round(fail_rec, 4),
        "pass_f1": round(float(per_f1[0]), 4),
        "fail_f1": round(float(per_f1[1]), 4),
    }


def _aggregate_seed_metrics(seed_dicts: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    keys = ("accuracy", "pass_fail_macro_f1", "unknown_f1", "macro_f1_3class", "fail_recall")
    out: dict[str, dict[str, float]] = {}
    for k in keys:
        vals = np.array([float(d[k]) for d in seed_dicts], dtype=np.float64)
        out[k] = {
            "mean": round(float(np.mean(vals)), 4),
            "std": round(float(np.std(vals, ddof=0)), 4),
        }
    return out


def _train_single_seed(
    seed: int,
    train_rows: list[dict[str, Any]],
    val_ds: Dataset,
    val_domains: np.ndarray,
    tokenizer: Any,
    env_cfg: Any,
) -> tuple[dict[str, Any], float, Path]:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    sampled_train = _oversample_train_rows(train_rows, seed=seed)
    train_ds = Dataset.from_list(
        [{"text": r["text"], "label": r["label"]} for r in sampled_train]
    ).map(
        lambda b: tokenizer(b["text"], truncation=True, max_length=1024),
        batched=True,
        remove_columns=["text"],
    )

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
    total_steps = steps_per_epoch * 3
    warmup_steps = max(1, int(round(0.06 * total_steps)))

    tmp_dir = Path(f"artifacts/_tmp_v02_seed_{seed}")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)

    args = TrainingArguments(
        output_dir=str(tmp_dir),
        seed=seed,
        data_seed=seed,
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

    pred_out = trainer.predict(val_ds)
    logits = np.asarray(pred_out.predictions, dtype=np.float64)
    labels = np.asarray(pred_out.label_ids, dtype=np.int64)

    overall_metrics = _score_subset(logits, labels)
    per_domain_metrics: dict[str, Any] = {}
    for dom in DOMAINS:
        mask = val_domains == dom
        per_domain_metrics[dom] = _score_subset(logits[mask], labels[mask])

    best_seed_dir = Path(f"artifacts/_tmp_v02_best_seed_{seed}")
    if best_seed_dir.exists():
        shutil.rmtree(best_seed_dir)
    best_seed_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(best_seed_dir))
    tokenizer.save_pretrained(str(best_seed_dir))

    del trainer, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)

    seed_summary = {
        "seed": seed,
        "train_n_oversampled": len(sampled_train),
        "train_domain_counts": dict(Counter(r["domain"] for r in sampled_train)),
        "warmup_steps": warmup_steps,
        "total_steps": total_steps,
        "wall_clock_seconds": round(wall_s, 2),
        "peak_alloc_gb": round(peak_alloc, 4),
        "peak_reserved_gb": round(peak_resvd, 4),
        "overall": overall_metrics,
        "by_domain": per_domain_metrics,
    }
    return seed_summary, float(overall_metrics["macro_f1_3class"]), best_seed_dir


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

    train_rows = _load_v2_rows(D_TRAIN_V2)
    val_rows = _load_v2_rows(D_VAL_V2)
    val_domains = np.array([r["domain"] for r in val_rows])

    val_ds = Dataset.from_list(
        [{"text": r["text"], "label": r["label"]} for r in val_rows]
    ).map(
        lambda b: tokenizer(b["text"], truncation=True, max_length=1024),
        batched=True,
        remove_columns=["text"],
    )

    seed_results: list[dict[str, Any]] = []
    best_score = -1.0
    best_seed = SEEDS[0]
    best_dir: Path | None = None

    for seed in SEEDS:
        summary, score, seed_ckpt_dir = _train_single_seed(
            seed=seed,
            train_rows=train_rows,
            val_ds=val_ds,
            val_domains=val_domains,
            tokenizer=tokenizer,
            env_cfg=env_cfg,
        )
        seed_results.append(summary)
        print(f"Seed {seed} finished: overall={json.dumps(summary['overall'])}")
        if score > best_score:
            if best_dir is not None and best_dir.exists():
                shutil.rmtree(best_dir, ignore_errors=True)
            best_score = score
            best_seed = seed
            best_dir = seed_ckpt_dir
        else:
            if seed_ckpt_dir.exists():
                shutil.rmtree(seed_ckpt_dir, ignore_errors=True)

    if BEST_LORA_DIR.exists():
        shutil.rmtree(BEST_LORA_DIR)
    assert best_dir is not None and best_dir.exists()
    shutil.move(str(best_dir), str(BEST_LORA_DIR))

    report = {
        "model_id": MODEL_ID,
        "train_path": str(D_TRAIN_V2),
        "val_path": str(D_VAL_V2),
        "raw_train_n": len(train_rows),
        "val_n": len(val_rows),
        "domain_multipliers": DOMAIN_MULTIPLIERS,
        "seeds": list(SEEDS),
        "max_length": 1024,
        "epochs": 3,
        "batch_size": 4,
        "grad_accum": 8,
        "lr": 1e-4,
        "best_seed": best_seed,
        "best_lora_dir": str(BEST_LORA_DIR),
        "per_seed_results": seed_results,
        "aggregate_mean_std": {
            "overall": _aggregate_seed_metrics([s["overall"] for s in seed_results]),
            "by_domain": {
                dom: _aggregate_seed_metrics([s["by_domain"][dom] for s in seed_results])
                for dom in DOMAINS
            },
        },
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== 3-Seed LoRA Summary ===")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
