"""Step 2: Release-candidate 1-seed BioClinical-ModernBERT-base (MIT, 1024 ctx) on processed_g2."""

from __future__ import annotations

import json
import math
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from sklearn.metrics import f1_score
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
D_TRAIN_G2 = Path("data/processed_g2/d_train_g2.jsonl")
D_VAL_G2 = Path("data/processed_g2/d_val_g2.jsonl")
SPAN_SIDECAR = Path("artifacts/v02_prep/g2_span_survival.json")
CHECKPOINT_OUT = Path("artifacts/v02_g2_modernbert_seed42")
META_OUT = Path("artifacts/v02_prep/g2_modernbert_train_meta.json")

SEED = 42
MAX_LENGTH = 1024
EPOCHS = 3
LABEL_MAP = {Verdict.PASS.value: 0, Verdict.FAIL.value: 1, Verdict.UNKNOWN.value: 2}

_G2_TEXT_RE = re.compile(
    r"\[REFERENCE_CONTEXT\]\s*Knowledge:\s*(.*?)\n\n\[CANDIDATE_RESPONSE\]\n(.*)\Z",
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


class ClassWeightedTrainer(Trainer):
    """HuggingFace Trainer with inverse-frequency class weights in FP32 CrossEntropyLoss."""

    def __init__(self, *args: Any, class_weights: torch.Tensor, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(
        self,
        model: Any,
        inputs: dict[str, Any],
        return_outputs: bool = False,
        **kwargs: Any,
    ) -> Any:
        labels = inputs["labels"]
        model_inputs = {k: v for k, v in inputs.items() if k != "labels"}
        outputs = model(**model_inputs)
        logits = outputs.logits
        loss = F.cross_entropy(
            logits.float(),
            labels.long(),
            weight=self.class_weights.to(device=logits.device, dtype=torch.float32),
        )
        return (loss, outputs) if return_outputs else loss


def _load_g2_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            obj = json.loads(line)
            m = _G2_TEXT_RE.search(str(obj["text"]))
            if not m:
                raise ValueError(f"Unexpected g2 record format: {obj.get('record_id')}")
            lbl_str = str(obj.get("label") or obj.get("verdict"))
            meta = obj.get("metadata") or {}
            rows.append(
                {
                    "record_id": str(obj["record_id"]),
                    "corpus": str(meta.get("corpus", "unknown")),
                    "knowledge": m.group(1).strip(),
                    "candidate": m.group(2).strip(),
                    "label_str": lbl_str,
                    "label": LABEL_MAP[lbl_str],
                }
            )
    return rows


def main() -> int:
    validate_base_model(MODEL_ID)
    env_cfg = validate_training_guardrails(
        use_flash_attn=False,
        torch_compile=False,
        attn_implementation="sdpa",
        dataloader_num_workers=0,
        prefer_bf16=True,
    )
    dtype = torch.bfloat16 if env_cfg.use_bf16 else torch.float32

    span_map: dict[str, Any] = {}
    if SPAN_SIDECAR.exists():
        span_map = json.loads(SPAN_SIDECAR.read_text(encoding="utf-8"))

    raw_train = _load_g2_rows(D_TRAIN_G2)
    train_rows: list[dict[str, Any]] = []
    filtered_truncated = 0
    for r in raw_train:
        if r["corpus"] == "ragtruth" and r["label_str"] in ("FAIL", "UNKNOWN"):
            meta_sp = span_map.get(r["record_id"])
            if meta_sp is not None and not bool(meta_sp.get("span_survives_1024", True)):
                filtered_truncated += 1
                continue
        train_rows.append(r)

    val_rows = _load_g2_rows(D_VAL_G2)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    np.random.seed(SEED)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID,
        num_labels=3,
        attn_implementation=env_cfg.attn_implementation,
        dtype=dtype,
    )
    model.enable_input_require_grads()
    targets = inspect_lora_target_modules(model, ("Wqkv", "Wo", "Wi"))
    top_children = {n for n, _ in model.named_children()}
    save_mods = [m for m in ("classifier", "head") if m in top_children]

    peft_model = get_peft_model(
        model,
        LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=32,
            lora_alpha=64,
            lora_dropout=0.05,
            target_modules=targets,
            modules_to_save=save_mods,
        ),
    )

    counts = Counter(int(r["label"]) for r in train_rows)
    total = sum(counts.values())
    raw_w = [total / (3.0 * max(1, counts[idx])) for idx in range(3)]
    mean_w = sum(raw_w) / 3.0
    norm_w = [w / mean_w for w in raw_w]
    class_weights_t = torch.tensor(norm_w, dtype=torch.float32)

    def _tok_ds(rows: list[dict[str, Any]]) -> Dataset:
        ds = Dataset.from_list(
            [
                {
                    "knowledge": r["knowledge"],
                    "candidate": r["candidate"],
                    "label": int(r["label"]),
                }
                for r in rows
            ]
        )
        return ds.map(
            lambda b: tokenizer(
                b["knowledge"],
                b["candidate"],
                truncation="only_first",
                max_length=MAX_LENGTH,
            ),
            batched=True,
            remove_columns=["knowledge", "candidate"],
        )

    train_ds = _tok_ds(train_rows)
    val_ds = _tok_ds(val_rows)

    steps_per_epoch = max(1, math.ceil(len(train_ds) / (4 * 8)))
    total_steps = steps_per_epoch * EPOCHS
    warmup_steps = max(1, int(round(0.1 * total_steps)))

    if CHECKPOINT_OUT.exists():
        for p in CHECKPOINT_OUT.glob("*"):
            if p.is_file():
                p.unlink()
    CHECKPOINT_OUT.mkdir(parents=True, exist_ok=True)
    tmp_dir = CHECKPOINT_OUT / "_tmp_trainer"

    def _compute_metrics(eval_pred: Any) -> dict[str, float]:
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        per_f1 = f1_score(labels, preds, labels=[0, 1, 2], average=None, zero_division=0)
        return {
            "macro_f1_3class": float(np.mean(per_f1)),
            "pass_fail_macro_f1": float(0.5 * (per_f1[0] + per_f1[1])),
            "unknown_f1": float(per_f1[2]),
        }

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    trainer = ClassWeightedTrainer(
        model=peft_model,
        class_weights=class_weights_t,
        args=TrainingArguments(
            output_dir=str(tmp_dir),
            num_train_epochs=EPOCHS,
            learning_rate=1e-4,
            lr_scheduler_type="cosine",
            warmup_steps=warmup_steps,
            per_device_train_batch_size=4,
            per_device_eval_batch_size=8,
            gradient_accumulation_steps=8,
            bf16=env_cfg.use_bf16,
            fp16=False,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            dataloader_num_workers=0,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="macro_f1_3class",
            greater_is_better=True,
            save_total_limit=1,
            logging_steps=50,
            seed=SEED,
            torch_compile=False,
            report_to=[],
        ),
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=_compute_metrics,
        callbacks=[_NanGuardCallback()],
    )
    trainer.train()
    peak_alloc = round(check_peak_vram_budget(3.40), 4)
    peak_reserved = (
        round(torch.cuda.max_memory_reserved() / (1024.0**3), 4)
        if torch.cuda.is_available()
        else 0.0
    )
    elapsed = round(time.perf_counter() - t0, 2)

    trainer.save_model(str(CHECKPOINT_OUT))
    tokenizer.save_pretrained(str(CHECKPOINT_OUT))

    meta = {
        "model_id": MODEL_ID,
        "license": "MIT",
        "release_eligible": True,
        "seed": SEED,
        "epochs": EPOCHS,
        "max_length": MAX_LENGTH,
        "lora_r": 32,
        "lora_alpha": 64,
        "lora_targets": targets,
        "modules_to_save": save_mods,
        "train_n_raw": len(raw_train),
        "train_n_used": len(train_rows),
        "filtered_ragtruth_truncated_1024": filtered_truncated,
        "class_weights_medjudge": {
            "PASS": round(float(norm_w[0]), 4),
            "FAIL": round(float(norm_w[1]), 4),
            "UNKNOWN": round(float(norm_w[2]), 4),
        },
        "wall_clock_seconds": elapsed,
        "peak_alloc_gb": peak_alloc,
        "peak_reserved_gb": peak_reserved,
        "checkpoint_dir": str(CHECKPOINT_OUT),
    }
    META_OUT.parent.mkdir(parents=True, exist_ok=True)
    META_OUT.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
