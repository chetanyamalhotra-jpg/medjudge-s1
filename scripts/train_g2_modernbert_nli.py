"""Stage 2 Option 1: Corpus-stratified balanced grounding fine-tune over WANLI-pretrained ModernBERT."""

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
from medjudge.training.train_lora import inspect_lora_target_modules

STAGE1_CKPT = Path("artifacts/v02_modernbert_wanli_nli")
D_TRAIN_G2 = Path("data/processed_g2/d_train_g2.jsonl")
D_VAL_G2 = Path("data/processed_g2/d_val_g2.jsonl")
SPAN_SIDECAR = Path("artifacts/v02_prep/g2_span_survival.json")
CHECKPOINT_OUT = Path("artifacts/v02_g2_modernbert_wanli_seed42")
META_OUT = Path("artifacts/v02_prep/g2_modernbert_wanli_train_meta.json")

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


class WeightedDataCollator:
    """DataCollatorWithPadding that preserves per-example float32 sample_weight."""

    def __init__(self, tokenizer: Any) -> None:
        self.base_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        weights = [float(f.get("sample_weight", 1.0)) for f in features]
        cleaned = [{k: v for k, v in f.items() if k != "sample_weight"} for f in features]
        batch = self.base_collator(cleaned)
        batch["sample_weight"] = torch.tensor(weights, dtype=torch.float32)
        return batch


class PerSampleWeightedTrainer(Trainer):
    """HuggingFace Trainer using per-sample corpus-stratified balanced FP32 loss."""

    def compute_loss(
        self,
        model: Any,
        inputs: dict[str, Any],
        return_outputs: bool = False,
        **kwargs: Any,
    ) -> Any:
        labels = inputs["labels"]
        sample_weight = inputs.get("sample_weight")
        model_inputs = {k: v for k, v in inputs.items() if k not in ("labels", "sample_weight")}
        outputs = model(**model_inputs)
        logits = outputs.logits
        per_loss = F.cross_entropy(logits.float(), labels.long(), reduction="none")
        if sample_weight is not None:
            per_loss = per_loss * sample_weight.to(device=logits.device, dtype=torch.float32)
        loss = per_loss.mean()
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
    if not (STAGE1_CKPT / "config.json").exists():
        raise FileNotFoundError(f"Stage 1 WANLI checkpoint missing at {STAGE1_CKPT}")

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

    # Corpus-stratified balanced weights: equal total gradient (1/6) for every (corpus, label) cell
    cell_counts = Counter((r["corpus"], int(r["label"])) for r in train_rows)
    n_cells = max(1, len(cell_counts))
    n_total = len(train_rows)
    raw_weights = [n_total / (n_cells * max(1, cell_counts[(r["corpus"], int(r["label"]))])) for r in train_rows]
    mean_w = sum(raw_weights) / max(1, len(raw_weights))
    norm_weights = [w / mean_w for w in raw_weights]
    for r, w in zip(train_rows, norm_weights, strict=True):
        r["sample_weight"] = float(w)
    for r in val_rows:
        r["sample_weight"] = 1.0

    tokenizer = AutoTokenizer.from_pretrained(str(STAGE1_CKPT))
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    np.random.seed(SEED)

    model = AutoModelForSequenceClassification.from_pretrained(
        str(STAGE1_CKPT),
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

    def _tok_ds(rows: list[dict[str, Any]]) -> Dataset:
        ds = Dataset.from_list(
            [
                {
                    "knowledge": r["knowledge"],
                    "candidate": r["candidate"],
                    "label": int(r["label"]),
                    "sample_weight": float(r["sample_weight"]),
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

    ei_mask = np.array([r["corpus"] == "evidence_inference" for r in val_rows], dtype=bool)
    rt_mask = np.array([r["corpus"] == "ragtruth" for r in val_rows], dtype=bool)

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
        overall_f1 = f1_score(labels, preds, labels=[0, 1, 2], average=None, zero_division=0)
        ei_f1 = f1_score(
            labels[ei_mask], preds[ei_mask], labels=[0, 1, 2], average=None, zero_division=0
        )
        rt_f1 = f1_score(
            labels[rt_mask], preds[rt_mask], labels=[0, 1, 2], average=None, zero_division=0
        )
        ei_macro = float(np.mean(ei_f1))
        rt_macro = float(np.mean(rt_f1))
        return {
            "macro_f1_3class": float(np.mean(overall_f1)),
            "ei_macro_f1_3class": ei_macro,
            "rt_macro_f1_3class": rt_macro,
            "balanced_corpus_macro_f1": 0.5 * (ei_macro + rt_macro),
        }

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    trainer = PerSampleWeightedTrainer(
        model=peft_model,
        args=TrainingArguments(
            output_dir=str(tmp_dir),
            num_train_epochs=EPOCHS,
            learning_rate=5e-5,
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
            remove_unused_columns=False,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="balanced_corpus_macro_f1",
            greater_is_better=True,
            save_total_limit=1,
            logging_steps=50,
            seed=SEED,
            torch_compile=False,
            report_to=[],
        ),
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=WeightedDataCollator(tokenizer=tokenizer),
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

    cell_weights_summary = {
        f"{c}:{k}": round(
            float(
                next(r["sample_weight"] for r in train_rows if r["corpus"] == c and r["label"] == k)
            ),
            4,
        )
        for c, k in sorted(cell_counts.keys())
    }
    meta = {
        "stage1_base_checkpoint": str(STAGE1_CKPT),
        "license": "MIT + CC-BY-4.0 (BioClinical-ModernBERT + WANLI)",
        "release_eligible": True,
        "seed": SEED,
        "epochs": EPOCHS,
        "max_length": MAX_LENGTH,
        "lora_r": 32,
        "lora_alpha": 64,
        "lr": 5e-5,
        "train_n_raw": len(raw_train),
        "train_n_used": len(train_rows),
        "filtered_ragtruth_truncated_1024": filtered_truncated,
        "corpus_stratified_cell_weights": cell_weights_summary,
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
