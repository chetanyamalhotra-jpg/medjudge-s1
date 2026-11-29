"""Stage 1 Option 1: Clean CC-BY-4.0 NLI Pretraining on BioClinical-ModernBERT-base (MIT)."""

from __future__ import annotations

import json
import math
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import datasets
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, f1_score, recall_score, roc_auc_score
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
from medjudge.training.license_quarantine import assert_dataset_allowed
from medjudge.training.train_lora import validate_base_model

MODEL_ID = "thomas-sounack/BioClinical-ModernBERT-base"
STAGE1_OUT = Path("artifacts/v02_modernbert_wanli_nli")
REPORT_OUT = Path("artifacts/v02_prep/modernbert_wanli_stage1_report.json")
D_VAL_G2 = Path("data/processed_g2/d_val_g2.jsonl")
D_VAL_V1 = Path("data/processed/d_val.jsonl")

SEED = 42
WANLI_MAX_LEN = 256
EVAL_MAX_LEN = 1024
EPOCHS = 2
HALT_MIN_MACRO_F1 = 0.65

WANLI_LABEL_MAP = {"entailment": 0, "contradiction": 1, "neutral": 2}
MEDJUDGE_MAP = {Verdict.PASS.value: 0, Verdict.FAIL.value: 1, Verdict.UNKNOWN.value: 2}
LABEL_NAMES = [Verdict.PASS.value, Verdict.FAIL.value, Verdict.UNKNOWN.value]

_G2_TEXT_RE = re.compile(
    r"\[REFERENCE_CONTEXT\]\s*Knowledge:\s*(.*?)\n\n\[CANDIDATE_RESPONSE\]\n(.*)\Z",
    flags=re.DOTALL,
)
_V1_MH_RE = re.compile(
    r"\[REFERENCE_CONTEXT\]\s*Question:\s*.*?\nKnowledge:\s*(.*?)\n\n\[CANDIDATE_RESPONSE\]\n(.*)\Z",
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
    """Full fine-tuning Trainer with inverse-frequency FP32 CrossEntropyLoss."""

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


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(shifted)
    return e / np.sum(e, axis=-1, keepdims=True)


def _score_3class(logits: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    probs = _softmax(logits)
    preds = np.argmax(probs, axis=-1)
    per_f1 = f1_score(labels, preds, labels=[0, 1, 2], average=None, zero_division=0)
    pf_mask = (labels == 0) | (labels == 1)
    pf_auroc = None
    pf_macro_f1 = None
    fail_recall = None
    if np.any(pf_mask):
        sl = labels[pf_mask]
        sp = preds[pf_mask]
        sprob = probs[pf_mask]
        pf_f1 = f1_score(sl, sp, labels=[0, 1], average=None, zero_division=0)
        pf_macro_f1 = round(float(0.5 * (pf_f1[0] + pf_f1[1])), 4)
        fail_recall = round(
            float(recall_score(sl, sp, labels=[1], average=None, zero_division=0)[0]),
            4,
        )
        if len(np.unique(sl)) > 1:
            cond_fail = sprob[:, 1] / np.clip(sprob[:, 0] + sprob[:, 1], 1e-12, None)
            pf_auroc = round(float(roc_auc_score(sl, cond_fail)), 4)

    return {
        "n": int(len(labels)),
        "accuracy": round(float(np.mean(preds == labels)), 4),
        "macro_f1_3class": round(float(np.mean(per_f1)), 4),
        "pass_fail_macro_f1": pf_macro_f1,
        "pass_entail_f1": round(float(per_f1[0]), 4),
        "fail_contra_f1": round(float(per_f1[1]), 4),
        "unknown_neutral_f1": round(float(per_f1[2]), 4),
        "fail_recall": fail_recall,
        "pass_fail_auroc": pf_auroc,
        "confusion_matrix": confusion_matrix(labels, preds, labels=[0, 1, 2]).tolist(),
    }


def _predict_pairs(
    model: Any,
    tokenizer: Any,
    premises: list[str],
    hypotheses: list[str],
    device: torch.device,
    max_length: int,
    batch_size: int = 16,
) -> np.ndarray:
    model.eval()
    chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(premises), batch_size):
            enc = tokenizer(
                premises[start : start + batch_size],
                hypotheses[start : start + batch_size],
                padding=True,
                truncation="only_first",
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            chunks.append(model(**enc).logits.float().cpu().numpy())
    return np.concatenate(chunks, axis=0)


def main() -> int:
    assert_dataset_allowed("wanli", purpose="train")
    validate_base_model(MODEL_ID)
    env_cfg = validate_training_guardrails(
        use_flash_attn=False,
        torch_compile=False,
        attn_implementation="sdpa",
        dataloader_num_workers=0,
        prefer_bf16=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    wanli_tr = datasets.load_dataset("alisawuffles/WANLI", split="train")
    wanli_te = datasets.load_dataset("alisawuffles/WANLI", split="test")

    def _map_wanli(batch: dict[str, Any]) -> dict[str, Any]:
        enc = tokenizer(
            batch["premise"],
            batch["hypothesis"],
            truncation="only_first",
            max_length=WANLI_MAX_LEN,
        )
        enc["label"] = [WANLI_LABEL_MAP[str(g).lower()] for g in batch["gold"]]
        return enc

    train_ds = wanli_tr.map(_map_wanli, batched=True, remove_columns=wanli_tr.column_names)
    test_ds = wanli_te.map(_map_wanli, batched=True, remove_columns=wanli_te.column_names)

    counts = Counter(WANLI_LABEL_MAP[str(g).lower()] for g in wanli_tr["gold"])
    total = sum(counts.values())
    raw_w = [total / (3.0 * max(1, counts[i])) for i in range(3)]
    mean_w = sum(raw_w) / 3.0
    norm_w = [w / mean_w for w in raw_w]
    class_weights_t = torch.tensor(norm_w, dtype=torch.float32)

    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    np.random.seed(SEED)

    # Full fine-tuning in FP32 master weights with bf16 AMP
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID,
        num_labels=3,
        attn_implementation=env_cfg.attn_implementation,
        dtype=torch.float32,
    )
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    steps_per_epoch = max(1, math.ceil(len(train_ds) / (8 * 4)))
    total_steps = steps_per_epoch * EPOCHS
    warmup_steps = max(1, int(round(0.06 * total_steps)))

    if STAGE1_OUT.exists():
        for p in STAGE1_OUT.glob("*"):
            if p.is_file():
                p.unlink()
    STAGE1_OUT.mkdir(parents=True, exist_ok=True)
    tmp_dir = STAGE1_OUT / "_tmp_trainer"

    def _compute_metrics(eval_pred: Any) -> dict[str, float]:
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        per_f1 = f1_score(labels, preds, labels=[0, 1, 2], average=None, zero_division=0)
        return {
            "accuracy": float(np.mean(preds == labels)),
            "macro_f1_3class": float(np.mean(per_f1)),
            "contra_f1": float(per_f1[1]),
        }

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    trainer = ClassWeightedTrainer(
        model=model,
        class_weights=class_weights_t,
        args=TrainingArguments(
            output_dir=str(tmp_dir),
            num_train_epochs=EPOCHS,
            optim="adamw_torch",
            learning_rate=3e-5,
            weight_decay=0.01,
            lr_scheduler_type="cosine",
            warmup_steps=warmup_steps,
            per_device_train_batch_size=8,
            per_device_eval_batch_size=16,
            gradient_accumulation_steps=4,
            bf16=env_cfg.use_bf16,
            fp16=False,
            dataloader_num_workers=0,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="macro_f1_3class",
            greater_is_better=True,
            save_total_limit=1,
            logging_steps=200,
            seed=SEED,
            torch_compile=False,
            report_to=[],
        ),
        train_dataset=train_ds,
        eval_dataset=test_ds,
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

    trainer.save_model(str(STAGE1_OUT))
    tokenizer.save_pretrained(str(STAGE1_OUT))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eval_model = trainer.model.to(device)
    if env_cfg.use_bf16:
        eval_model = eval_model.to(torch.bfloat16)

    # Eval 1: WANLI test
    wt_logits = _predict_pairs(
        eval_model,
        tokenizer,
        list(wanli_te["premise"]),
        list(wanli_te["hypothesis"]),
        device,
        WANLI_MAX_LEN,
        batch_size=16,
    )
    wt_lbls = np.array([WANLI_LABEL_MAP[str(g).lower()] for g in wanli_te["gold"]], dtype=int)
    wt_stats = _score_3class(wt_logits, wt_lbls)

    # Eval 2: Zero-shot evidence_inference (d_val_g2)
    ei_rows: list[tuple[str, str, int]] = []
    with D_VAL_G2.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            obj = json.loads(line)
            if (obj.get("metadata") or {}).get("corpus") != "evidence_inference":
                continue
            m = _G2_TEXT_RE.search(str(obj["text"]))
            if m:
                ei_rows.append((m.group(1).strip(), m.group(2).strip(), MEDJUDGE_MAP[str(obj["label"])]))
    ei_logits = _predict_pairs(
        eval_model,
        tokenizer,
        [x[0] for x in ei_rows],
        [x[1] for x in ei_rows],
        device,
        EVAL_MAX_LEN,
        batch_size=8,
    )
    ei_stats = _score_3class(ei_logits, np.array([x[2] for x in ei_rows], dtype=int))

    # Eval 3: Zero-shot MedHallu pqa_labeled (d_val.jsonl)
    mh_rows: list[tuple[str, str, int]] = []
    if D_VAL_V1.exists():
        with D_VAL_V1.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                obj = json.loads(line)
                if obj.get("dataset_name") != "medhallu" or (obj.get("metadata") or {}).get("config") != "pqa_labeled":
                    continue
                m = _V1_MH_RE.search(str(obj["text"]))
                if m:
                    mh_rows.append((m.group(1).strip(), m.group(2).strip(), MEDJUDGE_MAP[str(obj["label"])]))
    mh_stats: dict[str, Any] = {"present": False, "n": 0}
    if mh_rows:
        mh_logits = _predict_pairs(
            eval_model,
            tokenizer,
            [x[0] for x in mh_rows],
            [x[1] for x in mh_rows],
            device,
            EVAL_MAX_LEN,
            batch_size=8,
        )
        mh_stats = {"present": True, **_score_3class(mh_logits, np.array([x[2] for x in mh_rows], dtype=int))}

    gate_passed = bool(wt_stats["macro_f1_3class"] >= HALT_MIN_MACRO_F1)
    report = {
        "base_model_id": MODEL_ID,
        "pretrain_dataset": "alisawuffles/WANLI",
        "license": "MIT (model) + CC-BY-4.0 (WANLI)",
        "release_eligible": True,
        "seed": SEED,
        "epochs": EPOCHS,
        "wanli_max_length": WANLI_MAX_LEN,
        "train_n": len(train_ds),
        "class_weights_normalized": {
            "PASS_entail": round(float(norm_w[0]), 4),
            "FAIL_contra": round(float(norm_w[1]), 4),
            "UNKNOWN_neutral": round(float(norm_w[2]), 4),
        },
        "wall_clock_seconds": elapsed,
        "peak_alloc_gb": peak_alloc,
        "peak_reserved_gb": peak_reserved,
        "checkpoint_dir": str(STAGE1_OUT),
        "halt_gate_min_macro_f1": HALT_MIN_MACRO_F1,
        "halt_gate_passed": gate_passed,
        "wanli_test": wt_stats,
        "zero_shot_d_val_g2_evidence_inference": ei_stats,
        "zero_shot_v1_medhallu_pqa_labeled": mh_stats,
    }
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if gate_passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
