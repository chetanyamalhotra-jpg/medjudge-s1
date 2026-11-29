"""Step 3: DeBERTa-strength Knowledge-Only and Candidate-Only shortcut probes on processed_g2."""

from __future__ import annotations

import gc
import json
import math
import re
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
    TrainerCallback,
    TrainingArguments,
)

from medjudge.training.env_guard import check_peak_vram_budget, validate_training_guardrails

MODEL_ID = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
D_TRAIN_G2 = Path("data/processed_g2/d_train_g2.jsonl")
D_VAL_G2 = Path("data/processed_g2/d_val_g2.jsonl")
REPORT_OUT = Path("artifacts/v02_prep/g2_deberta_probes_report.json")
TMP_DIR = Path("artifacts/v02_prep/_tmp_g2_probes")

SEED = 42
MAX_LENGTH = 512
GATE_MAX_AUROC = 0.55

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


def _load_g2_pf_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            obj = json.loads(line)
            lbl_str = str(obj.get("label") or obj.get("verdict"))
            if lbl_str not in ("PASS", "FAIL"):
                continue
            m = _G2_TEXT_RE.search(str(obj["text"]))
            if not m:
                raise ValueError(f"Unexpected g2 format: {obj.get('record_id')}")
            meta = obj.get("metadata") or {}
            rows.append(
                {
                    "record_id": str(obj["record_id"]),
                    "corpus": str(meta.get("corpus", "unknown")),
                    "knowledge": m.group(1).strip(),
                    "candidate": m.group(2).strip(),
                    "binary_label": 0 if lbl_str == "PASS" else 1,
                }
            )
    return rows


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def _score_binary_pf(
    raw_logits: np.ndarray, binary_labels: np.ndarray, entail_idx: int, contra_idx: int
) -> dict[str, Any]:
    pf_logits = raw_logits[:, [entail_idx, contra_idx]]
    probs = _softmax(pf_logits)
    preds = np.argmax(probs, axis=-1)
    per_f1 = f1_score(binary_labels, preds, labels=[0, 1], average=None, zero_division=0)
    auroc = (
        round(float(roc_auc_score(binary_labels, probs[:, 1])), 4)
        if len(np.unique(binary_labels)) > 1
        else None
    )
    return {
        "n": int(len(binary_labels)),
        "auroc": auroc,
        "accuracy": round(float(np.mean(preds == binary_labels)), 4),
        "pass_fail_macro_f1": round(float(0.5 * (per_f1[0] + per_f1[1])), 4),
        "pass_f1": round(float(per_f1[0]), 4),
        "fail_f1": round(float(per_f1[1]), 4),
        "fail_recall": round(
            float(recall_score(binary_labels, preds, labels=[1], average=None, zero_division=0)[0]),
            4,
        ),
    }


def _run_probe(
    mode: str,
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    tokenizer: Any,
    use_bf16: bool,
) -> dict[str, Any]:
    dtype = torch.bfloat16 if use_bf16 else torch.float32
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    np.random.seed(SEED)

    base_model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID, dtype=dtype)
    l2i = {str(k).lower(): int(v) for k, v in dict(base_model.config.label2id).items()}
    entail_idx, contra_idx = l2i["entailment"], l2i["contradiction"]
    native_map = {0: entail_idx, 1: contra_idx}

    base_model.enable_input_require_grads()
    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["query_proj", "key_proj", "value_proj", "dense"],
        modules_to_save=["classifier", "pooler"],
    )
    peft_model = get_peft_model(base_model, lora_cfg)

    def _pair_inputs(r: dict[str, Any]) -> tuple[str, str]:
        if mode == "knowledge_only":
            return r["knowledge"], ""
        if mode == "candidate_only":
            return "", r["candidate"]
        raise ValueError(f"Unknown probe mode: {mode}")

    def _tok_ds(rows: list[dict[str, Any]]) -> Dataset:
        prem = [_pair_inputs(r)[0] for r in rows]
        hyp = [_pair_inputs(r)[1] for r in rows]
        ds = Dataset.from_list(
            [
                {
                    "premise": p,
                    "hypothesis": h,
                    "label": native_map[r["binary_label"]],
                }
                for r, p, h in zip(rows, prem, hyp, strict=True)
            ]
        )
        return ds.map(
            lambda b: tokenizer(
                b["premise"],
                b["hypothesis"],
                truncation=True,
                max_length=MAX_LENGTH,
            ),
            batched=True,
            remove_columns=["premise", "hypothesis"],
        )

    train_ds = _tok_ds(train_rows)
    val_ds = _tok_ds(val_rows)
    steps_per_epoch = max(1, math.ceil(len(train_ds) / (4 * 8)))
    total_steps = steps_per_epoch * 2
    warmup_steps = max(1, int(round(0.1 * total_steps)))

    out_dir = TMP_DIR / mode
    out_dir.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    trainer = Trainer(
        model=peft_model,
        args=TrainingArguments(
            output_dir=str(out_dir),
            num_train_epochs=2,
            learning_rate=5e-5,
            lr_scheduler_type="cosine",
            warmup_steps=warmup_steps,
            per_device_train_batch_size=4,
            per_device_eval_batch_size=8,
            gradient_accumulation_steps=8,
            bf16=use_bf16,
            fp16=False,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            dataloader_num_workers=0,
            eval_strategy="no",
            save_strategy="no",
            logging_steps=50,
            seed=SEED,
            torch_compile=False,
            report_to=[],
        ),
        train_dataset=train_ds,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        callbacks=[_NanGuardCallback()],
    )
    trainer.train()
    peak_alloc = round(check_peak_vram_budget(3.40), 4)
    peak_reserved = (
        round(torch.cuda.max_memory_reserved() / (1024.0**3), 4)
        if torch.cuda.is_available()
        else 0.0
    )

    peft_model.eval()
    peft_model.to(device)
    chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(val_rows), 8):
            batch_pairs = [_pair_inputs(r) for r in val_rows[start : start + 8]]
            enc = tokenizer(
                [p for p, _ in batch_pairs],
                [h for _, h in batch_pairs],
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
            ).to(device)
            chunks.append(peft_model(**enc).logits.float().cpu().numpy())
    raw_logits = np.concatenate(chunks, axis=0)
    elapsed = round(time.perf_counter() - t0, 2)

    val_labels = np.array([r["binary_label"] for r in val_rows], dtype=int)
    by_corpus: dict[str, Any] = {}
    for corpus in ("evidence_inference", "ragtruth"):
        mask = np.array([r["corpus"] == corpus for r in val_rows], dtype=bool)
        if np.any(mask):
            by_corpus[corpus] = _score_binary_pf(
                raw_logits[mask], val_labels[mask], entail_idx, contra_idx
            )

    res = {
        "mode": mode,
        "train_n": len(train_rows),
        "val_n": len(val_rows),
        "wall_clock_seconds": elapsed,
        "peak_alloc_gb": peak_alloc,
        "peak_reserved_gb": peak_reserved,
        "overall": _score_binary_pf(raw_logits, val_labels, entail_idx, contra_idx),
        "by_corpus": by_corpus,
    }
    del trainer, peft_model, base_model, val_ds, train_ds
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


def main() -> int:
    env_cfg = validate_training_guardrails(
        use_flash_attn=False,
        torch_compile=False,
        attn_implementation="sdpa",
        dataloader_num_workers=0,
        prefer_bf16=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    train_rows = _load_g2_pf_rows(D_TRAIN_G2)
    val_rows = _load_g2_pf_rows(D_VAL_G2)

    k_res = _run_probe("knowledge_only", train_rows, val_rows, tokenizer, env_cfg.use_bf16)
    c_res = _run_probe("candidate_only", train_rows, val_rows, tokenizer, env_cfg.use_bf16)

    ei_k_auc = float(k_res["by_corpus"]["evidence_inference"]["auroc"] or 0.0)
    ei_c_auc = float(c_res["by_corpus"]["evidence_inference"]["auroc"] or 0.0)
    gate_passed = bool(ei_k_auc <= GATE_MAX_AUROC and ei_c_auc <= GATE_MAX_AUROC)

    report = {
        "model_id": MODEL_ID,
        "seed": SEED,
        "epochs": 2,
        "max_length": MAX_LENGTH,
        "gate_max_auroc_evidence_inference": GATE_MAX_AUROC,
        "knowledge_only": k_res,
        "candidate_only": c_res,
        "evidence_inference_gates": {
            "knowledge_only_auroc": ei_k_auc,
            "candidate_only_auroc": ei_c_auc,
            "knowledge_only_passed": ei_k_auc <= GATE_MAX_AUROC,
            "candidate_only_passed": ei_c_auc <= GATE_MAX_AUROC,
            "overall_passed": gate_passed,
        },
    }
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if gate_passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
