"""Steps 2 & 3: Zero-shot NLI sanity check + conditional 2-epoch DeBERTa-v3 NLI probe."""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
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

MODEL_ID = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
D_TRAIN_V2 = Path("data/processed_v2/d_train_v2.jsonl")
D_VAL_V2 = Path("data/processed_v2/d_val_v2.jsonl")
STEP1_AUDIT_JSON = Path("artifacts/v02_prep/v02_grounding_error_audit.json")
CHECKPOINT_OUT = Path("artifacts/v02_nli_probe_deberta")
REPORT_OUT = Path("artifacts/v02_prep/v02_grounding_nli_probe_report.json")

LABEL_NAMES = [Verdict.PASS.value, Verdict.FAIL.value, Verdict.UNKNOWN.value]
MEDJUDGE_MAP = {Verdict.PASS.value: 0, Verdict.FAIL.value: 1, Verdict.UNKNOWN.value: 2}
SEED = 42
MAX_LENGTH = 512

_TEXT_RE = re.compile(
    r"\[REFERENCE_CONTEXT\]\s*Question:\s*(.*?)\nKnowledge:\s*(.*?)\n\n\[CANDIDATE_RESPONSE\]\n(.*)\Z",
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


def _load_grounding_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            obj = json.loads(line)
            meta = obj.get("metadata") or {}
            if meta.get("domain") != "grounding":
                continue
            m = _TEXT_RE.search(str(obj["text"]))
            if not m:
                raise ValueError(f"Unexpected grounding record format: {obj.get('record_id')}")
            lbl_str = str(obj.get("label") or obj.get("verdict"))
            rows.append(
                {
                    "record_id": str(obj["record_id"]),
                    "entity_id": str(obj["entity_id"]),
                    "config": str(meta.get("config", "unknown")),
                    "knowledge": m.group(2).strip(),
                    "candidate": m.group(3).strip(),
                    "label_str": lbl_str,
                    "medjudge_label": MEDJUDGE_MAP[lbl_str],
                }
            )
    return rows


def _resolve_nli_indices(config: Any) -> tuple[int, int, int]:
    l2i = {str(k).lower(): int(v) for k, v in dict(config.label2id).items()}
    return l2i["entailment"], l2i["contradiction"], l2i["neutral"]


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def _reorder_to_medjudge(
    raw_logits: np.ndarray, entail_idx: int, contra_idx: int, neutral_idx: int
) -> np.ndarray:
    return raw_logits[:, [entail_idx, contra_idx, neutral_idx]]


def _score_grounding(medjudge_logits: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    probs = _softmax(medjudge_logits)
    preds = np.argmax(probs, axis=-1)
    per_f1 = f1_score(labels, preds, labels=[0, 1, 2], average=None, zero_division=0)
    pf_mask = (labels == 0) | (labels == 1)
    pf_auroc = None
    pf_macro_f1 = None
    pf_acc = None
    fail_recall = None
    if np.any(pf_mask):
        sub_labels = labels[pf_mask]
        sub_preds = preds[pf_mask]
        sub_probs = probs[pf_mask]
        pf_f1 = f1_score(sub_labels, sub_preds, labels=[0, 1], average=None, zero_division=0)
        pf_macro_f1 = round(float(0.5 * (pf_f1[0] + pf_f1[1])), 4)
        pf_acc = round(float(np.mean(sub_preds == sub_labels)), 4)
        fail_recall = round(
            float(recall_score(sub_labels, sub_preds, labels=[1], average=None, zero_division=0)[0]),
            4,
        )
        if len(np.unique(sub_labels)) > 1:
            cond_fail = sub_probs[:, 1] / np.clip(sub_probs[:, 0] + sub_probs[:, 1], 1e-12, None)
            pf_auroc = round(float(roc_auc_score(sub_labels, cond_fail)), 4)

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
        "pass_fail_auroc": pf_auroc,
        "confusion_matrix": confusion_matrix(labels, preds, labels=[0, 1, 2]).tolist(),
    }


def _score_by_config(
    medjudge_logits: np.ndarray, rows: list[dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    labels = np.array([r["medjudge_label"] for r in rows], dtype=int)
    for cfg in sorted({r["config"] for r in rows}):
        mask = np.array([r["config"] == cfg for r in rows], dtype=bool)
        out[cfg] = _score_grounding(medjudge_logits[mask], labels[mask])
    return out


def _predict_pairs(
    model: Any,
    tokenizer: Any,
    premises: list[str],
    hypotheses: list[str],
    device: torch.device,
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
                max_length=MAX_LENGTH,
                return_tensors="pt",
            ).to(device)
            logits = model(**enc).logits.float().cpu().numpy()
            chunks.append(logits)
    return np.concatenate(chunks, axis=0)


def _derangement_shuffle_knowledge(rows: list[dict[str, Any]], seed: int = 42) -> list[str]:
    n = len(rows)
    perm = list(range(n))
    rng = random.Random(seed)
    while True:
        rng.shuffle(perm)
        if all(perm[i] != i for i in range(n)):
            break
    return [rows[perm[i]]["knowledge"] for i in range(n)]


def _max_reserved_gb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return round(torch.cuda.max_memory_reserved() / (1024.0**3), 4)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--eval-existing",
        action="store_true",
        help="Evaluate existing Step 3 adapter at CHECKPOINT_OUT instead of retraining.",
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

    val_rows = _load_grounding_rows(D_VAL_V2)
    val_labels = np.array([r["medjudge_label"] for r in val_rows], dtype=int)
    val_premises = [r["knowledge"] for r in val_rows]
    val_hyps = [r["candidate"] for r in val_rows]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    zs_model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID, dtype=dtype).to(device)
    entail_idx, contra_idx, neutral_idx = _resolve_nli_indices(zs_model.config)

    t0 = time.perf_counter()
    zs_raw_logits = _predict_pairs(zs_model, tokenizer, val_premises, val_hyps, device, batch_size=8)
    zs_medjudge_logits = _reorder_to_medjudge(zs_raw_logits, entail_idx, contra_idx, neutral_idx)
    zs_overall = _score_grounding(zs_medjudge_logits, val_labels)
    zs_by_config = _score_by_config(zs_medjudge_logits, val_rows)
    zs_vram = check_peak_vram_budget(3.40)
    zs_reserved = _max_reserved_gb()
    zs_sec = round(time.perf_counter() - t0, 2)

    print("=== Step 2: Zero-Shot DeBERTa-v3 NLI on d_val_v2 grounding (n=765) ===")
    print(json.dumps({"overall": zs_overall, "by_config": zs_by_config}, indent=2))

    del zs_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    ft_section: dict[str, Any]
    zs_auroc = float(zs_overall.get("pass_fail_auroc") or 0.0)
    if zs_auroc <= 0.55:
        ft_section = {
            "fine_tune_skipped": True,
            "skip_reason": f"zero_shot pass_fail_auroc={zs_auroc:.4f} <= 0.55",
        }
        print(f"Skipping Step 3 fine-tuning: {ft_section['skip_reason']}")
    else:
        train_rows = _load_grounding_rows(D_TRAIN_V2)
        native_map = {
            Verdict.PASS.value: entail_idx,
            Verdict.FAIL.value: contra_idx,
            Verdict.UNKNOWN.value: neutral_idx,
        }

        def _tok_pair_ds(rows: list[dict[str, Any]]) -> Dataset:
            ds = Dataset.from_list(
                [
                    {
                        "premise": r["knowledge"],
                        "hypothesis": r["candidate"],
                        "label": native_map[r["label_str"]],
                    }
                    for r in rows
                ]
            )
            return ds.map(
                lambda b: tokenizer(
                    b["premise"],
                    b["hypothesis"],
                    truncation="only_first",
                    max_length=MAX_LENGTH,
                ),
                batched=True,
                remove_columns=["premise", "hypothesis"],
            )

        train_ds = _tok_pair_ds(train_rows)
        val_ds = _tok_pair_ds(val_rows)

        torch.manual_seed(SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SEED)
        np.random.seed(SEED)

        if cli_args.eval_existing and (CHECKPOINT_OUT / "adapter_config.json").exists():
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            t_ft0 = time.perf_counter()
            base_eval = AutoModelForSequenceClassification.from_pretrained(MODEL_ID, dtype=dtype)
            ft_model = PeftModel.from_pretrained(base_eval, str(CHECKPOINT_OUT)).to(device)
            ft_sec = round(time.perf_counter() - t_ft0, 2)
            eval_existing_mode = True
        else:
            eval_existing_mode = False
            base_model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID, dtype=dtype)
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
            steps_per_epoch = max(1, math.ceil(len(train_ds) / (4 * 8)))
            total_steps = steps_per_epoch * 2
            warmup_steps = max(1, int(round(0.1 * total_steps)))

            if CHECKPOINT_OUT.exists():
                for p in CHECKPOINT_OUT.glob("*"):
                    if p.is_file():
                        p.unlink()
            CHECKPOINT_OUT.mkdir(parents=True, exist_ok=True)
            train_tmp = CHECKPOINT_OUT / "_tmp_trainer"

            def _compute_nli_metrics(eval_pred: Any) -> dict[str, float]:
                raw_logits, native_labels = eval_pred
                probs_mj = _softmax(
                    _reorder_to_medjudge(raw_logits, entail_idx, contra_idx, neutral_idx)
                )
                preds_mj = np.argmax(probs_mj, axis=-1)
                inv = {entail_idx: 0, contra_idx: 1, neutral_idx: 2}
                lbls_mj = np.array([inv[int(x)] for x in native_labels], dtype=int)
                per_f1 = f1_score(lbls_mj, preds_mj, labels=[0, 1, 2], average=None, zero_division=0)
                return {
                    "pass_fail_macro_f1": float(0.5 * (per_f1[0] + per_f1[1])),
                    "unknown_f1": float(per_f1[2]),
                }

            t_ft0 = time.perf_counter()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()

            args = TrainingArguments(
                output_dir=str(train_tmp),
                num_train_epochs=2,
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
                eval_strategy="epoch",
                save_strategy="epoch",
                load_best_model_at_end=True,
                metric_for_best_model="pass_fail_macro_f1",
                greater_is_better=True,
                save_total_limit=1,
                logging_steps=25,
                seed=SEED,
                torch_compile=False,
                report_to=[],
            )
            trainer = Trainer(
                model=peft_model,
                args=args,
                train_dataset=train_ds,
                eval_dataset=val_ds,
                data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
                compute_metrics=_compute_nli_metrics,
                callbacks=[_NanGuardCallback()],
            )
            trainer.train()
            ft_sec = round(time.perf_counter() - t_ft0, 2)

            trainer.save_model(str(CHECKPOINT_OUT))
            tokenizer.save_pretrained(str(CHECKPOINT_OUT))
            ft_model = peft_model.to(device)

        # Eval fine-tuned model on d_val_v2 grounding
        ft_raw = _predict_pairs(ft_model, tokenizer, val_premises, val_hyps, device, batch_size=8)
        ft_mj = _reorder_to_medjudge(ft_raw, entail_idx, contra_idx, neutral_idx)
        ft_overall = _score_grounding(ft_mj, val_labels)
        ft_by_config = _score_by_config(ft_mj, val_rows)

        # Evidence-Shuffle Ablation on d_val_v2 grounding (n=765)
        shuffled_premises = _derangement_shuffle_knowledge(val_rows, seed=SEED)
        shuf_raw = _predict_pairs(
            ft_model, tokenizer, shuffled_premises, val_hyps, device, batch_size=8
        )
        shuf_mj = _reorder_to_medjudge(shuf_raw, entail_idx, contra_idx, neutral_idx)
        shuf_overall = _score_grounding(shuf_mj, val_labels)

        # Knowledge-Only Probe on fine-tuned NLI checkpoint (d_val_v2 PASS/FAIL, n=680)
        pf_rows = [r for r in val_rows if r["medjudge_label"] in (0, 1)]
        ko_raw = _predict_pairs(
            ft_model,
            tokenizer,
            [r["knowledge"] for r in pf_rows],
            ["" for _ in pf_rows],
            device,
            batch_size=8,
        )
        ko_mj = _reorder_to_medjudge(ko_raw, entail_idx, contra_idx, neutral_idx)
        ko_overall = _score_grounding(
            ko_mj, np.array([r["medjudge_label"] for r in pf_rows], dtype=int)
        )
        ft_vram = check_peak_vram_budget(3.40)
        ft_reserved = _max_reserved_gb()

        ft_section = {
            "fine_tune_skipped": False,
            "evaluated_existing_checkpoint": eval_existing_mode,
            "train_n": len(train_rows),
            "epochs": 2,
            "lr": 5e-5,
            "max_length": MAX_LENGTH,
            "wall_clock_seconds": ft_sec,
            "peak_alloc_gb": round(ft_vram, 4),
            "peak_reserved_gb": ft_reserved,
            "checkpoint_dir": str(CHECKPOINT_OUT),
            "d_val_v2_grounding": {
                "overall": ft_overall,
                "by_config": ft_by_config,
            },
            "evidence_shuffle_ablation": {
                "unshuffled": ft_overall,
                "evidence_shuffled": shuf_overall,
                "accuracy_drop_pp": round(ft_overall["accuracy"] * 100 - shuf_overall["accuracy"] * 100, 2),
                "pass_fail_macro_f1_drop_pp": round(
                    float(ft_overall["pass_fail_macro_f1"]) * 100
                    - float(shuf_overall["pass_fail_macro_f1"]) * 100,
                    2,
                ),
                "unknown_f1_drop_pp": round(
                    ft_overall["unknown_f1"] * 100 - shuf_overall["unknown_f1"] * 100, 2
                ),
            },
            "knowledge_only_probe": {
                "n": ko_overall["n"],
                "pass_fail_auroc": ko_overall["pass_fail_auroc"],
                "pass_fail_macro_f1": ko_overall["pass_fail_macro_f1"],
                "accuracy": ko_overall["accuracy"],
                "gate_passed": bool((ko_overall["pass_fail_auroc"] or 0.0) <= 0.55),
            },
        }
        print("\n=== Step 3: Fine-Tuned DeBERTa-v3 NLI Probe ===")
        print(json.dumps(ft_section, indent=2))

    step1_summary: dict[str, Any] = {}
    if STEP1_AUDIT_JSON.exists():
        s1 = json.loads(STEP1_AUDIT_JSON.read_text(encoding="utf-8"))
        step1_summary = {
            "confusion_matrix": s1.get("confusion_matrix"),
            "overall_pf": s1.get("overall_pf"),
            "by_config": s1.get("by_config"),
            "by_flip_type": s1.get("by_flip_type"),
            "pair_summary": s1.get("pair_summary"),
        }

    report = {
        "nli_model_id": MODEL_ID,
        "label_mapping": {
            "entailment_idx": entail_idx,
            "contradiction_idx": contra_idx,
            "neutral_idx": neutral_idx,
        },
        "step1_error_audit_summary": step1_summary,
        "step2_zero_shot_nli": {
            "wall_clock_seconds": zs_sec,
            "peak_alloc_gb": round(zs_vram, 4),
            "peak_reserved_gb": zs_reserved,
            "overall": zs_overall,
            "by_config": zs_by_config,
        },
        "step3_finetune_nli_probe": ft_section,
    }
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved combined NLI probe report to {REPORT_OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
