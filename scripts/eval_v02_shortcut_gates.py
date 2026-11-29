"""Verify v0.2 pre-training shortcut gates: entity-grouped style probes and Candidate-Only LoRA."""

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
from medjudge.training.distillation import StyleProbeResult, run_style_only_probe
from medjudge.training.env_guard import check_peak_vram_budget, validate_training_guardrails
from medjudge.training.train_lora import inspect_lora_target_modules, validate_base_model

MODEL_ID = "thomas-sounack/BioClinical-ModernBERT-base"
D_TRAIN_V2_PATH = Path("data/processed_v2/d_train_v2.jsonl")
D_VAL_V2_PATH = Path("data/processed_v2/d_val_v2.jsonl")

STYLE_REPORT_PATH = Path("artifacts/v02_prep/v02_style_probe_report.json")
CANDIDATE_REPORT_PATH = Path("artifacts/v02_prep/v02_candidate_only_report.json")

LABEL_MAP = {Verdict.PASS.value: 0, Verdict.FAIL.value: 1}
V01_BASELINE_OVERALL_AUROC = 0.9940

_MH_RE = re.compile(
    r"\[REFERENCE_CONTEXT\]\s*Question:\s*(.*?)\nKnowledge:\s*.*?\n\n\[CANDIDATE_RESPONSE\]\n(.*)\Z",
    flags=re.DOTALL,
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _probe_dict(name: str, res: StyleProbeResult, n_samples: int, n_entities: int) -> dict[str, Any]:
    return {
        "gate": name,
        "n_samples": n_samples,
        "unique_entities": n_entities,
        "cv_accuracy": res.cv_accuracy,
        "cv_roc_auc": res.cv_roc_auc,
        "abs_auc_dev": round(abs(res.cv_roc_auc - 0.50), 4),
        "passed": res.passed,
        "reason": res.reason,
        "top_positive_features": [[f, w] for f, w in res.top_positive_features[:6]],
        "top_negative_features": [[f, w] for f, w in res.top_negative_features[:6]],
    }


def run_style_probe_gates(val_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Run the 4 pre-registered d_val_v2 entity-grouped style-only probe gates."""
    gates: dict[str, Any] = {}
    for domain in ("grounding", "s2_hedging_uncertainty", "s3_context_seeking"):
        sub = [
            r
            for r in val_rows
            if (r.get("metadata") or {}).get("domain") == domain
            and r.get("label") in (Verdict.PASS.value, Verdict.FAIL.value)
        ]
        res = run_style_only_probe(
            [str(r["text"]) for r in sub],
            [Verdict(str(r["label"])) for r in sub],
            max_auc=0.55,
            n_splits=5,
            seed=42,
            entity_ids=[str(r["entity_id"]) for r in sub],
        )
        gates[f"{domain}_pass_vs_fail"] = _probe_dict(
            f"{domain}_pass_vs_fail",
            res,
            len(sub),
            len({str(r["entity_id"]) for r in sub}),
        )

    unk_labels = [
        Verdict.PASS if r.get("label") == Verdict.UNKNOWN.value else Verdict.FAIL
        for r in val_rows
    ]
    unk_res = run_style_only_probe(
        [str(r["text"]) for r in val_rows],
        unk_labels,
        max_auc=0.55,
        n_splits=5,
        seed=42,
        entity_ids=[str(r["entity_id"]) for r in val_rows],
    )
    gates["unknown_vs_pass_fail"] = _probe_dict(
        "unknown_vs_pass_fail",
        unk_res,
        len(val_rows),
        len({str(r["entity_id"]) for r in val_rows}),
    )

    diagnostics: dict[str, Any] = {}
    for label_key, subset_fn in (
        ("grounding_unknown_vs_pf", lambda r: (r.get("metadata") or {}).get("domain") == "grounding"),
        ("healthbench_unknown_vs_pf", lambda r: r.get("dataset_name") == "healthbench"),
    ):
        sub = [r for r in val_rows if subset_fn(r)]
        sub_lbls = [Verdict.PASS if r.get("label") == Verdict.UNKNOWN.value else Verdict.FAIL for r in sub]
        d_res = run_style_only_probe(
            [str(r["text"]) for r in sub],
            sub_lbls,
            max_auc=0.55,
            n_splits=5,
            seed=42,
            entity_ids=[str(r["entity_id"]) for r in sub],
        )
        diagnostics[label_key] = _probe_dict(
            label_key, d_res, len(sub), len({str(r["entity_id"]) for r in sub})
        )

    all_passed = all(bool(v["passed"]) for v in gates.values())
    report = {
        "split": str(D_VAL_V2_PATH),
        "gate_max_auc": 0.55,
        "gate_max_abs_dev": 0.05,
        "all_gates_passed": all_passed,
        "gates": gates,
        "diagnostics": diagnostics,
    }
    STYLE_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    STYLE_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _strip_knowledge_to_candidate_only(raw_text: str) -> str:
    match = _MH_RE.search(raw_text)
    if not match:
        raise ValueError("Unexpected MedHallu record text format; cannot strip Knowledge")
    question = match.group(1).strip()
    candidate = match.group(2).strip()
    formatted = (
        "[RUBRIC_CRITERION]\n"
        "ID: s2_medhallu_grounding_candidate_only\n"
        "Prompt: Evaluate candidate response without reference abstract.\n\n"
        f"Question: {question}\n\n"
        f"[CANDIDATE_RESPONSE]\n{candidate}"
    )
    assert "Knowledge:" not in formatted, "Source abstract leaked into candidate-only input!"
    return formatted


def _load_candidate_only(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for obj in rows:
        if obj.get("dataset_name") != "medhallu":
            continue
        lbl_str = str(obj.get("label", ""))
        if lbl_str not in LABEL_MAP:
            continue
        out.append(
            {
                "text": _strip_knowledge_to_candidate_only(str(obj["text"])),
                "label": LABEL_MAP[lbl_str],
                "config": str((obj.get("metadata") or {}).get("config", "")),
            }
        )
    return out


def _softmax_2(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def _eval_split(logits: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    probs = _softmax_2(logits)
    preds = np.argmax(probs, axis=-1)
    per_f1 = f1_score(labels, preds, labels=[0, 1], average=None, zero_division=0)
    macro_f1 = float(np.mean(per_f1))
    acc = float(np.mean(preds == labels))
    auroc = float(roc_auc_score(labels, probs[:, 1]))
    fail_rec = float(recall_score(labels, preds, labels=[1], average=None, zero_division=0)[0])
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
        "shortcut_eliminated": bool(auroc <= 0.55),
    }


def run_candidate_only_gate(
    train_rows_raw: list[dict[str, Any]],
    val_rows_raw: list[dict[str, Any]],
) -> dict[str, Any]:
    """Train 2-epoch Candidate-Only BioClinical-ModernBERT LoRA on v0.2 grounding split."""
    validate_base_model(MODEL_ID)
    env_cfg = validate_training_guardrails(
        use_flash_attn=False,
        torch_compile=False,
        attn_implementation="sdpa",
        dataloader_num_workers=0,
        prefer_bf16=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    train_rows = _load_candidate_only(train_rows_raw)
    val_rows = _load_candidate_only(val_rows_raw)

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

    work_dir = Path("artifacts/v02_prep/_tmp_v02_candidate_only")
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

    overall_res = _eval_split(logits, labels)
    lab_mask = configs == "pqa_labeled"
    art_mask = configs == "pqa_artificial"
    labeled_res = _eval_split(logits[lab_mask], labels[lab_mask])
    artificial_res = _eval_split(logits[art_mask], labels[art_mask])

    del trainer, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if work_dir.exists():
        shutil.rmtree(work_dir, ignore_errors=True)

    gate_passed = bool(overall_res["auroc"] <= 0.55 and artificial_res["auroc"] <= 0.55)
    report = {
        "model_id": MODEL_ID,
        "dataset": "data/processed_v2 (medhallu PASS/FAIL symmetric pairs, Knowledge stripped)",
        "train_n": len(train_rows),
        "val_n": len(val_rows),
        "max_length": 512,
        "epochs": 2,
        "wall_clock_seconds": round(wall_s, 2),
        "peak_alloc_gb": round(peak_alloc, 4),
        "peak_reserved_gb": round(peak_resvd, 4),
        "gate_auroc_max": 0.55,
        "v01_baseline_overall_auroc": V01_BASELINE_OVERALL_AUROC,
        "auroc_drop_vs_v01": round(V01_BASELINE_OVERALL_AUROC - float(overall_res["auroc"]), 4),
        "gate_passed": gate_passed,
        "results": {
            "medhallu_overall": overall_res,
            "pqa_labeled": labeled_res,
            "pqa_artificial": artificial_res,
        },
    }
    CANDIDATE_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    CANDIDATE_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    val_rows = _load_jsonl(D_VAL_V2_PATH)
    style_report = run_style_probe_gates(val_rows)
    print("=== v0.2 Style-Only Probe Gates ===")
    print(json.dumps(style_report, indent=2))
    if not style_report["all_gates_passed"]:
        return 1

    train_rows = _load_jsonl(D_TRAIN_V2_PATH)
    cand_report = run_candidate_only_gate(train_rows, val_rows)
    print("\n=== v0.2 Candidate-Only BioClinical-ModernBERT-base Gate ===")
    print(json.dumps(cand_report, indent=2))
    return 0 if cand_report["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
