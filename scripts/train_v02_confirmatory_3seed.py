"""Step 2: 3-seed confirmatory Stage-2 training on locked Tier A splits."""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from sklearn.metrics import f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, TrainingArguments

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from medjudge.training.env_guard import check_peak_vram_budget, validate_training_guardrails  # noqa: E402
from medjudge.training.osf_preflight import (  # noqa: E402
    OSF_DOI,
    PREREG_COMMIT,
    verify_osf_sha256_preflight,
)
from medjudge.training.train_lora import inspect_lora_target_modules  # noqa: E402
from scripts.eval_g2_comparison import _predict_medjudge_logits, _score_subset  # noqa: E402
from scripts.train_g2_control_no_wanli import _load_tier_a_rows  # noqa: E402
from scripts.train_g2_modernbert_nli import (  # noqa: E402
    EPOCHS,
    LABEL_MAP,
    MAX_LENGTH,
    SPAN_SIDECAR,
    PerSampleWeightedTrainer,
    WeightedDataCollator,
    _NanGuardCallback,
)

STAGE1_CKPT = Path("artifacts/v02_modernbert_wanli_nli")
D_TRAIN_TIER_A = Path("data/processed_g2_tier_a/d_train_g2.jsonl")
D_VAL_TIER_A = Path("data/processed_g2_tier_a/d_val_g2.jsonl")
OUT_SUMMARY = Path("artifacts/v02_confirmatory/three_seed_summary.json")
SEEDS = (42, 1337, 2026)


def _latest_checkpoint(tmp_dir: Path) -> str | None:
    if not tmp_dir.exists():
        return None
    ckpts = []
    for p in tmp_dir.iterdir():
        if p.is_dir() and p.name.startswith("checkpoint-"):
            try:
                step = int(p.name.split("-", 1)[1])
            except ValueError:
                continue
            ckpts.append((step, p))
    if not ckpts:
        return None
    ckpts.sort(key=lambda pair: pair[0])
    return str(ckpts[-1][1])


def _train_and_eval_one_seed(
    seed: int,
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    span_map: dict[str, Any],
    cell_weights_summary: dict[str, float],
    filtered_truncated: int,
    train_n_raw: int,
) -> dict[str, Any]:
    ckpt_dir = Path(f"artifacts/v02_confirmatory_seed{seed}")
    done_path = ckpt_dir / "seed_done.json"
    if done_path.exists():
        print(f"[seed={seed}] Found completed seed_done.json; skipping training.")
        return json.loads(done_path.read_text(encoding="utf-8"))

    env_cfg = validate_training_guardrails(
        use_flash_attn=False,
        torch_compile=False,
        attn_implementation="sdpa",
        dataloader_num_workers=0,
        prefer_bf16=True,
    )
    dtype = torch.bfloat16 if env_cfg.use_bf16 else torch.float32
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(str(STAGE1_CKPT))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    base_model = AutoModelForSequenceClassification.from_pretrained(
        str(STAGE1_CKPT),
        num_labels=3,
        attn_implementation=env_cfg.attn_implementation,
        dtype=dtype,
    )
    base_model.enable_input_require_grads()
    targets = inspect_lora_target_modules(base_model, ("Wqkv", "Wo", "Wi"))
    top_children = {n for n, _ in base_model.named_children()}
    save_mods = [m for m in ("classifier", "head") if m in top_children]

    peft_model = get_peft_model(
        base_model,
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
    rt_1024_mask = np.array(
        [
            r["corpus"] == "ragtruth"
            and bool(span_map.get(r["record_id"], {}).get("span_survives_1024", True))
            for r in val_rows
        ],
        dtype=bool,
    )

    steps_per_epoch = max(1, math.ceil(len(train_ds) / (4 * 8)))
    total_steps = steps_per_epoch * EPOCHS
    warmup_steps = max(1, int(round(0.1 * total_steps)))

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = ckpt_dir / "_tmp_trainer"
    resume_ckpt = _latest_checkpoint(tmp_dir)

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
            seed=seed,
            torch_compile=False,
            report_to=[],
        ),
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=WeightedDataCollator(tokenizer=tokenizer),
        compute_metrics=_compute_metrics,
        callbacks=[_NanGuardCallback()],
    )
    trainer.train(resume_from_checkpoint=resume_ckpt)
    peak_alloc = round(check_peak_vram_budget(3.40), 4)
    peak_reserved = (
        round(torch.cuda.max_memory_reserved() / (1024.0**3), 4)
        if torch.cuda.is_available()
        else 0.0
    )
    elapsed = round(time.perf_counter() - t0, 2)

    trainer.save_model(str(ckpt_dir))
    tokenizer.save_pretrained(str(ckpt_dir))

    del trainer, peft_model, base_model, train_ds, val_ds
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Evaluate saved best-epoch adapter strictly on d_val_g2.jsonl
    eval_base = AutoModelForSequenceClassification.from_pretrained(
        str(STAGE1_CKPT),
        num_labels=3,
        attn_implementation="sdpa",
        dtype=dtype,
    )
    eval_model = PeftModel.from_pretrained(eval_base, str(ckpt_dir)).to(device)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    premises = [r["knowledge"] for r in val_rows]
    hyps = [r["candidate"] for r in val_rows]
    labels = np.array([r["label"] for r in val_rows], dtype=int)
    val_logits = _predict_medjudge_logits(eval_model, tokenizer, premises, hyps, device, MAX_LENGTH)
    eval_peak_alloc = round(check_peak_vram_budget(3.40), 4)

    del eval_model, eval_base
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    overall_stats = _score_subset(val_logits, labels)
    ei_stats = _score_subset(val_logits[ei_mask], labels[ei_mask])
    rt_all = _score_subset(val_logits[rt_mask], labels[rt_mask])
    rt_1024 = _score_subset(val_logits[rt_1024_mask], labels[rt_1024_mask])
    bal_macro_f1 = round(0.5 * (float(ei_stats["macro_f1_3class"]) + float(rt_all["macro_f1_3class"])), 4)
    convergence_passed = bool((ei_stats.get("pass_fail_auroc") or 0.0) >= 0.70)

    result = {
        "seed": seed,
        "adapter_dir": str(ckpt_dir.as_posix()),
        "resumed_from_checkpoint": resume_ckpt,
        "train_n_raw": train_n_raw,
        "train_n_used": len(train_rows),
        "filtered_ragtruth_truncated_1024": filtered_truncated,
        "corpus_stratified_cell_weights": cell_weights_summary,
        "wall_clock_seconds": elapsed,
        "peak_alloc_gb": peak_alloc,
        "peak_reserved_gb": peak_reserved,
        "eval_peak_alloc_gb": eval_peak_alloc,
        "convergence_passed": convergence_passed,
        "balanced_corpus_macro_f1": bal_macro_f1,
        "overall_val": overall_stats,
        "evidence_inference": ei_stats,
        "ragtruth": {
            "all": rt_all,
            "span_survives_1024": rt_1024,
        },
    }
    done_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def _mean_std(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": round(float(np.mean(arr)), 4),
        "std": round(float(np.std(arr, ddof=1 if len(arr) > 1 else 0)), 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    cli_args = parser.parse_args()

    _ = LABEL_MAP["PASS"]
    verified_hashes = verify_osf_sha256_preflight()
    if not (STAGE1_CKPT / "config.json").exists():
        raise FileNotFoundError(f"Stage 1 WANLI checkpoint missing at {STAGE1_CKPT}")

    span_map: dict[str, Any] = (
        json.loads(SPAN_SIDECAR.read_text(encoding="utf-8")) if SPAN_SIDECAR.exists() else {}
    )
    raw_train = _load_tier_a_rows(D_TRAIN_TIER_A)
    train_rows: list[dict[str, Any]] = []
    filtered_truncated = 0
    for r in raw_train:
        if r["corpus"] == "ragtruth" and r["label_str"] in ("FAIL", "UNKNOWN"):
            meta_sp = span_map.get(r["record_id"])
            if meta_sp is not None and not bool(meta_sp.get("span_survives_1024", True)):
                filtered_truncated += 1
                continue
        train_rows.append(r)

    val_rows = _load_tier_a_rows(D_VAL_TIER_A)

    cell_counts = Counter((r["corpus"], int(r["label"])) for r in train_rows)
    n_cells = max(1, len(cell_counts))
    n_total = len(train_rows)
    raw_weights = [
        n_total / (n_cells * max(1, cell_counts[(r["corpus"], int(r["label"]))]))
        for r in train_rows
    ]
    mean_w = sum(raw_weights) / max(1, len(raw_weights))
    for r, w in zip(train_rows, raw_weights, strict=True):
        r["sample_weight"] = float(w / mean_w)
    for r in val_rows:
        r["sample_weight"] = 1.0

    cell_weights_summary = {
        f"{c}:{k}": round(
            float(
                next(r["sample_weight"] for r in train_rows if r["corpus"] == c and r["label"] == k)
            ),
            4,
        )
        for c, k in sorted(cell_counts.keys())
    }

    per_seed: list[dict[str, Any]] = []
    for s in cli_args.seeds:
        per_seed.append(
            _train_and_eval_one_seed(
                int(s),
                train_rows,
                val_rows,
                span_map,
                cell_weights_summary,
                filtered_truncated,
                len(raw_train),
            )
        )

    best_entry = max(per_seed, key=lambda x: float(x["balanced_corpus_macro_f1"]))
    summary = {
        "osf_doi": OSF_DOI,
        "prereg_commit": PREREG_COMMIT,
        "preflight_verified_files": len(verified_hashes),
        "stage1_base_checkpoint": str(STAGE1_CKPT.as_posix()),
        "license": "MIT + CC-BY-4.0 (BioClinical-ModernBERT + WANLI)",
        "train_split": str(D_TRAIN_TIER_A.as_posix()),
        "val_split": str(D_VAL_TIER_A.as_posix()),
        "selection_metric": "balanced_corpus_macro_f1 (0.5 * (ei_macro_f1_3class + rt_macro_f1_3class) on d_val_g2)",
        "seeds": [int(x["seed"]) for x in per_seed],
        "best_seed": int(best_entry["seed"]),
        "best_adapter_dir": str(best_entry["adapter_dir"]),
        "best_balanced_corpus_macro_f1": float(best_entry["balanced_corpus_macro_f1"]),
        "all_seeds_converged": all(bool(x["convergence_passed"]) for x in per_seed),
        "aggregate_mean_std": {
            "balanced_corpus_macro_f1": _mean_std([float(x["balanced_corpus_macro_f1"]) for x in per_seed]),
            "overall_macro_f1_3class": _mean_std([float(x["overall_val"]["macro_f1_3class"]) for x in per_seed]),
            "ei_macro_f1_3class": _mean_std([float(x["evidence_inference"]["macro_f1_3class"]) for x in per_seed]),
            "ei_pass_fail_auroc": _mean_std([float(x["evidence_inference"]["pass_fail_auroc"]) for x in per_seed]),
            "ei_unknown_f1": _mean_std([float(x["evidence_inference"]["unknown_f1"]) for x in per_seed]),
            "rt_macro_f1_3class": _mean_std([float(x["ragtruth"]["all"]["macro_f1_3class"]) for x in per_seed]),
            "rt_all_pass_fail_auroc": _mean_std([float(x["ragtruth"]["all"]["pass_fail_auroc"]) for x in per_seed]),
            "rt_1024_pass_fail_auroc": _mean_std(
                [float(x["ragtruth"]["span_survives_1024"]["pass_fail_auroc"]) for x in per_seed]
            ),
        },
        "per_seed": per_seed,
    }
    OUT_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
