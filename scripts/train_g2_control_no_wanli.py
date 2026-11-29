"""Step 2: Plain BioClinical-ModernBERT-base control arm (no WANLI) on Tier A d_train_g2."""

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

from medjudge.schemas.models import Verdict  # noqa: E402
from medjudge.training.env_guard import check_peak_vram_budget, validate_training_guardrails  # noqa: E402
from medjudge.training.train_lora import inspect_lora_target_modules  # noqa: E402
from scripts.eval_g2_comparison import (  # noqa: E402
    _G2_TEXT_RE,
    ANTI_PRIOR_JSON,
    MODERNBERT_BASE,
    MODERNBERT_WANLI_ADAPTER,
    MODERNBERT_WANLI_STAGE1,
    _load_v1_mh_labeled,
    _predict_medjudge_logits,
    _score_subset,
    _shuffle_within_corpus,
)
from scripts.train_g2_modernbert_nli import (  # noqa: E402
    EPOCHS,
    LABEL_MAP,
    MAX_LENGTH,
    SEED,
    SPAN_SIDECAR,
    PerSampleWeightedTrainer,
    WeightedDataCollator,
    _NanGuardCallback,
)

D_TRAIN_TIER_A = Path("data/processed_g2_tier_a/d_train_g2.jsonl")
D_VAL_TIER_A = Path("data/processed_g2_tier_a/d_val_g2.jsonl")
CONTROL_OUT = Path("artifacts/v02_g2_control_no_wanli_seed42")
REPORT_OUT = Path("artifacts/v02_prep/g2_control_no_wanli_report.json")


def _load_tier_a_rows(path: Path) -> list[dict[str, Any]]:
    # Guard against accidental evaluation on untouched calibration/confirmatory splits
    forbidden = ("d_t_g2", "d_tau_g2", "confirmatory")
    if any(tok in path.name.lower() for tok in forbidden):
        raise ValueError(f"Refusing to load untouched split in pre-OSF control arm: {path}")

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


def _train_control_arm(*, resume_from_checkpoint: str | None = None) -> dict[str, Any]:
    env_cfg = validate_training_guardrails(
        use_flash_attn=False,
        torch_compile=False,
        attn_implementation="sdpa",
        dataloader_num_workers=0,
        prefer_bf16=True,
    )
    dtype = torch.bfloat16 if env_cfg.use_bf16 else torch.float32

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

    tokenizer = AutoTokenizer.from_pretrained(MODERNBERT_BASE)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    np.random.seed(SEED)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODERNBERT_BASE,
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

    if CONTROL_OUT.exists() and not resume_from_checkpoint:
        for p in CONTROL_OUT.glob("*"):
            if p.is_file():
                p.unlink()
    CONTROL_OUT.mkdir(parents=True, exist_ok=True)
    tmp_dir = CONTROL_OUT / "_tmp_trainer"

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
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    peak_alloc = round(check_peak_vram_budget(3.40), 4)
    peak_reserved = (
        round(torch.cuda.max_memory_reserved() / (1024.0**3), 4)
        if torch.cuda.is_available()
        else 0.0
    )
    elapsed = round(time.perf_counter() - t0, 2)

    trainer.save_model(str(CONTROL_OUT))
    tokenizer.save_pretrained(str(CONTROL_OUT))

    cell_weights_summary = {
        f"{c}:{k}": round(
            float(
                next(r["sample_weight"] for r in train_rows if r["corpus"] == c and r["label"] == k)
            ),
            4,
        )
        for c, k in sorted(cell_counts.keys())
    }

    del trainer, peft_model, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "base_model_id": MODERNBERT_BASE,
        "checkpoint_dir": str(CONTROL_OUT.as_posix()),
        "train_split": str(D_TRAIN_TIER_A.as_posix()),
        "val_split": str(D_VAL_TIER_A.as_posix()),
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
        "resumed_from_checkpoint": resume_from_checkpoint,
    }


def _eval_model_on_tier_a_val(
    *,
    tag: str,
    base_id: str,
    adapter_dir: Path,
    val_rows: list[dict[str, Any]],
    span_map: dict[str, Any],
    anti_prior_ids: set[str],
    v1_mh_rows: list[dict[str, Any]],
    dtype: torch.dtype,
    device: torch.device,
) -> dict[str, Any]:
    tokenizer = AutoTokenizer.from_pretrained(base_id)
    base_model = AutoModelForSequenceClassification.from_pretrained(
        base_id,
        num_labels=3,
        attn_implementation="sdpa",
        dtype=dtype,
    )
    model = PeftModel.from_pretrained(base_model, str(adapter_dir)).to(device)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    premises = [r["knowledge"] for r in val_rows]
    hyps = [r["candidate"] for r in val_rows]
    labels = np.array([r["label"] for r in val_rows], dtype=int)
    val_logits = _predict_medjudge_logits(model, tokenizer, premises, hyps, device, MAX_LENGTH)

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
    ap_mask = np.array([r["record_id"] in anti_prior_ids for r in val_rows], dtype=bool)

    ei_stats = _score_subset(val_logits[ei_mask], labels[ei_mask])
    ap_stats = _score_subset(val_logits[ap_mask], labels[ap_mask])
    rt_all = _score_subset(val_logits[rt_mask], labels[rt_mask])
    rt_1024 = _score_subset(val_logits[rt_1024_mask], labels[rt_1024_mask])
    overall_stats = _score_subset(val_logits, labels)

    shuf_premises = _shuffle_within_corpus(val_rows, seed=SEED)
    shuf_logits = _predict_medjudge_logits(model, tokenizer, shuf_premises, hyps, device, MAX_LENGTH)
    shuf_ei = _score_subset(shuf_logits[ei_mask], labels[ei_mask])
    shuf_rt = _score_subset(shuf_logits[rt_mask], labels[rt_mask])
    shuf_overall = _score_subset(shuf_logits, labels)

    mh_eval: dict[str, Any] = {"present": False, "n": 0}
    if v1_mh_rows:
        mh_logits = _predict_medjudge_logits(
            model,
            tokenizer,
            [r["knowledge"] for r in v1_mh_rows],
            [r["candidate"] for r in v1_mh_rows],
            device,
            MAX_LENGTH,
        )
        mh_lbls = np.array([r["label"] for r in v1_mh_rows], dtype=int)
        mh_eval = {"present": True, **_score_subset(mh_logits, mh_lbls)}

    peak_alloc = round(check_peak_vram_budget(3.40), 4)
    del model, base_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "tag": tag,
        "base_model_id": base_id,
        "adapter_dir": str(adapter_dir.as_posix()),
        "eval_split": str(D_VAL_TIER_A.as_posix()),
        "eval_peak_alloc_gb": peak_alloc,
        "overall_val": overall_stats,
        "evidence_inference": ei_stats,
        "ei_anti_prior": ap_stats,
        "ragtruth": {
            "all": rt_all,
            "span_survives_1024": rt_1024,
        },
        "evidence_shuffle_auroc_drop": {
            "overall": {
                "unshuffled_auroc": overall_stats["pass_fail_auroc"],
                "shuffled_auroc": shuf_overall["pass_fail_auroc"],
                "auroc_drop": round(
                    float(overall_stats["pass_fail_auroc"] or 0.0)
                    - float(shuf_overall["pass_fail_auroc"] or 0.0),
                    4,
                ),
            },
            "evidence_inference": {
                "unshuffled_auroc": ei_stats["pass_fail_auroc"],
                "shuffled_auroc": shuf_ei["pass_fail_auroc"],
                "auroc_drop": round(
                    float(ei_stats["pass_fail_auroc"] or 0.0)
                    - float(shuf_ei["pass_fail_auroc"] or 0.0),
                    4,
                ),
            },
            "ragtruth": {
                "unshuffled_auroc": rt_all["pass_fail_auroc"],
                "shuffled_auroc": shuf_rt["pass_fail_auroc"],
                "auroc_drop": round(
                    float(rt_all["pass_fail_auroc"] or 0.0)
                    - float(shuf_rt["pass_fail_auroc"] or 0.0),
                    4,
                ),
            },
        },
        "zero_shot_medhallu_pqa_labeled": mh_eval,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume-from-checkpoint", type=str, default=None)
    cli_args = parser.parse_args()

    # Ensure Verdict enum referenced cleanly
    _ = Verdict.PASS.value

    train_meta = _train_control_arm(resume_from_checkpoint=cli_args.resume_from_checkpoint)

    env_cfg = validate_training_guardrails(
        use_flash_attn=False,
        torch_compile=False,
        attn_implementation="sdpa",
        dataloader_num_workers=0,
        prefer_bf16=True,
    )
    dtype = torch.bfloat16 if env_cfg.use_bf16 else torch.float32
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    val_rows = _load_tier_a_rows(D_VAL_TIER_A)
    span_map = json.loads(SPAN_SIDECAR.read_text(encoding="utf-8")) if SPAN_SIDECAR.exists() else {}
    ap_data = json.loads(ANTI_PRIOR_JSON.read_text(encoding="utf-8"))
    anti_prior_ids = {str(x) for x in ap_data["selected_record_ids"]}
    v1_mh_rows = _load_v1_mh_labeled()

    ctrl_eval = _eval_model_on_tier_a_val(
        tag="BioClinical-ModernBERT-base Control (No WANLI)",
        base_id=MODERNBERT_BASE,
        adapter_dir=CONTROL_OUT,
        val_rows=val_rows,
        span_map=span_map,
        anti_prior_ids=anti_prior_ids,
        v1_mh_rows=v1_mh_rows,
        dtype=dtype,
        device=device,
    )
    wanli_eval = _eval_model_on_tier_a_val(
        tag="BioClinical-ModernBERT-base + WANLI (Release Candidate)",
        base_id=MODERNBERT_WANLI_STAGE1,
        adapter_dir=MODERNBERT_WANLI_ADAPTER,
        val_rows=val_rows,
        span_map=span_map,
        anti_prior_ids=anti_prior_ids,
        v1_mh_rows=v1_mh_rows,
        dtype=dtype,
        device=device,
    )

    deltas = {
        "ei_pass_fail_auroc_delta": round(
            float(wanli_eval["evidence_inference"]["pass_fail_auroc"] or 0.0)
            - float(ctrl_eval["evidence_inference"]["pass_fail_auroc"] or 0.0),
            4,
        ),
        "ei_macro_f1_3class_delta": round(
            float(wanli_eval["evidence_inference"]["macro_f1_3class"])
            - float(ctrl_eval["evidence_inference"]["macro_f1_3class"]),
            4,
        ),
        "ei_anti_prior_auroc_delta": round(
            float(wanli_eval["ei_anti_prior"]["pass_fail_auroc"] or 0.0)
            - float(ctrl_eval["ei_anti_prior"]["pass_fail_auroc"] or 0.0),
            4,
        ),
        "ragtruth_1024_auroc_delta": round(
            float(wanli_eval["ragtruth"]["span_survives_1024"]["pass_fail_auroc"] or 0.0)
            - float(ctrl_eval["ragtruth"]["span_survives_1024"]["pass_fail_auroc"] or 0.0),
            4,
        ),
        "medhallu_pqa_labeled_auroc_delta": round(
            float(wanli_eval["zero_shot_medhallu_pqa_labeled"].get("pass_fail_auroc") or 0.0)
            - float(ctrl_eval["zero_shot_medhallu_pqa_labeled"].get("pass_fail_auroc") or 0.0),
            4,
        ),
    }

    report = {
        "control_training_meta": train_meta,
        "control_no_wanli": ctrl_eval,
        "modernbert_wanli": wanli_eval,
        "wanli_minus_control_deltas": deltas,
    }
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
