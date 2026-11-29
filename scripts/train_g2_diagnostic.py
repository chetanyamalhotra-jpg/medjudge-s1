"""Step 4: 1-seed class-weighted DeBERTa-v3 diagnostic training on data/processed_g2/."""

from __future__ import annotations

import json
import math
import random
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
D_TRAIN_G2 = Path("data/processed_g2/d_train_g2.jsonl")
D_VAL_G2 = Path("data/processed_g2/d_val_g2.jsonl")
D_VAL_V1_MEDHALLU = Path("data/processed/d_val.jsonl")
SPAN_SIDECAR = Path("artifacts/v02_prep/g2_span_survival.json")

CHECKPOINT_OUT = Path("artifacts/v02_g2_deberta_ceiling_seed42")
REPORT_OUT = Path("artifacts/v02_prep/g2_diagnostic_seed42_report.json")

SEED = 42
MAX_LENGTH = 512
EPOCHS = 3
LABEL_NAMES = [Verdict.PASS.value, Verdict.FAIL.value, Verdict.UNKNOWN.value]
MEDJUDGE_MAP = {Verdict.PASS.value: 0, Verdict.FAIL.value: 1, Verdict.UNKNOWN.value: 2}

_G2_TEXT_RE = re.compile(
    r"\[REFERENCE_CONTEXT\]\s*Knowledge:\s*(.*?)\n\n\[CANDIDATE_RESPONSE\]\n(.*)\Z",
    flags=re.DOTALL,
)
_V1_MH_TEXT_RE = re.compile(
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
                    "medjudge_label": MEDJUDGE_MAP[lbl_str],
                }
            )
    return rows


def _load_v1_medhallu_pqa_labeled(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            obj = json.loads(line)
            meta = obj.get("metadata") or {}
            if obj.get("dataset_name") != "medhallu" or meta.get("config") != "pqa_labeled":
                continue
            m = _V1_MH_TEXT_RE.search(str(obj["text"]))
            if not m:
                raise ValueError(f"Unexpected v1 MedHallu format: {obj.get('record_id')}")
            lbl_str = str(obj.get("label") or obj.get("verdict"))
            rows.append(
                {
                    "record_id": str(obj["record_id"]),
                    "corpus": "medhallu_pqa_labeled",
                    "knowledge": m.group(1).strip(),
                    "candidate": m.group(2).strip(),
                    "label_str": lbl_str,
                    "medjudge_label": MEDJUDGE_MAP[lbl_str],
                }
            )
    return rows


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(shifted)
    return e / np.sum(e, axis=-1, keepdims=True)


def _reorder_to_medjudge(
    raw_logits: np.ndarray, entail_idx: int, contra_idx: int, neutral_idx: int
) -> np.ndarray:
    return raw_logits[:, [entail_idx, contra_idx, neutral_idx]]


def _score_subset(medjudge_logits: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    if len(labels) == 0:
        return {"n": 0}
    probs = _softmax(medjudge_logits)
    preds = np.argmax(probs, axis=-1)
    per_f1 = f1_score(labels, preds, labels=[0, 1, 2], average=None, zero_division=0)
    pf_mask = (labels == 0) | (labels == 1)
    pf_auroc = None
    pf_macro_f1 = None
    pf_acc = None
    fail_recall = None
    if np.any(pf_mask):
        sl = labels[pf_mask]
        sp = preds[pf_mask]
        sprob = probs[pf_mask]
        pf_f1 = f1_score(sl, sp, labels=[0, 1], average=None, zero_division=0)
        pf_macro_f1 = round(float(0.5 * (pf_f1[0] + pf_f1[1])), 4)
        pf_acc = round(float(np.mean(sp == sl)), 4)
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


def _score_by_corpus(
    medjudge_logits: np.ndarray, rows: list[dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    labels = np.array([r["medjudge_label"] for r in rows], dtype=int)
    out = {"overall": _score_subset(medjudge_logits, labels)}
    for corpus in sorted({str(r["corpus"]) for r in rows}):
        mask = np.array([r["corpus"] == corpus for r in rows], dtype=bool)
        out[corpus] = _score_subset(medjudge_logits[mask], labels[mask])
    return out


def _predict_pairs(
    model: Any,
    tokenizer: Any,
    premises: list[str],
    hypotheses: list[str],
    device: torch.device,
    batch_size: int = 8,
) -> np.ndarray:
    model.eval()
    chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(premises), batch_size):
            enc = tokenizer(
                premises[start : start + batch_size],
                hypotheses[start : start + batch_size],
                padding=True,
                truncation="longest_first",
                max_length=MAX_LENGTH,
                return_tensors="pt",
            ).to(device)
            chunks.append(model(**enc).logits.float().cpu().numpy())
    return np.concatenate(chunks, axis=0)


def _shuffle_knowledge_within_corpus(rows: list[dict[str, Any]], seed: int = 42) -> list[str]:
    rng = random.Random(seed)
    premises = [r["knowledge"] for r in rows]
    for corpus in sorted({str(r["corpus"]) for r in rows}):
        idxs = [i for i, r in enumerate(rows) if r["corpus"] == corpus]
        if len(idxs) < 2:
            continue
        perm = list(idxs)
        while True:
            rng.shuffle(perm)
            if all(perm[k] != idxs[k] for k in range(len(idxs))):
                break
        for orig_i, src_i in zip(idxs, perm, strict=True):
            premises[orig_i] = rows[src_i]["knowledge"]
    return premises


def main() -> int:
    env_cfg = validate_training_guardrails(
        use_flash_attn=False,
        torch_compile=False,
        attn_implementation="sdpa",
        dataloader_num_workers=0,
        prefer_bf16=True,
    )
    dtype = torch.bfloat16 if env_cfg.use_bf16 else torch.float32
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    span_map: dict[str, Any] = {}
    if SPAN_SIDECAR.exists():
        span_map = json.loads(SPAN_SIDECAR.read_text(encoding="utf-8"))

    raw_train = _load_g2_rows(D_TRAIN_G2)
    train_rows: list[dict[str, Any]] = []
    filtered_truncated_512 = 0
    for r in raw_train:
        if r["corpus"] == "ragtruth" and r["label_str"] in ("FAIL", "UNKNOWN"):
            meta_sp = span_map.get(r["record_id"])
            if meta_sp is not None and not bool(meta_sp.get("span_survives_512", True)):
                filtered_truncated_512 += 1
                continue
        train_rows.append(r)

    val_rows = _load_g2_rows(D_VAL_G2)
    v1_mh_rows = _load_v1_medhallu_pqa_labeled(D_VAL_V1_MEDHALLU)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    np.random.seed(SEED)

    base_model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID, dtype=dtype)
    l2i = {str(k).lower(): int(v) for k, v in dict(base_model.config.label2id).items()}
    entail_idx, contra_idx, neutral_idx = l2i["entailment"], l2i["contradiction"], l2i["neutral"]
    native_map = {
        Verdict.PASS.value: entail_idx,
        Verdict.FAIL.value: contra_idx,
        Verdict.UNKNOWN.value: neutral_idx,
    }

    # Inverse-frequency class weights indexed by native model class index (0, 1, 2)
    counts = Counter(native_map[r["label_str"]] for r in train_rows)
    total = sum(counts.values())
    raw_weights = [total / (3.0 * max(1, counts[idx])) for idx in range(3)]
    mean_w = sum(raw_weights) / 3.0
    norm_weights = [w / mean_w for w in raw_weights]
    class_weights_t = torch.tensor(norm_weights, dtype=torch.float32)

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

    def _tok_ds(rows: list[dict[str, Any]]) -> Dataset:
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
                truncation="longest_first",
                max_length=MAX_LENGTH,
            ),
            batched=True,
            remove_columns=["premise", "hypothesis"],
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
        raw_logits, native_labels = eval_pred
        probs_mj = _softmax(_reorder_to_medjudge(raw_logits, entail_idx, contra_idx, neutral_idx))
        preds_mj = np.argmax(probs_mj, axis=-1)
        inv = {entail_idx: 0, contra_idx: 1, neutral_idx: 2}
        lbls_mj = np.array([inv[int(x)] for x in native_labels], dtype=int)
        per_f1 = f1_score(lbls_mj, preds_mj, labels=[0, 1, 2], average=None, zero_division=0)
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
    train_sec = round(time.perf_counter() - t0, 2)

    trainer.save_model(str(CHECKPOINT_OUT))
    tokenizer.save_pretrained(str(CHECKPOINT_OUT))

    model = peft_model.to(device)
    val_premises = [r["knowledge"] for r in val_rows]
    val_hyps = [r["candidate"] for r in val_rows]
    val_raw = _predict_pairs(model, tokenizer, val_premises, val_hyps, device, batch_size=8)
    val_mj = _reorder_to_medjudge(val_raw, entail_idx, contra_idx, neutral_idx)
    val_scores = _score_by_corpus(val_mj, val_rows)

    shuf_premises = _shuffle_knowledge_within_corpus(val_rows, seed=SEED)
    shuf_raw = _predict_pairs(model, tokenizer, shuf_premises, val_hyps, device, batch_size=8)
    shuf_mj = _reorder_to_medjudge(shuf_raw, entail_idx, contra_idx, neutral_idx)
    shuf_scores = _score_by_corpus(shuf_mj, val_rows)

    shuffle_drops: dict[str, dict[str, Any]] = {}
    for scope in ("overall", "evidence_inference", "ragtruth"):
        u = val_scores[scope]
        s = shuf_scores[scope]
        shuffle_drops[scope] = {
            "unshuffled": u,
            "shuffled": s,
            "accuracy_drop_pp": round(u["accuracy"] * 100 - s["accuracy"] * 100, 2),
            "pass_fail_macro_f1_drop_pp": round(
                float(u["pass_fail_macro_f1"]) * 100 - float(s["pass_fail_macro_f1"]) * 100, 2
            ),
            "unknown_f1_drop_pp": round(u["unknown_f1"] * 100 - s["unknown_f1"] * 100, 2),
        }

    mh_transfer: dict[str, Any] = {"present": False, "n": 0}
    if v1_mh_rows:
        mh_raw = _predict_pairs(
            model,
            tokenizer,
            [r["knowledge"] for r in v1_mh_rows],
            [r["candidate"] for r in v1_mh_rows],
            device,
            batch_size=8,
        )
        mh_mj = _reorder_to_medjudge(mh_raw, entail_idx, contra_idx, neutral_idx)
        mh_lbls = np.array([r["medjudge_label"] for r in v1_mh_rows], dtype=int)
        mh_transfer = {"present": True, **_score_subset(mh_mj, mh_lbls)}

    report = {
        "model_id": MODEL_ID,
        "release_eligible": False,
        "license_policy_note": "DIAGNOSTIC CEILING ONLY — upstream ANLI is CC BY-NC 4.0 (never a release candidate)",
        "seed": SEED,
        "epochs": EPOCHS,
        "max_length": MAX_LENGTH,
        "train_n_raw": len(raw_train),
        "train_n": len(train_rows),
        "filtered_ragtruth_truncated_512": filtered_truncated_512,
        "class_weights_native": {str(i): round(float(norm_weights[i]), 4) for i in range(3)},
        "class_weights_medjudge": {
            "PASS": round(float(norm_weights[entail_idx]), 4),
            "FAIL": round(float(norm_weights[contra_idx]), 4),
            "UNKNOWN": round(float(norm_weights[neutral_idx]), 4),
        },
        "wall_clock_seconds": train_sec,
        "peak_alloc_gb": peak_alloc,
        "peak_reserved_gb": peak_reserved,
        "checkpoint_dir": str(CHECKPOINT_OUT),
        "d_val_g2": val_scores,
        "evidence_shuffle_ablation": shuffle_drops,
        "zero_shot_medhallu_pqa_labeled_transfer": mh_transfer,
    }
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
