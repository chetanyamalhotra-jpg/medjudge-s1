"""Step 2 (Phase 3B): Independent 2-seed LoRA training (Stage 1 WANLI -> Stage 2 Windowed Grounding).

Run each seed in its own Python subprocess for clean RAM/VRAM reclamation:
  .\\.venv\\Scripts\\python.exe scripts/train_v03_windowed.py --seed 42
  .\\.venv\\Scripts\\python.exe scripts/train_v03_windowed.py --seed 2026
  .\\.venv\\Scripts\\python.exe scripts/train_v03_windowed.py --select-only
"""

from __future__ import annotations

import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import argparse
import gc
import json
import random
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from scipy.stats import rankdata
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

from medjudge.audit.manifest import assert_public_safe_report
from medjudge.tier1.runtime import HFTokenizerAdapter
from medjudge.windowing.decomposer import decompose_clinical_claims
from medjudge.windowing.retriever import retrieve_evidence_window

BASE_MODEL_ID = "thomas-sounack/BioClinical-ModernBERT-base"
TRAIN_DIR = Path("data/v03_train")
D_VAL_G2_PATH = Path("data/processed_g2_tier_a/d_val_g2.jsonl")
EI_SWAPS_PATH = Path("data/v03_dev/d_val_g2_ei_swaps.jsonl")
TOKENIZER_PATH = Path("artifacts/v02_confirmatory/onnx/tokenizer.json")
MODELS_DIR = Path("artifacts/v03_models")
SELECTION_OUT = Path("artifacts/v03_dev/v03_seed_selection.json")

MAX_LENGTH = 384
TOP_K = 4
MAX_VRAM_GB = 2.5

_G2_TEXT_RE = re.compile(
    r"\[REFERENCE_CONTEXT\]\s*Knowledge:\s*(.*?)\n\n\[CANDIDATE_RESPONSE\]\n(.*)\Z",
    flags=re.DOTALL,
)
_LABEL_INT = {"PASS": 0, "FAIL": 1, "UNKNOWN": 2}


def _rss_gb() -> float:
    return round(psutil.Process(os.getpid()).memory_info().rss / (1024**3), 4)


def _setup_hw(seed: int) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for Phase 3B training; aborting CPU fallback.")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _load_jsonl_ds(path: Path, tokenizer: Any, max_rows: int | None = None, max_length: int = MAX_LENGTH) -> Dataset:
    premises: list[str] = []
    hyps: list[str] = []
    labels: list[int] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            obj = json.loads(line)
            premises.append(str(obj["premise"]))
            hyps.append(str(obj["hypothesis"]))
            labels.append(int(obj["label"]))
            if max_rows is not None and len(labels) >= max_rows:
                break

    ds = Dataset.from_dict({"premise": premises, "hypothesis": hyps, "label": labels})

    def _tok(batch: dict[str, list[Any]]) -> dict[str, Any]:
        enc = tokenizer(
            batch["premise"],
            batch["hypothesis"],
            truncation=True,
            max_length=max_length,
        )
        enc["labels"] = batch["label"]
        return enc

    return ds.map(_tok, batched=True, remove_columns=["premise", "hypothesis", "label"], load_from_cache_file=False)


def _build_windowed_val_ds(tokenizer: Any, max_rows: int = 400) -> Dataset:
    tok_cpu = HFTokenizerAdapter(TOKENIZER_PATH)
    rng = random.Random(20260301)
    rows: list[dict[str, Any]] = []
    with D_VAL_G2_PATH.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    rng.shuffle(rows)
    rows = rows[:max_rows]
    premises: list[str] = []
    hyps: list[str] = []
    labels: list[int] = []
    for obj in rows:
        m = _G2_TEXT_RE.search(str(obj["text"]))
        if not m:
            continue
        know, cand = m.group(1).strip(), m.group(2).strip()
        win = retrieve_evidence_window(know, cand, tok_cpu, top_k=TOP_K, max_pair_tokens=MAX_LENGTH)
        premises.append(win.window_text)
        hyps.append(cand)
        labels.append(_LABEL_INT[str(obj["label"]).upper()])

    ds = Dataset.from_dict({"premise": premises, "hypothesis": hyps, "label": labels})

    def _tok(batch: dict[str, list[Any]]) -> dict[str, Any]:
        enc = tokenizer(batch["premise"], batch["hypothesis"], truncation=True, max_length=MAX_LENGTH)
        enc["labels"] = batch["label"]
        return enc

    return ds.map(_tok, batched=True, remove_columns=["premise", "hypothesis", "label"], load_from_cache_file=False)


def _compute_metrics(eval_pred: Any) -> dict[str, float]:
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    f1s: list[float] = []
    for cls in (0, 1, 2):
        tp = int(np.sum((labels == cls) & (preds == cls)))
        fp = int(np.sum((labels != cls) & (preds == cls)))
        fn = int(np.sum((labels == cls) & (preds != cls)))
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return {"macro_f1": float(np.mean(f1s)), "accuracy": float(np.mean(preds == labels))}


class _WeightedTrainer(Trainer):
    def __init__(
        self,
        class_weights: torch.Tensor,
        *args: Any,
        label_smoothing: float = 0.0,
        fp32_loss: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._cw = class_weights
        self._label_smoothing = float(label_smoothing)
        self._fp32_loss = bool(fp32_loss)

    def compute_loss(self, model: Any, inputs: dict[str, Any], return_outputs: bool = False, **kwargs: Any) -> Any:
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        if self._fp32_loss:
            loss_fn = torch.nn.CrossEntropyLoss(
                weight=self._cw.to(logits.device, dtype=torch.float32),
                label_smoothing=self._label_smoothing,
            )
            loss = loss_fn(logits.float(), labels.long())
        else:
            loss_fn = torch.nn.CrossEntropyLoss(
                weight=self._cw.to(logits.device, dtype=logits.dtype),
                label_smoothing=self._label_smoothing,
            )
            loss = loss_fn(logits, labels)
        return (loss, outputs) if return_outputs else loss


def _train_seed(seed: int) -> int:
    _setup_hw(seed)
    t_start = time.perf_counter()
    seed_dir = MODELS_DIR / f"seed_{seed}"
    s1_dir = seed_dir / "stage1_wanli"
    s2_tmp = seed_dir / "stage2_tmp"
    s2_best = seed_dir / "best_stage2"
    seed_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    collator = DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8)

    # --- Stage 1: Independent LoRA on wanli_12k ---
    torch.cuda.reset_peak_memory_stats()
    wanli_ds = _load_jsonl_ds(TRAIN_DIR / "wanli_12k.jsonl", tokenizer)
    base_mod = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL_ID,
        num_labels=3,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        task_type=TaskType.SEQ_CLS,
        target_modules=["Wqkv", "Wo", "Wi"],
        modules_to_save=["classifier", "head"],
    )
    model = get_peft_model(base_mod, lora_cfg)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable()

    s1_steps = max(1, (len(wanli_ds) // 32))
    s1_args = TrainingArguments(
        output_dir=str(seed_dir / "s1_tmp"),
        num_train_epochs=1,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=8,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_steps=max(10, int(0.06 * s1_steps)),
        bf16=True,
        logging_steps=50,
        save_strategy="no",
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
        seed=seed,
        report_to="none",
    )
    s1_trainer = Trainer(
        model=model,
        args=s1_args,
        train_dataset=wanli_ds,
        data_collator=collator,
    )
    s1_trainer.train()
    s1_vram = round(torch.cuda.max_memory_allocated() / 1e9, 4)
    print(f"[seed={seed}] Stage 1 peak VRAM={s1_vram:.4f} GB", flush=True)
    if s1_vram > MAX_VRAM_GB:
        raise RuntimeError(f"Stage 1 VRAM {s1_vram:.4f} GB exceeded {MAX_VRAM_GB} GB limit!")
    model.save_pretrained(str(s1_dir))
    tokenizer.save_pretrained(str(s1_dir))
    del s1_trainer, wanli_ds
    gc.collect()
    torch.cuda.empty_cache()

    # --- Stage 2: Windowed Clinical Grounding + Relational Negatives ---
    torch.cuda.reset_peak_memory_stats()
    train_ds = _load_jsonl_ds(TRAIN_DIR / "d_train_v03.jsonl", tokenizer)
    val_ds = _build_windowed_val_ds(tokenizer, max_rows=400)

    # Capped inverse-frequency class weights (<= 3.0)
    raw_labels = np.array(train_ds["labels"], dtype=np.int64)
    counts = np.bincount(raw_labels, minlength=3).astype(np.float64)
    inv = np.sum(counts) / (3.0 * np.maximum(counts, 1.0))
    capped = np.clip(inv, 0.5, 3.0)
    cw_tensor = torch.tensor(capped, dtype=torch.float32)

    total_s2_steps = max(1, (len(train_ds) * 3) // 32)
    eval_every = max(50, total_s2_steps // 6)
    s2_args = TrainingArguments(
        output_dir=str(s2_tmp),
        num_train_epochs=3,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=8,
        per_device_eval_batch_size=8,
        learning_rate=1e-4,
        lr_scheduler_type="cosine",
        warmup_steps=max(10, int(0.06 * total_s2_steps)),
        bf16=True,
        eval_strategy="steps",
        eval_steps=eval_every,
        save_strategy="steps",
        save_steps=eval_every,
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="eval_macro_f1",
        greater_is_better=True,
        logging_steps=50,
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
        seed=seed,
        report_to="none",
    )
    s2_trainer = _WeightedTrainer(
        cw_tensor,
        model=model,
        args=s2_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        compute_metrics=_compute_metrics,
    )
    s2_trainer.train()
    eval_res = s2_trainer.evaluate()
    s2_vram = round(torch.cuda.max_memory_allocated() / 1e9, 4)
    rss = _rss_gb()
    print(
        f"[seed={seed}] Stage 2 peak VRAM={s2_vram:.4f} GB, RSS={rss:.2f} GB, "
        f"eval_macro_f1={eval_res.get('eval_macro_f1'):.4f}",
        flush=True,
    )
    if s2_vram > MAX_VRAM_GB:
        raise RuntimeError(f"Stage 2 VRAM {s2_vram:.4f} GB exceeded {MAX_VRAM_GB} GB limit!")

    s2_trainer.model.save_pretrained(str(s2_best))
    tokenizer.save_pretrained(str(s2_best))

    metrics = {
        "seed": seed,
        "stage1_peak_vram_gb": s1_vram,
        "stage2_peak_vram_gb": s2_vram,
        "peak_rss_gb": rss,
        "wall_clock_seconds": round(time.perf_counter() - t_start, 2),
        "class_weights": [round(float(v), 4) for v in capped],
        "stage2_eval": {k: float(v) for k, v in eval_res.items()},
    }
    (seed_dir / f"seed_{seed}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    del s2_trainer, model, base_mod, train_ds, val_ds
    gc.collect()
    torch.cuda.empty_cache()
    return 0


def _binary_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_true == 1
    neg = y_true == 0
    n_pos, n_neg = int(np.sum(pos)), int(np.sum(neg))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = rankdata(y_score, method="average")
    return float((np.sum(ranks[pos]) - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg))


def _select_best_seed(seeds: list[int]) -> int:
    _setup_hw(42)
    from scripts.benchmark_v03_shootout import _load_stratified_val_ei  # noqa: PLC0415

    tok_cpu = HFTokenizerAdapter(TOKENIZER_PATH)
    val_ei = _load_stratified_val_ei(tok_cpu, n_target=200)
    swap_cases = [json.loads(line) for line in EI_SWAPS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]

    seed_results: list[dict[str, Any]] = []
    for seed in seeds:
        seed_dir = MODELS_DIR / f"seed_{seed}"
        best_dir = seed_dir / "best_stage2"
        train_meta = json.loads((seed_dir / f"seed_{seed}_metrics.json").read_text(encoding="utf-8"))

        tok = AutoTokenizer.from_pretrained(str(best_dir))
        base = AutoModelForSequenceClassification.from_pretrained(
            BASE_MODEL_ID, num_labels=3, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        mod = PeftModel.from_pretrained(base, str(best_dir)).merge_and_unload().to("cuda")
        mod.eval()

        def _predict_items(pairs: list[tuple[str, str]], _tok: Any = tok, _mod: Any = mod) -> np.ndarray:
            chunks: list[np.ndarray] = []
            with torch.inference_mode():
                for i in range(0, len(pairs), 16):
                    ch = pairs[i : i + 16]
                    enc = _tok(
                        [p[0] for p in ch],
                        [p[1] for p in ch],
                        padding=True,
                        truncation=True,
                        max_length=MAX_LENGTH,
                        return_tensors="pt",
                    ).to("cuda")
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        lg = _mod(**enc).logits.float().cpu().numpy()
                    chunks.append(lg)
            return np.vstack(chunks)

        # Evaluate d_val_g2 EI (n=200) using windowed (384, 4) worst-case aggregation
        ei_pairs: list[tuple[str, str]] = []
        ei_counts: list[int] = []
        for it in val_ei:
            claims = decompose_clinical_claims(it.candidate_response, max_claims=6)
            ei_counts.append(len(claims))
            for cl in claims:
                win = retrieve_evidence_window(
                    it.reference_context, cl.text, tok_cpu, top_k=TOP_K, max_pair_tokens=MAX_LENGTH
                )
                ei_pairs.append((win.window_text, cl.text))

        ei_lg_flat = _predict_items(ei_pairs)
        ei_probs_doc: list[np.ndarray] = []
        cur = 0
        for cnt in ei_counts:
            sub = ei_lg_flat[cur : cur + cnt]
            cur += cnt
            sh = sub - np.max(sub, axis=1, keepdims=True)
            pr = np.exp(sh) / np.sum(np.exp(sh), axis=1, keepdims=True)
            # Pick FAIL claim with max P(FAIL) if any claim argmax==1 else min P(PASS)
            fail_idx = [j for j in range(cnt) if int(np.argmax(pr[j])) == 1]
            if fail_idx:
                best_j = max(fail_idx, key=lambda j: float(pr[j, 1]))
            else:
                best_j = min(range(cnt), key=lambda j: float(pr[j, 0]))
            ei_probs_doc.append(pr[best_j])
        probs_arr = np.vstack(ei_probs_doc)
        yt = np.array([_LABEL_INT[it.label.value] for it in val_ei if it.label is not None], dtype=np.int64)
        pf_mask = np.isin(yt, [0, 1])
        ei_auroc = _binary_auroc(
            (yt[pf_mask] == 1).astype(np.int64),
            probs_arr[pf_mask, 1] / np.maximum(1e-12, probs_arr[pf_mask, 0] + probs_arr[pf_mask, 1]),
        )
        ei_f1 = _compute_metrics((probs_arr, yt))["macro_f1"]

        # Evaluate 194 real directional EI swaps
        c_pairs = [
            (
                retrieve_evidence_window(c["reference_context"], c["clean_candidate"], tok_cpu, top_k=TOP_K, max_pair_tokens=MAX_LENGTH).window_text,
                c["clean_candidate"],
            )
            for c in swap_cases
        ]
        p_pairs = [
            (
                retrieve_evidence_window(c["reference_context"], c["perturbed_candidate"], tok_cpu, top_k=TOP_K, max_pair_tokens=MAX_LENGTH).window_text,
                c["perturbed_candidate"],
            )
            for c in swap_cases
        ]
        c_pred = np.argmax(_predict_items(c_pairs), axis=1)
        p_pred = np.argmax(_predict_items(p_pairs), axis=1)
        c_pass_idx = [i for i, v in enumerate(c_pred) if v == 0]
        swap_flip = (
            sum(1 for i in c_pass_idx if p_pred[i] == 1) / len(c_pass_idx) if c_pass_idx else 0.0
        )

        sel_score = 0.45 * ei_auroc + 0.30 * ei_f1 + 0.25 * swap_flip
        seed_results.append(
            {
                "seed": seed,
                "ei_n200_auroc": round(ei_auroc, 4),
                "ei_n200_macro_f1": round(ei_f1, 4),
                "ei_swaps_n_clean_pass": len(c_pass_idx),
                "ei_swaps_flip_rate": round(swap_flip, 4),
                "selection_score": round(sel_score, 4),
                "stage1_peak_vram_gb": train_meta["stage1_peak_vram_gb"],
                "stage2_peak_vram_gb": train_meta["stage2_peak_vram_gb"],
                "peak_rss_gb": train_meta["peak_rss_gb"],
                "wall_clock_seconds": train_meta["wall_clock_seconds"],
            }
        )
        del mod, base
        gc.collect()
        torch.cuda.empty_cache()

    best = max(seed_results, key=lambda r: r["selection_score"])
    summary = {
        "phase": "v0.3.0_phase3b_seed_selection",
        "independent_stage1_and_stage2": True,
        "selection_formula": "0.45 * EI_AUROC + 0.30 * EI_MacroF1 + 0.25 * Real_Swap_Flip_Rate",
        "best_seed": best["seed"],
        "best_adapter_dir": str(MODELS_DIR / f"seed_{best['seed']}" / "best_stage2"),
        "aggregate": {
            "ei_auroc_mean": round(float(np.mean([r["ei_n200_auroc"] for r in seed_results])), 4),
            "ei_auroc_std": round(float(np.std([r["ei_n200_auroc"] for r in seed_results])), 4),
            "ei_macro_f1_mean": round(float(np.mean([r["ei_n200_macro_f1"] for r in seed_results])), 4),
            "ei_macro_f1_std": round(float(np.std([r["ei_n200_macro_f1"] for r in seed_results])), 4),
            "ei_swap_flip_mean": round(float(np.mean([r["ei_swaps_flip_rate"] for r in seed_results])), 4),
            "ei_swap_flip_std": round(float(np.std([r["ei_swaps_flip_rate"] for r in seed_results])), 4),
        },
        "per_seed": seed_results,
    }
    assert_public_safe_report(summary)
    SELECTION_OUT.parent.mkdir(parents=True, exist_ok=True)
    SELECTION_OUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Best seed={best['seed']} (score={best['selection_score']}); saved {SELECTION_OUT}")
    return 0


V02_STAGE1_CKPT = Path("artifacts/v02_modernbert_wanli_nli")
V031_MODELS_DIR = Path("artifacts/v03_1_models")
V031_SELECTION_OUT = Path("artifacts/v03_dev/v03_1_seed_selection.json")


def _load_wanli_subset_48k(seed: int, tokenizer: Any) -> Dataset:
    from datasets import load_dataset  # noqa: PLC0415

    wanli_map = {"entailment": 0, "contradiction": 1, "neutral": 2}
    rng = random.Random(seed)
    ds = load_dataset("alisawuffles/WANLI", split="train")
    buckets: dict[int, list[dict[str, Any]]] = {0: [], 1: [], 2: []}
    for r in ds:
        lbl = wanli_map.get(str(r["gold"]).lower())
        if lbl is not None:
            buckets[lbl].append({"premise": str(r["premise"]), "hypothesis": str(r["hypothesis"]), "label": lbl})
    chosen: list[dict[str, Any]] = []
    for lbl in (0, 1, 2):
        rng.shuffle(buckets[lbl])
        chosen.extend(buckets[lbl][:16000])
    rng.shuffle(chosen)
    sub_ds = Dataset.from_list(chosen)

    def _tok(batch: dict[str, list[Any]]) -> dict[str, Any]:
        enc = tokenizer(batch["premise"], batch["hypothesis"], truncation=True, max_length=256)
        enc["labels"] = batch["label"]
        return enc

    return sub_ds.map(_tok, batched=True, remove_columns=["premise", "hypothesis", "label"], load_from_cache_file=False)


def _eval_multidomain_dev(
    model: Any,
    tokenizer: Any,
    ei_pairs: list[tuple[str, str]],
    ei_counts: list[int],
    ei_labels: np.ndarray,
    rt_pairs: list[tuple[str, str]],
    rt_counts: list[int],
    rt_labels: np.ndarray,
    swap_c_pairs: list[tuple[str, str]],
    swap_p_pairs: list[tuple[str, str]],
    *,
    max_length: int = MAX_LENGTH,
    ei_w: float = 0.35,
    rt_w: float = 0.35,
) -> dict[str, float]:
    was_training = model.training
    model.eval()

    def _pred_lgs(pairs: list[tuple[str, str]]) -> np.ndarray:
        chunks: list[np.ndarray] = []
        with torch.inference_mode():
            for i in range(0, len(pairs), 16):
                ch = pairs[i : i + 16]
                enc = tokenizer(
                    [p[0] for p in ch],
                    [p[1] for p in ch],
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                ).to("cuda")
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg = model(**enc).logits.float().cpu().numpy()
                chunks.append(lg)
        return np.vstack(chunks)

    def _agg_probs(pairs: list[tuple[str, str]], counts: list[int]) -> np.ndarray:
        flat = _pred_lgs(pairs)
        docs: list[np.ndarray] = []
        cur = 0
        for cnt in counts:
            sub = flat[cur : cur + cnt]
            cur += cnt
            sh = sub - np.max(sub, axis=1, keepdims=True)
            pr = np.exp(sh) / np.sum(np.exp(sh), axis=1, keepdims=True)
            fail_idx = [j for j in range(cnt) if int(np.argmax(pr[j])) == 1]
            best_j = max(fail_idx, key=lambda j: float(pr[j, 1])) if fail_idx else min(range(cnt), key=lambda j: float(pr[j, 0]))
            docs.append(pr[best_j])
        return np.vstack(docs)

    ei_probs = _agg_probs(ei_pairs, ei_counts)
    rt_probs = _agg_probs(rt_pairs, rt_counts)

    def _pf_auroc(probs: np.ndarray, yt: np.ndarray) -> float:
        mask = np.isin(yt, [0, 1])
        return _binary_auroc(
            (yt[mask] == 1).astype(np.int64),
            probs[mask, 1] / np.maximum(1e-12, probs[mask, 0] + probs[mask, 1]),
        )

    ei_auroc = _pf_auroc(ei_probs, ei_labels)
    rt_auroc = _pf_auroc(rt_probs, rt_labels)
    ei_f1 = _compute_metrics((ei_probs, ei_labels))["macro_f1"]

    c_pred = np.argmax(_pred_lgs(swap_c_pairs), axis=1)
    p_pred = np.argmax(_pred_lgs(swap_p_pairs), axis=1)
    c_pass = [i for i, v in enumerate(c_pred) if v == 0]
    swap_flip = sum(1 for i in c_pass if p_pred[i] == 1) / len(c_pass) if c_pass else 0.0

    dev_score = ei_w * ei_auroc + rt_w * rt_auroc + 0.15 * ei_f1 + 0.15 * swap_flip
    if was_training:
        model.train()
    return {
        "ei_auroc": round(ei_auroc, 4),
        "rt_auroc": round(rt_auroc, 4),
        "ei_macro_f1": round(ei_f1, 4),
        "swap_flip": round(swap_flip, 4),
        "dev_score": round(dev_score, 4),
    }


class _MultiDomainDevCallback(TrainerCallback):
    def __init__(
        self,
        eval_every: int,
        best_dir: Path,
        tokenizer: Any,
        dev_bundle: tuple[Any, ...],
        *,
        max_length: int = MAX_LENGTH,
        ei_w: float = 0.35,
        rt_w: float = 0.35,
    ) -> None:
        self.eval_every = eval_every
        self.best_dir = best_dir
        self.tokenizer = tokenizer
        self.dev_bundle = dev_bundle
        self.max_length = max_length
        self.ei_w = ei_w
        self.rt_w = rt_w
        self.best_score = -1.0
        self.best_metrics: dict[str, float] = {}
        self.history: list[dict[str, Any]] = []

    def _run_eval(self, model: Any, step: int) -> None:
        res = _eval_multidomain_dev(
            model, self.tokenizer, *self.dev_bundle, max_length=self.max_length, ei_w=self.ei_w, rt_w=self.rt_w
        )
        res["step"] = step
        self.history.append(res)
        improved = res["dev_score"] > self.best_score
        if improved:
            self.best_score = res["dev_score"]
            self.best_metrics = dict(res)
            model.save_pretrained(str(self.best_dir))
            self.tokenizer.save_pretrained(str(self.best_dir))
        print(
            f"[step={step}] dev_score={res['dev_score']:.4f} (best={self.best_score:.4f}) "
            f"EI_AUROC={res['ei_auroc']:.4f} RT_AUROC={res['rt_auroc']:.4f} "
            f"EI_F1={res['ei_macro_f1']:.4f} Swap={res['swap_flip']:.4f}"
            + (" *SAVED*" if improved else ""),
            flush=True,
        )

    def on_step_end(self, args: Any, state: Any, control: Any, model: Any = None, **kwargs: Any) -> None:
        if state.global_step > 0 and state.global_step % self.eval_every == 0:
            self._run_eval(model, int(state.global_step))

    def on_train_end(self, args: Any, state: Any, control: Any, model: Any = None, **kwargs: Any) -> None:
        self._run_eval(model, int(state.global_step))


def _prepare_dev_bundle(*, max_length: int = MAX_LENGTH, top_k: int = TOP_K) -> tuple[Any, ...]:
    from scripts.benchmark_v03_shootout import _load_g2_items, _load_stratified_val_ei  # noqa: PLC0415

    tok_cpu = HFTokenizerAdapter(TOKENIZER_PATH)
    val_ei = _load_stratified_val_ei(tok_cpu, n_target=200)
    all_rt = _load_g2_items(D_VAL_G2_PATH, corpus_filter="ragtruth")
    rt_rng = random.Random(20260301)
    rt_rng.shuffle(all_rt)
    val_rt = all_rt[:200]
    swap_cases = [json.loads(line) for line in EI_SWAPS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]

    def _win_items(items: list[Any]) -> tuple[list[tuple[str, str]], list[int], np.ndarray]:
        pairs: list[tuple[str, str]] = []
        counts: list[int] = []
        for it in items:
            claims = decompose_clinical_claims(it.candidate_response, max_claims=6)
            counts.append(len(claims))
            for cl in claims:
                win = retrieve_evidence_window(
                    it.reference_context, cl.text, tok_cpu, top_k=top_k, max_pair_tokens=max_length
                )
                pairs.append((win.window_text, cl.text))
        yt = np.array([_LABEL_INT[it.label.value] for it in items if it.label is not None], dtype=np.int64)
        return pairs, counts, yt

    ei_pairs, ei_counts, ei_labels = _win_items(val_ei)
    rt_pairs, rt_counts, rt_labels = _win_items(val_rt)
    swap_c_pairs = [
        (
            retrieve_evidence_window(c["reference_context"], c["clean_candidate"], tok_cpu, top_k=top_k, max_pair_tokens=max_length).window_text,
            c["clean_candidate"],
        )
        for c in swap_cases
    ]
    swap_p_pairs = [
        (
            retrieve_evidence_window(c["reference_context"], c["perturbed_candidate"], tok_cpu, top_k=top_k, max_pair_tokens=max_length).window_text,
            c["perturbed_candidate"],
        )
        for c in swap_cases
    ]
    return (ei_pairs, ei_counts, ei_labels, rt_pairs, rt_counts, rt_labels, swap_c_pairs, swap_p_pairs)


def _train_seed_v031(seed: int) -> int:
    _setup_hw(seed)
    t_start = time.perf_counter()
    seed_dir = V031_MODELS_DIR / f"seed_{seed}"
    s2_tmp = seed_dir / "stage2_tmp"
    s2_best = seed_dir / "best_stage2"
    seed_dir.mkdir(parents=True, exist_ok=True)
    s2_best.mkdir(parents=True, exist_ok=True)

    s1_vram = 0.0
    if seed == 42:
        init_ckpt = str(V02_STAGE1_CKPT)
        stage1_source = "reused_v02_wanli_103k_seed42"
        tokenizer = AutoTokenizer.from_pretrained(init_ckpt)
        base_mod = AutoModelForSequenceClassification.from_pretrained(
            init_ckpt,
            num_labels=3,
            attn_implementation="sdpa",
        )
        base_mod.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        lora_cfg = LoraConfig(
            r=32,
            lora_alpha=64,
            lora_dropout=0.10,
            task_type=TaskType.SEQ_CLS,
            target_modules=["Wqkv", "Wo", "Wi"],
            modules_to_save=["classifier", "head"],
        )
        model = get_peft_model(base_mod, lora_cfg)
        model.enable_input_require_grads()
    else:
        stage1_source = f"independent_wanli_48k_lora_seed{seed}"
        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
        collator_s1 = DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8)
        torch.cuda.reset_peak_memory_stats()
        wanli_ds = _load_wanli_subset_48k(seed, tokenizer)
        base_mod = AutoModelForSequenceClassification.from_pretrained(
            BASE_MODEL_ID,
            num_labels=3,
            attn_implementation="sdpa",
        )
        base_mod.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        s1_lora = LoraConfig(
            r=32,
            lora_alpha=64,
            lora_dropout=0.05,
            task_type=TaskType.SEQ_CLS,
            target_modules=["Wqkv", "Wo", "Wi"],
            modules_to_save=["classifier", "head"],
        )
        model = get_peft_model(base_mod, s1_lora)
        model.enable_input_require_grads()
        s1_steps = max(1, (len(wanli_ds) * 2) // 32)
        s1_args = TrainingArguments(
            output_dir=str(seed_dir / "s1_tmp"),
            num_train_epochs=2,
            per_device_train_batch_size=4,
            gradient_accumulation_steps=8,
            learning_rate=1e-4,
            lr_scheduler_type="cosine",
            warmup_steps=max(10, int(0.06 * s1_steps)),
            bf16=True,
            logging_steps=100,
            save_strategy="no",
            dataloader_num_workers=0,
            dataloader_pin_memory=False,
            seed=seed,
            report_to="none",
        )
        s1_trainer = Trainer(model=model, args=s1_args, train_dataset=wanli_ds, data_collator=collator_s1)
        s1_trainer.train()
        s1_vram = round(torch.cuda.max_memory_allocated() / 1e9, 4)
        print(f"[v0.3.1 seed={seed}] Stage 1 peak VRAM={s1_vram:.4f} GB", flush=True)
        if s1_vram > MAX_VRAM_GB:
            raise RuntimeError(f"Stage 1 VRAM {s1_vram:.4f} GB exceeded {MAX_VRAM_GB} GB limit!")
        s1_dir = seed_dir / "stage1_wanli"
        model.save_pretrained(str(s1_dir))
        tokenizer.save_pretrained(str(s1_dir))
        del s1_trainer, wanli_ds
        gc.collect()
        torch.cuda.empty_cache()

    # --- Stage 2 (v0.3.1 anti-forgetting) ---
    torch.cuda.reset_peak_memory_stats()
    collator = DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8)
    train_ds = _load_jsonl_ds(TRAIN_DIR / "d_train_v03_1.jsonl", tokenizer)
    dev_bundle = _prepare_dev_bundle()

    raw_labels = np.array(train_ds["labels"], dtype=np.int64)
    counts = np.bincount(raw_labels, minlength=3).astype(np.float64)
    sqrt_inv = np.sqrt(np.sum(counts) / (3.0 * np.maximum(counts, 1.0)))
    capped = np.clip(sqrt_inv, 0.7, 1.6)
    cw_tensor = torch.tensor(capped, dtype=torch.float32)

    total_s2_steps = max(1, (len(train_ds) * 2) // 32)
    eval_every = max(25, total_s2_steps // 8)
    cb = _MultiDomainDevCallback(eval_every, s2_best, tokenizer, dev_bundle)

    s2_args = TrainingArguments(
        output_dir=str(s2_tmp),
        num_train_epochs=2,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=8,
        learning_rate=5e-5,
        weight_decay=0.05,
        lr_scheduler_type="cosine",
        warmup_steps=max(10, int(0.08 * total_s2_steps)),
        bf16=True,
        logging_steps=50,
        save_strategy="no",
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
        seed=seed,
        report_to="none",
    )
    s2_trainer = _WeightedTrainer(
        cw_tensor,
        model=model,
        args=s2_args,
        train_dataset=train_ds,
        data_collator=collator,
        label_smoothing=0.05,
        fp32_loss=True,
        callbacks=[cb],
    )
    s2_trainer.train()
    s2_vram = round(torch.cuda.max_memory_allocated() / 1e9, 4)
    rss = _rss_gb()
    print(
        f"[v0.3.1 seed={seed}] Stage 2 peak VRAM={s2_vram:.4f} GB, RSS={rss:.2f} GB, "
        f"best_dev_score={cb.best_score:.4f}",
        flush=True,
    )
    if s2_vram > MAX_VRAM_GB:
        raise RuntimeError(f"Stage 2 VRAM {s2_vram:.4f} GB exceeded {MAX_VRAM_GB} GB limit!")

    metrics = {
        "version": "v0.3.1",
        "seed": seed,
        "stage1_source": stage1_source,
        "stage1_peak_vram_gb": s1_vram,
        "stage2_peak_vram_gb": s2_vram,
        "peak_rss_gb": rss,
        "wall_clock_seconds": round(time.perf_counter() - t_start, 2),
        "class_weights": [round(float(v), 4) for v in capped],
        "best_dev_metrics": cb.best_metrics,
        "dev_history": cb.history,
    }
    (seed_dir / f"seed_{seed}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    del s2_trainer, model, base_mod, train_ds
    gc.collect()
    torch.cuda.empty_cache()
    return 0


def _train_seed_v032(seed: int, stage1_ckpt: Path) -> int:
    if not stage1_ckpt.exists():
        raise FileNotFoundError(f"Stage-1 checkpoint not found: {stage1_ckpt}")
    _setup_hw(seed)
    t_start = time.perf_counter()
    seed_dir = MODELS_DIR / f"v032_seed_{seed}"
    s2_tmp = seed_dir / "stage2_tmp"
    s2_best = seed_dir / "best_stage2"
    seed_dir.mkdir(parents=True, exist_ok=True)
    s2_best.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(str(stage1_ckpt))
    base_mod = AutoModelForSequenceClassification.from_pretrained(
        str(stage1_ckpt),
        num_labels=3,
        attn_implementation="sdpa",
    )
    base_mod.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.10,
        task_type=TaskType.SEQ_CLS,
        target_modules=["Wqkv", "Wo", "Wi"],
        modules_to_save=["classifier", "head"],
    )
    model = get_peft_model(base_mod, lora_cfg)
    model.enable_input_require_grads()

    torch.cuda.reset_peak_memory_stats()
    collator = DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8)
    train_ds = _load_jsonl_ds(TRAIN_DIR / "d_train_v03_2.jsonl", tokenizer, max_length=512)
    dev_bundle = _prepare_dev_bundle(max_length=512, top_k=6)

    raw_labels = np.array(train_ds["labels"], dtype=np.int64)
    counts = np.bincount(raw_labels, minlength=3).astype(np.float64)
    sqrt_inv = np.sqrt(np.sum(counts) / (3.0 * np.maximum(counts, 1.0)))
    capped = np.clip(sqrt_inv, 0.7, 1.6)
    cw_tensor = torch.tensor(capped, dtype=torch.float32)

    total_s2_steps = max(1, (len(train_ds) * 2) // 32)
    eval_every = max(25, total_s2_steps // 8)
    cb = _MultiDomainDevCallback(eval_every, s2_best, tokenizer, dev_bundle, max_length=512, ei_w=0.45, rt_w=0.25)

    s2_args = TrainingArguments(
        output_dir=str(s2_tmp),
        num_train_epochs=2,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=8,
        learning_rate=5e-5,
        weight_decay=0.05,
        lr_scheduler_type="cosine",
        warmup_steps=max(10, int(0.08 * total_s2_steps)),
        bf16=True,
        logging_steps=50,
        save_strategy="no",
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
        seed=seed,
        report_to="none",
    )
    s2_trainer = _WeightedTrainer(
        cw_tensor,
        model=model,
        args=s2_args,
        train_dataset=train_ds,
        data_collator=collator,
        label_smoothing=0.05,
        fp32_loss=True,
        callbacks=[cb],
    )
    s2_trainer.train()
    s2_vram = round(torch.cuda.max_memory_allocated() / 1e9, 4)
    rss = _rss_gb()
    print(
        f"[v0.3.2 seed={seed}] Stage 2 peak VRAM={s2_vram:.4f} GB, RSS={rss:.2f} GB, "
        f"best_dev_score={cb.best_score:.4f}",
        flush=True,
    )
    if s2_vram > 2.2:
        raise RuntimeError(f"v0.3.2 Stage 2 VRAM {s2_vram:.4f} GB exceeded 2.2 GB limit!")

    metrics = {
        "version": "v0.3.2",
        "seed": seed,
        "stage1_checkpoint": str(stage1_ckpt),
        "max_length": 512,
        "top_k": 6,
        "stage2_peak_vram_gb": s2_vram,
        "peak_rss_gb": rss,
        "wall_clock_seconds": round(time.perf_counter() - t_start, 2),
        "class_weights": [round(float(v), 4) for v in capped],
        "best_dev_metrics": cb.best_metrics,
        "dev_history": cb.history,
    }
    (seed_dir / f"seed_{seed}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    del s2_trainer, model, base_mod, train_ds
    gc.collect()
    torch.cuda.empty_cache()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Train independent v0.3/v0.3.1/v0.3.2 LoRA seeds")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--select-only", action="store_true")
    parser.add_argument("--version", choices=("v030", "v031", "v032"), default="v030")
    parser.add_argument("--stage1-checkpoint", type=Path, default=V02_STAGE1_CKPT)
    args = parser.parse_args()
    if args.version == "v032":
        if args.select_only:
            results = []
            for s in (42, 2026):
                p = MODELS_DIR / f"v032_seed_{s}" / f"seed_{s}_metrics.json"
                if p.exists():
                    m = json.loads(p.read_text(encoding="utf-8"))
                    results.append({"seed": s, **m["best_dev_metrics"], "stage1_checkpoint": m["stage1_checkpoint"]})
            best = max(results, key=lambda r: r["dev_score"])
            summary = {
                "phase": "v0.3.2_phase3d_seed_selection",
                "selection_formula": "0.45 * EI_AUROC + 0.25 * RT_AUROC + 0.15 * EI_MacroF1 + 0.15 * Real_EI_Swap_Flip",
                "best_seed": best["seed"],
                "best_adapter_dir": str(MODELS_DIR / f"v032_seed_{best['seed']}" / "best_stage2"),
                "per_seed": results,
            }
            assert_public_safe_report(summary)
            out_sel = Path("artifacts/v03_dev/v03_2_seed_selection.json")
            out_sel.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(f"Best v0.3.2 seed={best['seed']} (dev_score={best['dev_score']})")
            return 0
        if args.seed is None:
            raise ValueError("Pass --seed <int> or --select-only")
        return _train_seed_v032(args.seed, args.stage1_checkpoint)

    if args.version == "v031":
        if args.select_only:
            results = []
            for s in (42, 2026):
                p = V031_MODELS_DIR / f"seed_{s}" / f"seed_{s}_metrics.json"
                if p.exists():
                    m = json.loads(p.read_text(encoding="utf-8"))
                    results.append({"seed": s, **m["best_dev_metrics"], "stage1_source": m["stage1_source"]})
            best = max(results, key=lambda r: r["dev_score"])
            summary = {
                "phase": "v0.3.1_phase3c_seed_selection",
                "selection_formula": "0.35 * EI_AUROC + 0.35 * RT_AUROC + 0.15 * EI_MacroF1 + 0.15 * Real_EI_Swap_Flip",
                "best_seed": best["seed"],
                "best_adapter_dir": str(V031_MODELS_DIR / f"seed_{best['seed']}" / "best_stage2"),
                "per_seed": results,
            }
            assert_public_safe_report(summary)
            V031_SELECTION_OUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(f"Best v0.3.1 seed={best['seed']} (dev_score={best['dev_score']})")
            return 0
        if args.seed is None:
            raise ValueError("Pass --seed <int> or --select-only")
        return _train_seed_v031(args.seed)

    if args.select_only:
        return _select_best_seed([42, 2026])
    if args.seed is None:
        raise ValueError("Pass --seed <int> or --select-only")
    return _train_seed(args.seed)


if __name__ == "__main__":
    raise SystemExit(main())
