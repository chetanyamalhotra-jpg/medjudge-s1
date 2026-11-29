"""Step 1 Pre-Checks: RAGTruth truncation/span survival, UNKNOWN style probes, & EI anti-prior slice."""

from __future__ import annotations

import gc
import json
import math
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import datasets
import numpy as np
import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from sklearn.metrics import roc_auc_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

from medjudge.schemas.models import Verdict
from medjudge.training.distillation import _compute_roc_auc, run_style_only_probe
from medjudge.training.env_guard import check_peak_vram_budget, validate_training_guardrails

DEBERTA_ID = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
MODERNBERT_ID = "thomas-sounack/BioClinical-ModernBERT-base"

D_TRAIN_G2 = Path("data/processed_g2/d_train_g2.jsonl")
D_VAL_G2 = Path("data/processed_g2/d_val_g2.jsonl")

SPAN_SURVIVAL_OUT = Path("artifacts/v02_prep/g2_span_survival.json")
ANTI_PRIOR_OUT = Path("artifacts/v02_prep/ei_anti_prior_ids.json")
PRECHECKS_OUT = Path("artifacts/v02_prep/g2_prechecks_report.json")
TMP_PROBE_DIR = Path("artifacts/v02_prep/_tmp_ei_cand_probe")

SEED = 42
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


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _parse_g2_text(text: str) -> tuple[str, str]:
    m = _G2_TEXT_RE.search(text)
    if not m:
        raise ValueError("Unexpected g2 text format")
    return m.group(1).strip(), m.group(2).strip()


def _bootstrap_entity_cluster_ci(
    y: np.ndarray,
    oof_probs: np.ndarray,
    entity_ids: list[str],
    *,
    n_resamples: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    by_eid: dict[str, list[int]] = defaultdict(list)
    for idx, eid in enumerate(entity_ids):
        by_eid[eid].append(idx)
    clusters = [np.array(by_eid[k], dtype=np.int64) for k in sorted(by_eid.keys())]
    if len(clusters) < 4:
        return (0.0, 1.0)
    rng = np.random.default_rng(seed)
    n_c = len(clusters)
    aucs: list[float] = []
    for _ in range(n_resamples):
        picked = rng.integers(0, n_c, size=n_c)
        idxs = np.concatenate([clusters[c] for c in picked])
        y_b = y[idxs]
        if len(np.unique(y_b)) < 2:
            continue
        aucs.append(_compute_roc_auc(y_b, oof_probs[idxs]))
    if not aucs:
        return (0.0, 1.0)
    return (round(float(np.percentile(aucs, 2.5)), 4), round(float(np.percentile(aucs, 97.5)), 4))


def _style_oof_for_ci(
    texts: list[str],
    labels: list[Verdict],
    entity_ids: list[str],
    *,
    n_splits: int = 5,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    from collections import Counter  # noqa: PLC0415

    from scipy.optimize import minimize  # noqa: PLC0415

    pairs = [
        (t, lbl, eid)
        for t, lbl, eid in zip(texts, labels, entity_ids, strict=True)
        if lbl in (Verdict.PASS, Verdict.FAIL)
    ]
    y = np.array([1 if lbl == Verdict.PASS else 0 for _, lbl, _ in pairs], dtype=np.int64)
    eids = [eid for _, _, eid in pairs]

    vocab_counter: Counter[str] = Counter()
    tokenized: list[list[str]] = []
    for txt, _, _ in pairs:
        toks = re.findall(r"[a-z]+", txt.lower())
        bigrams = [f"{toks[i]}_{toks[i + 1]}" for i in range(len(toks) - 1)]
        feats = toks + bigrams
        tokenized.append(feats)
        vocab_counter.update(sorted(set(feats)))

    vocab = [tok for tok, _ in sorted(vocab_counter.items(), key=lambda kv: (-kv[1], kv[0]))[:256]]
    tok_to_idx = {tok: i for i, tok in enumerate(vocab)}

    x_raw = np.zeros((len(pairs), len(vocab) + 2), dtype=np.float64)
    for row, (txt, _, _) in enumerate(pairs):
        for tok in tokenized[row]:
            if tok in tok_to_idx:
                x_raw[row, tok_to_idx[tok]] += 1.0
        x_raw[row, -2] = math.log1p(len(txt))
        x_raw[row, -1] = 1.0

    e2i: dict[str, list[int]] = defaultdict(list)
    for idx, eid in enumerate(eids):
        e2i[eid].append(idx)
    uniq_eids = sorted(e2i.keys())
    k_folds = min(n_splits, len(uniq_eids))
    repeats = 5 if len(pairs) <= 500 else 1
    indices = np.arange(len(pairs))
    oof_sum = np.zeros(len(pairs), dtype=np.float64)

    for rep in range(repeats):
        rng = np.random.default_rng(seed + rep * 1009)
        strata: dict[float, list[str]] = defaultdict(list)
        for eid in uniq_eids:
            strata[round(float(np.mean(y[e2i[eid]])), 2)].append(eid)
        fold_ents: list[list[str]] = [[] for _ in range(k_folds)]
        for sk in sorted(strata.keys()):
            arr = np.array(strata[sk], dtype=object)
            rng.shuffle(arr)
            for k_i, eid in enumerate(arr):
                fold_ents[k_i % k_folds].append(str(eid))
        folds = [
            np.array([i for eid in fl for i in e2i[eid]], dtype=np.int64) for fl in fold_ents if fl
        ]
        rep_oof = np.zeros(len(pairs), dtype=np.float64)
        for va in folds:
            tr = np.setdiff1d(indices, va)
            x_tr = x_raw[tr].copy()
            x_va = x_raw[va].copy()
            y_tr = y[tr]
            mean_tr = np.mean(x_tr[:, :-1], axis=0)
            std_tr = np.std(x_tr[:, :-1], axis=0)
            std_tr[std_tr < 1e-8] = 1.0
            x_tr[:, :-1] = (x_tr[:, :-1] - mean_tr) / std_tr
            x_va[:, :-1] = (x_va[:, :-1] - mean_tr) / std_tr

            def _loss(w: np.ndarray, xb: np.ndarray = x_tr, yb: np.ndarray = y_tr) -> float:
                z = np.clip(xb @ w, -20.0, 20.0)
                p = 1.0 / (1.0 + np.exp(-z))
                return float(
                    -np.mean(yb * np.log(p + 1e-12) + (1 - yb) * np.log(1 - p + 1e-12))
                    + 0.5 * float(np.sum(w[:-1] ** 2))
                )

            res = minimize(_loss, np.zeros(x_raw.shape[1]), method="L-BFGS-B")
            rep_oof[va] = 1.0 / (1.0 + np.exp(-np.clip(x_va @ res.x, -20.0, 20.0)))
        oof_sum += rep_oof
    return y, oof_sum / float(repeats), eids


def _run_ragtruth_truncation_audit(
    train_rows: list[dict[str, Any]], val_rows: list[dict[str, Any]], tok_deb: Any, tok_mb: Any
) -> tuple[dict[str, Any], dict[str, Any]]:
    raw_spans: dict[str, list[dict[str, Any]]] = {}
    for sp in ("train", "test"):
        ds = datasets.load_dataset("wandb/RAGTruth-processed", split=sp)
        for row in ds:
            if row.get("task_type") not in ("QA", "Summary") or row.get("quality") != "good":
                continue
            rid = f"ragtruth:{sp}:{row['id']}"
            hl_raw = row.get("hallucination_labels")
            try:
                spans = json.loads(hl_raw) if isinstance(hl_raw, str) and hl_raw.strip() else []
            except json.JSONDecodeError:
                spans = []
            raw_spans[rid] = spans if isinstance(spans, list) else []

    sidecar: dict[str, Any] = {}
    summary: dict[str, Any] = {}

    for split_name, rows in (("d_train_g2", train_rows), ("d_val_g2", val_rows)):
        rt_rows = [r for r in rows if (r.get("metadata") or {}).get("corpus") == "ragtruth"]
        over_512_deb = 0
        over_1024_deb = 0
        over_512_mb = 0
        over_1024_mb = 0

        fail_total = 0
        fail_trunc_512_full = 0
        fail_trunc_1024_full = 0
        fail_trunc_512_cand_only = 0
        fail_trunc_1024_cand_only = 0

        unk_total = 0
        unk_trunc_512_full = 0
        unk_trunc_1024_full = 0
        unk_trunc_512_cand_only = 0
        unk_trunc_1024_cand_only = 0

        for r in rt_rows:
            rid = str(r["record_id"])
            lbl = str(r["label"])
            knowledge, candidate = _parse_g2_text(str(r["text"]))
            deb_len = len(tok_deb(knowledge, candidate, truncation=False)["input_ids"])
            mb_len = len(tok_mb(knowledge, candidate, truncation=False)["input_ids"])
            if deb_len > 512:
                over_512_deb += 1
            if deb_len > 1024:
                over_1024_deb += 1
            if mb_len > 512:
                over_512_mb += 1
            if mb_len > 1024:
                over_1024_mb += 1

            spans = raw_spans.get(rid, [])
            surv_512 = True
            surv_1024 = True
            if lbl == "FAIL":
                fail_total += 1
                conf_spans = [
                    sp for sp in spans if "conflict" in str(sp.get("label_type", "")).lower()
                ]
                ends = [
                    min(len(candidate), max(1, int(sp.get("end", len(candidate)))))
                    for sp in conf_spans
                ] or [len(candidate)]
                earliest_end = min(ends)
                cand_prefix = candidate[:earliest_end]
                full_512 = len(tok_deb(knowledge, cand_prefix, truncation=False)["input_ids"]) <= 512
                full_1024 = len(tok_mb(knowledge, cand_prefix, truncation=False)["input_ids"]) <= 1024
                co_512 = len(tok_deb("", cand_prefix, truncation=False)["input_ids"]) <= 510
                co_1024 = len(tok_mb("", cand_prefix, truncation=False)["input_ids"]) <= 1022
                if not full_512:
                    fail_trunc_512_full += 1
                if not full_1024:
                    fail_trunc_1024_full += 1
                if not co_512:
                    fail_trunc_512_cand_only += 1
                if not co_1024:
                    fail_trunc_1024_cand_only += 1
                surv_512 = full_512
                surv_1024 = full_1024
            elif lbl == "UNKNOWN":
                unk_total += 1
                base_spans = [
                    sp for sp in spans if "baseless" in str(sp.get("label_type", "")).lower()
                ]
                ends = [
                    min(len(candidate), max(1, int(sp.get("end", len(candidate)))))
                    for sp in base_spans
                ] or [len(candidate)]
                earliest_end = min(ends)
                cand_prefix = candidate[:earliest_end]
                full_512 = len(tok_deb(knowledge, cand_prefix, truncation=False)["input_ids"]) <= 512
                full_1024 = len(tok_mb(knowledge, cand_prefix, truncation=False)["input_ids"]) <= 1024
                co_512 = len(tok_deb("", cand_prefix, truncation=False)["input_ids"]) <= 510
                co_1024 = len(tok_mb("", cand_prefix, truncation=False)["input_ids"]) <= 1022
                if not full_512:
                    unk_trunc_512_full += 1
                if not full_1024:
                    unk_trunc_1024_full += 1
                if not co_512:
                    unk_trunc_512_cand_only += 1
                if not co_1024:
                    unk_trunc_1024_cand_only += 1
                surv_512 = full_512
                surv_1024 = full_1024

            sidecar[rid] = {
                "split": split_name,
                "label": lbl,
                "deberta_tokens": deb_len,
                "modernbert_tokens": mb_len,
                "span_survives_512": surv_512,
                "span_survives_1024": surv_1024,
            }

        n_rt = max(1, len(rt_rows))
        summary[split_name] = {
            "n_ragtruth": len(rt_rows),
            "deberta_pct_over_512": round(100.0 * over_512_deb / n_rt, 2),
            "deberta_pct_over_1024": round(100.0 * over_1024_deb / n_rt, 2),
            "modernbert_pct_over_512": round(100.0 * over_512_mb / n_rt, 2),
            "modernbert_pct_over_1024": round(100.0 * over_1024_mb / n_rt, 2),
            "fail_count": fail_total,
            "fail_pct_span_truncated_512_full_seq": round(
                100.0 * fail_trunc_512_full / max(1, fail_total), 2
            ),
            "fail_pct_span_truncated_1024_full_seq": round(
                100.0 * fail_trunc_1024_full / max(1, fail_total), 2
            ),
            "fail_pct_span_truncated_512_cand_only": round(
                100.0 * fail_trunc_512_cand_only / max(1, fail_total), 2
            ),
            "fail_pct_span_truncated_1024_cand_only": round(
                100.0 * fail_trunc_1024_cand_only / max(1, fail_total), 2
            ),
            "unknown_count": unk_total,
            "unknown_pct_span_truncated_512_full_seq": round(
                100.0 * unk_trunc_512_full / max(1, unk_total), 2
            ),
            "unknown_pct_span_truncated_1024_full_seq": round(
                100.0 * unk_trunc_1024_full / max(1, unk_total), 2
            ),
            "unknown_pct_span_truncated_512_cand_only": round(
                100.0 * unk_trunc_512_cand_only / max(1, unk_total), 2
            ),
            "unknown_pct_span_truncated_1024_cand_only": round(
                100.0 * unk_trunc_1024_cand_only / max(1, unk_total), 2
            ),
        }

    return summary, sidecar


def _run_unknown_style_probes(val_rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for corpus in ("evidence_inference", "ragtruth"):
        sub = [r for r in val_rows if (r.get("metadata") or {}).get("corpus") == corpus]
        texts = [str(r["text"]) for r in sub]
        labels = [
            Verdict.PASS if str(r["label"]) == "UNKNOWN" else Verdict.FAIL for r in sub
        ]
        eids = [str(r["entity_id"]) for r in sub]
        res = run_style_only_probe(texts, labels, max_auc=0.55, entity_ids=eids)
        y_ci, oof_ci, eids_ci = _style_oof_for_ci(texts, labels, eids)
        ci_low, ci_high = _bootstrap_entity_cluster_ci(y_ci, oof_ci, eids_ci)
        status = "INCONCLUSIVE" if len(sub) < 150 else ("PASS" if res.passed else "FAIL")
        out[corpus] = {
            "status": status,
            "n": len(sub),
            "n_unknown": int(sum(1 for r in sub if str(r["label"]) == "UNKNOWN")),
            "unique_entities": len(set(eids)),
            "cv_roc_auc": res.cv_roc_auc,
            "ci_95": [ci_low, ci_high],
            "cv_accuracy": res.cv_accuracy,
            "reason": res.reason,
            "top_positive_features": res.top_positive_features[:5],
            "top_negative_features": res.top_negative_features[:5],
        }
    return out


def _extract_ei_anti_prior(
    train_rows: list[dict[str, Any]], val_rows: list[dict[str, Any]], tok_deb: Any
) -> dict[str, Any]:
    env_cfg = validate_training_guardrails(
        use_flash_attn=False,
        torch_compile=False,
        attn_implementation="sdpa",
        dataloader_num_workers=0,
        prefer_bf16=True,
    )
    dtype = torch.bfloat16 if env_cfg.use_bf16 else torch.float32
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ei_tr = [
        r
        for r in train_rows
        if (r.get("metadata") or {}).get("corpus") == "evidence_inference"
        and str(r["label"]) in ("PASS", "FAIL")
    ]
    ei_va = [
        r
        for r in val_rows
        if (r.get("metadata") or {}).get("corpus") == "evidence_inference"
        and str(r["label"]) in ("PASS", "FAIL")
    ]

    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    np.random.seed(SEED)

    base_model = AutoModelForSequenceClassification.from_pretrained(DEBERTA_ID, dtype=dtype)
    l2i = {str(k).lower(): int(v) for k, v in dict(base_model.config.label2id).items()}
    entail_idx, contra_idx = l2i["entailment"], l2i["contradiction"]
    native_map = {"PASS": entail_idx, "FAIL": contra_idx}

    base_model.enable_input_require_grads()
    peft_model = get_peft_model(
        base_model,
        LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=["query_proj", "key_proj", "value_proj", "dense"],
            modules_to_save=["classifier", "pooler"],
        ),
    )

    tr_ds = Dataset.from_list(
        [
            {"hyp": _parse_g2_text(str(r["text"]))[1], "label": native_map[str(r["label"])]}
            for r in ei_tr
        ]
    ).map(
        lambda b: tok_deb([""] * len(b["hyp"]), b["hyp"], truncation=True, max_length=128),
        batched=True,
        remove_columns=["hyp"],
    )
    steps_per_epoch = max(1, math.ceil(len(tr_ds) / (8 * 4)))
    total_steps = steps_per_epoch * 2
    TMP_PROBE_DIR.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    trainer = Trainer(
        model=peft_model,
        args=TrainingArguments(
            output_dir=str(TMP_PROBE_DIR),
            num_train_epochs=2,
            learning_rate=5e-5,
            lr_scheduler_type="cosine",
            warmup_steps=max(1, int(round(0.1 * total_steps))),
            per_device_train_batch_size=8,
            gradient_accumulation_steps=4,
            bf16=env_cfg.use_bf16,
            fp16=False,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            dataloader_num_workers=0,
            eval_strategy="no",
            save_strategy="no",
            logging_steps=100,
            seed=SEED,
            torch_compile=False,
            report_to=[],
        ),
        train_dataset=tr_ds,
        data_collator=DataCollatorWithPadding(tokenizer=tok_deb),
        callbacks=[_NanGuardCallback()],
    )
    trainer.train()
    peak_alloc = round(check_peak_vram_budget(3.40), 4)

    peft_model.eval()
    peft_model.to(device)
    hyps = [_parse_g2_text(str(r["text"]))[1] for r in ei_va]
    chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for s in range(0, len(hyps), 16):
            bh = hyps[s : s + 16]
            enc = tok_deb(
                [""] * len(bh), bh, padding=True, truncation=True, max_length=128, return_tensors="pt"
            ).to(device)
            chunks.append(peft_model(**enc).logits.float().cpu().numpy())
    raw_logits = np.concatenate(chunks, axis=0)[:, [entail_idx, contra_idx]]
    shifted = raw_logits - np.max(raw_logits, axis=-1, keepdims=True)
    probs = np.exp(shifted) / np.sum(np.exp(shifted), axis=-1, keepdims=True)
    y_bin = np.array([0 if str(r["label"]) == "PASS" else 1 for r in ei_va], dtype=int)
    auroc = round(float(roc_auc_score(y_bin, probs[:, 1])), 4)

    scored: list[dict[str, Any]] = []
    for i, r in enumerate(ei_va):
        p_fail = float(probs[i, 1])
        p_wrong = p_fail if y_bin[i] == 0 else (1.0 - p_fail)
        scored.append(
            {
                "record_id": str(r["record_id"]),
                "entity_id": str(r["entity_id"]),
                "label": str(r["label"]),
                "p_fail": round(p_fail, 4),
                "p_wrong": round(p_wrong, 4),
            }
        )

    high_conf_wrong = [x for x in scored if x["p_wrong"] >= 0.65]
    if len(high_conf_wrong) >= 100:
        selected = sorted(high_conf_wrong, key=lambda x: -x["p_wrong"])
        rule = "p_wrong >= 0.65"
    else:
        mis = [x for x in scored if x["p_wrong"] > 0.50]
        target_n = max(1, len(scored) // 4)
        pool = sorted(mis if len(mis) >= target_n else scored, key=lambda x: -x["p_wrong"])
        selected = pool[:target_n]
        rule = "top_quartile_highest_p_wrong_fallback"

    del trainer, peft_model, base_model, tr_ds
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "probe_model_id": DEBERTA_ID,
        "release_eligible_probe": False,
        "train_n": len(ei_tr),
        "val_n": len(ei_va),
        "candidate_only_auroc": auroc,
        "wall_clock_seconds": round(time.perf_counter() - t0, 2),
        "peak_alloc_gb": peak_alloc,
        "selection_rule": rule,
        "n_p_wrong_ge_065": len(high_conf_wrong),
        "n_misclassified": int(sum(1 for x in scored if x["p_wrong"] > 0.50)),
        "n_selected": len(selected),
        "selected_record_ids": [x["record_id"] for x in selected],
        "selected_items": selected,
    }


def main() -> int:
    tok_deb = AutoTokenizer.from_pretrained(DEBERTA_ID)
    tok_mb = AutoTokenizer.from_pretrained(MODERNBERT_ID)

    train_rows = _load_jsonl(D_TRAIN_G2)
    val_rows = _load_jsonl(D_VAL_G2)

    trunc_summary, span_sidecar = _run_ragtruth_truncation_audit(
        train_rows, val_rows, tok_deb, tok_mb
    )
    SPAN_SURVIVAL_OUT.parent.mkdir(parents=True, exist_ok=True)
    SPAN_SURVIVAL_OUT.write_text(json.dumps(span_sidecar, indent=2), encoding="utf-8")

    unknown_probes = _run_unknown_style_probes(val_rows)
    anti_prior = _extract_ei_anti_prior(train_rows, val_rows, tok_deb)
    ANTI_PRIOR_OUT.write_text(json.dumps(anti_prior, indent=2), encoding="utf-8")

    report = {
        "license_policy": {
            "release_candidate_model": MODERNBERT_ID,
            "release_candidate_license": "MIT",
            "diagnostic_ceiling_model": DEBERTA_ID,
            "diagnostic_ceiling_policy": "DIAGNOSTIC CEILING ONLY (upstream ANLI is CC BY-NC 4.0; never a release candidate)",
        },
        "ragtruth_truncation_audit": trunc_summary,
        "span_survival_sidecar_path": str(SPAN_SURVIVAL_OUT),
        "unknown_style_probes": unknown_probes,
        "ei_anti_prior_slice": {
            "path": str(ANTI_PRIOR_OUT),
            "candidate_only_auroc": anti_prior["candidate_only_auroc"],
            "selection_rule": anti_prior["selection_rule"],
            "n_p_wrong_ge_065": anti_prior["n_p_wrong_ge_065"],
            "n_misclassified": anti_prior["n_misclassified"],
            "n_selected": anti_prior["n_selected"],
        },
    }
    PRECHECKS_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
