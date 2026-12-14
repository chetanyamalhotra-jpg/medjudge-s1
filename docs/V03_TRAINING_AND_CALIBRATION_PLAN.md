# MedJudge-S1 v0.3.0 Training & Calibration Plan (Phase 3B Blueprint)

**Status:** Pre-training design locked after Phase 3A diagnostics (zero GPU training launched yet).  
**Preservation Rule:** All `v0.2.0` confirmatory artifacts (`artifacts/v02_confirmatory/*`, `docs/CONFIRMATORY_RESULTS_v02.md`, `docs/DEVIATIONS.md`, `docs/PREREG_ADDENDUM.md`, `scripts/eval_v02_confirmatory.py`) and sealed holdouts (`data/holdout/g2_tier_a_confirmatory_test.jsonl`, `data/gold/h4_provisional_gold_v02.jsonl`) remain strictly untouched until Phase 3C evaluation.

---

## 1. Windowing Budget (From Step 2 Recall Audit)

- **Selected Default Budget:** `max_pair_tokens = 384`, `top_k = 4` (`chunk batch_size = 8` for CPU ONNX).
  - Gold evidence-span recall (token overlap `>= 0.50` on `d_val_g2` EI `n = 200`): **0.765** overall (`0.840` `<= 1,024`, `0.690` `> 1,024`).
  - Zero-retraining `d_val_g2` EI AUROC: **0.9195** (`FAIL` recall `0.8140`).
  - Latency: **457.9 ms/item** on CPU ONNX (`<= 550 ms` target), **35.9 ms/item** on RTX 3050 `bf16` CUDA (`<= 60 ms` target).
  - *(High-recall GPU-only alternative: `(384, top_k=5)` reaches `0.810` recall / `0.9445` EI AUROC at `38.9 ms` GPU, `589.9 ms` CPU.)*

---

## 2. Strictly Non-Confirmatory Training Data Mix

All training data is strictly disjoint by `entity_id` / `PMCID` / `PMID` from `g2_tier_a_confirmatory_test.jsonl`, `h4_provisional_gold_v02.jsonl`, `d_val_g2.jsonl`, `d_t_g2.jsonl`, `d_tau_v03`, and zero-shot `MedHallu pqa_labeled` (`n = 212`):

1. **Windowed `d_train_g2` (`12,756` rows):**
   - `Evidence Inference`: `4,907` rows decomposed and retrieved with `(384, top_k=4)` (retaining previously truncated `> 1,024`-token RCTs).
   - `RAGTruth`: `7,849` rows retrieved with `(384, top_k=4)` (recovering the `344` rows previously dropped at `1,024` tokens).
2. **Hard Relational Counterfactual Negatives (`FAIL`):**
   - Directional Intervention–Comparator swaps generated strictly from `d_train_g2` EI `PASS` rows using `prompts_merged.csv` (addressing `v0.2`'s `29.03%` real-swap flip rate on `d_val_g2_ei_swaps`).
   - Synthetic 4-type relational perturbations (`intervention_comparator_swap`, `numeric_dosage_ci_perturbation`, `subgroup_broadening`, `clinical_polarity_negation_flip`) generated from `d_train_g2` sentences.
3. **Faithful Abstention `UNKNOWN` Examples:**
   - Unanswerable / missing-evidence pairs labeled `UNKNOWN` (`abstention_status = "faithful_abstention"`) aligned to `docs/TAXONOMY_CONTRACT_v03.md` (sourced from `d_train.jsonl` `medhallu:pqa_artificial` / synthetic unanswerable probes, never `pqa_labeled`).

---

## 3. Multi-Seed Independence & Hardware Budget

- **2 Fully Independent Seeds (`seed_1 = 42`, `seed_2 = 1337`):**
  - Unlike `v0.2.0` (which shared one Stage-1 `WANLI` checkpoint across all 3 Stage-2 seeds), each `v0.3.0` seed trains **Stage-1 (`WANLI` NLI) -> Stage-2 (Windowed Grounding + Relational Negatives)** independently with its own random seed and data shuffle.
- **RTX 3050 4 GB Constraints:** `max_length = 384`, `bf16 = True`, `sdpa`, `LoRA r=32, alpha=64` on `['Wqkv', 'Wo', 'Wi']` + unfrozen classifier head, peak VRAM ceiling `<= 3.4 GB`.

---

## 4. Dual-Output FP32 ONNX Export & OOD Gate

- Export merged best-seed model to `artifacts/v03_model/onnx/model_fp32.onnx` with **dual outputs**: `["logits", "pooled_embedding"]` (`opset >= 17`).
- Verify strict numerical parity against PyTorch (`max_abs_logit_diff < 1e-4`, `100%` argmax agreement, `max_abs_emb_diff < 1e-4`) via zero-`torch` subprocess.
- Fit `MahalanobisOodGate` / `HybridOodGate` (`medjudge/calibration/ood_mahalanobis.py`) on `d_t_v03` pooled embeddings to gate OOD clinical notes (`MEDEC-MS`) before softmax thresholding:
  - Phase 3A dev validation (`artifacts/v03_dev/ood_mahalanobis_dev.json`) showed `HybridOodGate` achieves **1.0000 AUROC** (`100%` flagged at `5%` ID FPR) vs. `0.5327` windowed logit energy on `empty_reference` `MEDEC-MS` misroutes, while `self_reference` worst-case OOD (note copied verbatim into reference) remains hard (`0.119` Mahalanobis, `0.604` energy) and continues to be protected by `force_tier2: true` on `MEDEC-MS` rubrics.

---

## 5. Powered Calibration (`d_t_v03` + `d_tau_v03`) & LTT Certification

- **Why `v0.2` Failed LTT:** `d_tau_g2` had only `592` in-window rows, leaving `53` `PASS` and `21` `FAIL` candidates at `tau >= 0.97`—below the exact finite-sample zero-error floor (`min_n_req = 149` for `alpha=0.02, delta=0.05`; `min_n_req = 59` for `alpha=0.05, delta=0.05`).
- **`v0.3.0` Calibration Splits:**
  - `d_t_v03`: `n >= 1,000` disjoint in-window pairs for `VectorCalibrator` (`w * logits + b`) + `MahalanobisOodGate` fitting.
  - `d_tau_v03`: **`n >= 1,500` disjoint in-window pairs** (sourced from held-out `d_train_g2` entities carved before training + `d_tau_g2` in-window pairs, strictly disjoint from `d_val_g2` and confirmatory test).
  - Run `fit_ltt_thresholds` (`delta_conf = 0.05`, `min_accepted = 50`) at `alpha = 0.05` and `alpha = 0.02`; if `alpha = 0.02` remains uncertifiable, LTT's certified abstention rule cleanly falls back to `alpha = 0.05` or Tier 2 routing rather than `min_n = 1`.
- **Tier 2 Benchmark Reference:** Phase 3A Step 3 showed `deepseek-flash` (`v0.3.0` prompt, `non-thinking`) achieves `82.08%` accuracy and `97.96%` `FAIL` recall on `MedHallu pqa_labeled` (`n = 212`) at `\$0.1962` off-peak per 1,000 items (`1.72s` p50), setting a clear operational bar that any `v0.3.0` local cascade must beat on latency/cost without sacrificing `FAIL` recall.
