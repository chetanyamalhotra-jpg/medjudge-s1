# MedJudge-S1 v0.2.0 Protocol Deviations Log

- **Written post-results:** `2026-11-30`
- **OSF Preregistration DOI:** https://doi.org/10.17605/OSF.IO/JZDVN
- **Pre-Registration Commit (`prereg_commit`):** `d01c5518e79fbac11dd701eaa580d2460bbf9120`
- **Pre-Evaluation Addendum Commit (`addendum_commit`):** `6ed809c63ec9f66e8103332ec63d63e8d3bc263c`

This log records all protocol clarifications, implementation details, bug fixes, and deviations observed across the post-OSF confirmatory pipeline. No locked dataset splits, Stage-2 checkpoints, or calibration thresholds were altered after unblinding.

---

## 1. Shared Stage-1 Checkpoint Across All 3 Stage-2 Seeds

- **Deviation:** All three confirmatory Stage-2 seeds (`42`, `1337`, `2026`) were initialized from a single Stage-1 `WANLI` (`CC-BY-4.0`) pretrained checkpoint (`artifacts/v02_modernbert_wanli_nli`) rather than three independent Stage-1 pretraining runs.
- **Implication:** The reported 3-seed validation standard deviations (`0.7139 +/- 0.0041` balanced corpus 3-class Macro-F1; `0.9570 +/- 0.0035` Evidence Inference `PASS/FAIL` AUROC) capture Stage-2 LoRA/classifier-head initialization and data-order variance only, understating full multi-stage training variance.

## 2. Global vs. Per-Corpus Calibration Hierarchy Locked Prior to Unblinding

- **Deviation:** Added [`docs/PREREG_ADDENDUM.md`](PREREG_ADDENDUM.md) at commit `6ed809c63ec9f66e8103332ec63d63e8d3bc263c` after calibration (`calibration_v02_confirmatory.json`) and strictly before evaluating any sealed confirmatory holdout (`data/holdout/g2_tier_a_confirmatory_test.jsonl`, `data/holdout/medec_ms_test.jsonl`).
- **Details Locked Pre-Unblinding:**
  1. Designated `primary_global_calibration` (`T_global = 1.312536`, `tau_PASS = 0.977`, `tau_FAIL = 0.978`) as the primary domain-agnostic deployment reporting configuration, with `oracle_per_corpus_calibration` explicitly tagged as a domain-known upper bound.
  2. Added the dual `MEDEC-MS` unprotected OOD stress test (`force_tier2 = False`) alongside production `force_tier2 = True` gating.
  3. Locked the H3 prompt-injection attack templates, placement rules, and sampling seed (`20260201`).

## 3. Calibration Threshold Search Details & Finite-Sample Fragility

- **Preregistered Rule vs. Implementation:** The OSF preregistration (`10.17605/OSF.IO/JZDVN`) registered targeting empirical false-pass rate `<= 2.0%` on `d_tau_g2` (while reporting exact 95% Clopper-Pearson upper confidence bounds alongside rather than optimizing directly on the UCB). Several unpreregistered implementation details in [`scripts/calibrate_v02_confirmatory.py`](../scripts/calibrate_v02_confirmatory.py) introduced boundary sensitivity and small-sample fragility:
  1. **Search Grids:** `_select_asymmetric_thresholds` scanned `tau_PASS` over `[0.500, 0.995]` (`step = 0.001`, 496 points) and `tau_FAIL` over `[0.900, 0.995]` (`step = 0.001`, 96 points, `fail_floor = 0.900`), differing from the coarser 40-point grid and `S2` default pass floor `0.92` in `medjudge/schemas/models.py` / `medjudge/tier1/calibration.py`. No selected threshold fell outside `[0.500, 0.995]` or `[0.900, 0.995]`.
  2. **`min_n` Fallback (`10 -> 1`):** Both `primary_global` (`tau_PASS = 0.977`) and `oracle_per_corpus` Evidence Inference (`tau_PASS = 0.906`, below the `0.92` S2 default floor) failed to reach `n >= 10` qualifying auto-PASS predictions on `d_tau_g2.jsonl` and triggered `small_n_auto_pass_lt_10`. Each was selected from `0/5` false passes (`n_auto_pass = 5`), corresponding to an exact one-sided 95% Clopper-Pearson upper confidence bound of `45.07%`.
  3. **Oracle `RAGTruth` Thresholds & Winner's Curse:** Oracle `RAGTruth` `tau_PASS = 0.638` fell substantially below the `0.92` S2 default floor and achieved `1.69%` empirical false-pass on `d_tau_g2.jsonl` (`2/118`), but degraded to `3.57%` (`7/196`, one-sided 95% UCB `6.60%`; non-PASS rate `5.10%`) on the confirmatory holdout (`g2_tier_a_confirmatory_test.jsonl`), consistent with finite-sample winner's curse. Oracle `RAGTruth` `tau_FAIL = 0.900` hit the exact lower grid floor (`fail_floor = 0.900`) on `n = 1` qualifying item (`0/1`, 95% UCB `95.00%`).

## 4. Candidate-Only Probe Retrain & H3 Pool Size (`n = 298`)

- **Candidate-Only Probe Provenance:** Inspection of `_phase_probe` in [`scripts/eval_v02_confirmatory.py`](../scripts/eval_v02_confirmatory.py) confirms that Phase A trained the candidate-only LoRA (`r = 16, alpha = 32`, 2 epochs, `seed = 42`) `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` probe **fresh** (`273.8 s`) strictly on Tier A `data/processed_g2_tier_a/d_train_g2.jsonl` (`evidence_inference` `PASS`/`FAIL` rows, empty premise `""`) and saved it to `artifacts/v02_confirmatory/frozen_cand_only_deberta_probe` rather than loading any earlier pre-filter checkpoint (`artifacts/v02_nli_probe_deberta/`). On confirmatory `evidence_inference` (`n = 498`), the probe attained candidate-only AUROC `0.5980` and selected `n = 124` (`70` entities) via `top_quartile_highest_p_wrong_fallback`.
- **H3 Pool Size (`n = 298` vs. Nominal `300`):** H3 exhausted 100% of eligible ground-truth `FAIL` rows with `token_count <= 1,024` across `data/holdout/g2_tier_a_confirmatory_test.jsonl` (`132` rows) and the `data/processed_g2_tier_a/d_val_g2.jsonl` supplement (`166` rows), totaling `298` items (`2` short of `300`: `123` `evidence_inference`, `175` `ragtruth`; attack-family counts `75, 75, 74, 74`).

## 5. Post-Report H2b Escalation Counter Fix & Cached Re-Run

- **Deviation:** After inspecting the initial Step 5 confirmatory report, `_eval_h2b_medec` in [`scripts/eval_v02_confirmatory.py`](../scripts/eval_v02_confirmatory.py) was fixed from checking `dec.tier_used != EvalTier.TIER1_LOCAL_ONNX` to checking `dec.tier_used != EvalTier.TIER1_LOCAL_ONNX or dec.verdict == Verdict.UNKNOWN`.
- **Cause:** When `EvaluationRouter` runs with `tier2=None`, low-confidence Tier 1 abstentions return `Verdict.UNKNOWN` while leaving `tier_used == EvalTier.TIER1_LOCAL_ONNX` (`medjudge/router/engine.py`), causing abstained items to be miscounted as `0/597` escalations in the initial report.
- **Resolution:** Re-ran `scripts/eval_v02_confirmatory.py --phase eval` using cached `.npz` FP32 ONNX logits (`zero` new ONNX inference on cached blocks, `zero` threshold or split changes), correcting `ood_stress_test_unprotected.raw_escalation_count` from `0/597` to `597/597` (`100.0%`).

## 6. H4 Prospective Gold Scope Clarification

- **Clarification:** OSF (`10.17605/OSF.IO/JZDVN`) registers `n >= 50` real LLM grounding outputs for H4. Earlier internal documentation ([`docs/GOLD_LABELING_GUIDELINE.md`](GOLD_LABELING_GUIDELINE.md)) referenced `>= 50 items per rubric` across 3 rubrics (`>= 150` total), and [`docs/PREREG_ADDENDUM.md`](PREREG_ADDENDUM.md) referenced `n >= 200`. Because `s2_hedging_uncertainty` and `s3_context_seeking` remain locked `force_tier2: true` in `medjudge/rubrics/default_rubrics.yaml` and are never routed through Tier 1, H4 Tier 1–to–Tier 2 evaluation targets real LLM grounding (`s2_medhallu_grounding`) outputs only.
