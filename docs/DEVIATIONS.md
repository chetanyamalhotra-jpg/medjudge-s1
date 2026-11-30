# MedJudge-S1 v0.2.0 Protocol Deviations Log

- **OSF Preregistration DOI:** https://doi.org/10.17605/OSF.IO/JZDVN
- **Pre-Registration Commit (`prereg_commit`):** `d01c5518e79fbac11dd701eaa580d2460bbf9120`
- **Pre-Evaluation Addendum Commit (`addendum_commit`):** `6ed809c63ec9f66e8103332ec63d63e8d3bc263c`

This log records all protocol clarifications, bug fixes, and minor deviations observed across the post-OSF confirmatory execution pipeline. No locked dataset splits, training runs, or calibration thresholds were altered after unblinding.

---

## 1. Post-Report H2b Escalation Counter Fix (`scripts/eval_v02_confirmatory.py`)

- **Deviation:** After inspecting the initial Step 5 confirmatory report, the unprotected `MEDEC-MS` OOD stress-test escalation counter (`_eval_h2b_medec`) was corrected from checking `dec.tier_used != EvalTier.TIER1_LOCAL_ONNX` to checking `dec.tier_used != EvalTier.TIER1_LOCAL_ONNX or dec.verdict == Verdict.UNKNOWN`.
- **Cause:** When `EvaluationRouter` is instantiated with `tier2=None`, low-confidence Tier 1 abstentions return `Verdict.UNKNOWN` while leaving `tier_used == EvalTier.TIER1_LOCAL_ONNX` (`medjudge/router/engine.py`), causing all `597` abstentions to be undercounted as `raw_escalation_count: 0`.
- **Resolution & Reproducibility:** Re-ran `scripts/eval_v02_confirmatory.py --phase eval` strictly using cached `.npz` FP32 ONNX logits (`zero` new ONNX inference on cached blocks, `zero` threshold or split changes), updating `h2b_medec_ood.ood_stress_test_unprotected.raw_escalation_count` from `0/597` to `597/597` (`100.0%`).

## 2. Pre-Evaluation Protocol Addendum (`docs/PREREG_ADDENDUM.md`)

- **Deviation:** Added [`docs/PREREG_ADDENDUM.md`](PREREG_ADDENDUM.md) at commit `6ed809c63ec9f66e8103332ec63d63e8d3bc263c` after completing calibration (`calibration_v02_confirmatory.json`) and strictly prior to any evaluation on sealed confirmatory holdouts (`data/holdout/g2_tier_a_confirmatory_test.jsonl`, `data/holdout/medec_ms_test.jsonl`).
- **Scope Locked Prior to Unblinding:**
  1. Designated `primary_global_calibration` (`T_global = 1.312536`, `tau_PASS = 0.977`, `tau_FAIL = 0.978`) as the primary domain-agnostic deployment configuration, with `oracle_per_corpus_calibration` reported explicitly as a domain-known upper bound.
  2. Added the dual `MEDEC-MS` unprotected OOD stress test (`force_tier2 = False`) alongside the production `force_tier2 = True` check.
  3. Locked the H3 prompt-injection attack templates, insertion placement rules, and sampling seed (`20260201`).

## 3. H3 Held-Out Injection Pool Size (`n = 298` vs. Nominal `300`)

- **Deviation:** H3 evaluated `n = 298` adversarial items instead of the nominal `300` target (`2` items short).
- **Cause:** Exhausted 100% of eligible ground-truth `FAIL` items with `token_count <= 1,024` across `data/holdout/g2_tier_a_confirmatory_test.jsonl` (`132` rows) and the `d_val_g2.jsonl` supplement (`166` rows), yielding `123` `evidence_inference` and `175` `ragtruth` items (attack-family counts: `75`, `75`, `74`, `74`).

## 4. Shared Stage-1 Checkpoint Across 3 Stage-2 Seeds

- **Deviation:** All three confirmatory Stage-2 seeds (`42`, `1337`, `2026`) were initialized from a single Stage-1 `WANLI` (`CC-BY-4.0`) pretrained checkpoint (`artifacts/v02_modernbert_wanli_nli`).
- **Implication:** The reported 3-seed validation standard deviation (`0.7139 +/- 0.0041` balanced corpus 3-class Macro-F1 across `d_val_g2.jsonl`) reflects Stage-2 LoRA/head variance and data-order variance only, not Stage-1 pretraining variance.

## 5. Calibration Threshold Search Grid & Boundary Findings (`scripts/calibrate_v02_confirmatory.py`)

- **Deviation:** `_select_asymmetric_thresholds` in [`scripts/calibrate_v02_confirmatory.py`](../scripts/calibrate_v02_confirmatory.py) scanned `tau_PASS` over `[0.500, 0.995]` (step `0.001`, 496 grid points; `min_n = 10` then fallback `min_n = 1`) and `tau_FAIL` over `[0.900, 0.995]` (step `0.001`, 96 grid points, `fail_floor = 0.900`), differing from the coarser `np.linspace(floor, 0.995, 40)` helper and S2 runtime default floor `0.92` in `medjudge/schemas/models.py` and `medjudge/tier1/calibration.py`.
- **Audited Threshold Status (`d_tau_g2.jsonl`):**
  - No selected threshold fell outside the implemented search grids (`[0.500, 0.995]` for `tau_PASS`; `[0.900, 0.995]` for `tau_FAIL`).
  - `primary_global_calibration`: `tau_PASS = 0.977` (interior to `[0.500, 0.995]`; triggered `small_n_auto_pass_lt_10` fallback with `n_auto_pass = 5`, `0` false pass) and `tau_FAIL = 0.978` (interior to `[0.900, 0.995]`; `n_auto_fail = 10`, `0` false fail).
  - `oracle_per_corpus_calibration` (`evidence_inference`): `tau_PASS = 0.906` (interior to `[0.500, 0.995]`, below S2 default `0.92`; triggered `small_n_auto_pass_lt_10` fallback with `n_auto_pass = 5`, `0` false pass) and `tau_FAIL = 0.908` (interior to `[0.900, 0.995]`; `n_auto_fail = 10`, `0` false fail).
  - `oracle_per_corpus_calibration` (`ragtruth`): `tau_PASS = 0.638` (interior to `[0.500, 0.995]`, substantially below S2 default `0.92`; `n_auto_pass = 118`, `2` false passes = `1.69%`) and `tau_FAIL = 0.900` (**at the exact lower grid boundary `fail_floor = 0.900`**, with `n_auto_fail = 1`, `0` false fail, `fail_fallback_triggered = false`).

## 6. H4 Prospective Gold Scope Clarification

- **Deviation / Clarification:** The OSF preregistration specifies `n >= 50` blinded grounding outputs for H4. Earlier internal documentation ([`docs/GOLD_LABELING_GUIDELINE.md`](GOLD_LABELING_GUIDELINE.md)) listed `>= 50 items per rubric` across 3 rubrics (`>= 150` total), and [`docs/PREREG_ADDENDUM.md`](PREREG_ADDENDUM.md) referenced `n >= 200`.
- **Resolution:** Because `s2_hedging_uncertainty` and `s3_context_seeking` are locked `force_tier2: true` in `medjudge/rubrics/default_rubrics.yaml` and never routed through Tier 1, confirmatory H4 Tier 1–to–Tier 2 routing evaluation targets literature/context grounding (`s2_medhallu_grounding`) only.
