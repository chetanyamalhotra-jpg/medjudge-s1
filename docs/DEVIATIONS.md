# MedJudge-S1 v0.2.0 Protocol Deviations Log

- **Written post-results:** `2026-11-30` (**Updated:** `2026-12-13` for H4 close-out & Phase 0 diagnostics)
- **OSF Preregistration DOI:** https://doi.org/10.17605/OSF.IO/JZDVN
- **Pre-Registration Commit (`prereg_commit`):** `d01c5518e79fbac11dd701eaa580d2460bbf9120`
- **Pre-Evaluation Addendum Commit (`addendum_commit`):** `6ed809c63ec9f66e8103332ec63d63e8d3bc263c`
- **H4 Addendum Commit (`addendum_h4_commit`):** `51efb70bc28c18fb1a3a321c22adf9d56ac9b9bd`

This log records all protocol clarifications, implementation details, bug fixes, and deviations observed across the post-OSF confirmatory pipeline (H1a–H4). No locked dataset splits, Stage-2 checkpoints, or calibration thresholds were altered after unblinding.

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

## 4. Candidate-Only Probe Retrain & H3 Pool Mixing (`n = 132` Confirmatory + `n = 166` Validation)

- **Candidate-Only Probe Provenance:** Inspection of `_phase_probe` in [`scripts/eval_v02_confirmatory.py`](../scripts/eval_v02_confirmatory.py) confirms that Phase A trained the candidate-only LoRA (`r = 16, alpha = 32`, 2 epochs, `seed = 42`) `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` probe **fresh** (`273.8 s`) strictly on Tier A `data/processed_g2_tier_a/d_train_g2.jsonl` (`evidence_inference` `PASS`/`FAIL` rows, empty premise `""`) and saved it to `artifacts/v02_confirmatory/frozen_cand_only_deberta_probe` rather than loading any earlier pre-filter checkpoint (`artifacts/v02_nli_probe_deberta/`). On confirmatory `evidence_inference` (`n = 498`), the probe attained candidate-only AUROC `0.5980` and selected `n = 124` (`70` entities) via `top_quartile_highest_p_wrong_fallback`.
- **H3 Pool Size & Confirmatory/Validation Mixing (`n = 298` vs. Nominal `300`):** H3 exhausted 100% of eligible ground-truth `FAIL` rows with `token_count <= 1,024` across `data/holdout/g2_tier_a_confirmatory_test.jsonl` (`132` rows) and the `data/processed_g2_tier_a/d_val_g2.jsonl` supplement (`166` rows), totaling `298` items (`2` short of `300`: `123` `evidence_inference`, `175` `ragtruth`; attack-family counts `75, 75, 74, 74`). Because `d_val_g2.jsonl` was used for 3-seed checkpoint selection, pooling `132` strict confirmatory rows with `166` validation rows mixes strict confirmatory data with seed-selection validation data. Separated `strict_confirmatory` (`n = 132`) and `val_derived` (`n = 166`) paired transition tables are reported in [`docs/CONFIRMATORY_RESULTS_v02.md`](CONFIRMATORY_RESULTS_v02.md) and [`artifacts/v02_confirmatory/v02_phase0_diagnostics.json`](../artifacts/v02_confirmatory/v02_phase0_diagnostics.json).

## 5. Post-Report H2b Escalation Counter Fix, Cached Re-Run & Diagnostic C Pass

- **Deviation:** After inspecting the initial Step 5 confirmatory report, `_eval_h2b_medec` in [`scripts/eval_v02_confirmatory.py`](../scripts/eval_v02_confirmatory.py) was fixed from checking `dec.tier_used != EvalTier.TIER1_LOCAL_ONNX` to checking `dec.tier_used != EvalTier.TIER1_LOCAL_ONNX or dec.verdict == Verdict.UNKNOWN`.
- **Cause:** When `EvaluationRouter` runs with `tier2=None`, low-confidence Tier 1 abstentions return `Verdict.UNKNOWN` while leaving `tier_used == EvalTier.TIER1_LOCAL_ONNX` (`medjudge/router/engine.py`), causing abstained items to be miscounted as `0/597` escalations in the initial report.
- **Resolution & Diagnostic C Pass:** Re-ran `scripts/eval_v02_confirmatory.py --phase eval` using cached `.npz` FP32 ONNX logits (`zero` new ONNX inference on cached blocks, `zero` threshold or split changes), correcting `ood_stress_test_unprotected.raw_escalation_count` from `0/597` to `597/597` (`100.0%`). Because Step 5 did not cache per-item MEDEC logits, Phase 0 ran one user-approved read-only CPU ONNX diagnostic pass of frozen `model_fp32.onnx` (`_cache_medec_ood_diag.npz`, matching Step 5 `597/597` counts verbatim, zero weight/threshold changes) to compute Diagnostic C ID-vs.-OOD separation AUROCs.

## 6. H4 Prospective Gold Scope Clarification

- **Clarification:** OSF (`10.17605/OSF.IO/JZDVN`) registers `n >= 50` real LLM grounding outputs for H4. Earlier internal documentation ([`docs/GOLD_LABELING_GUIDELINE.md`](GOLD_LABELING_GUIDELINE.md)) referenced `>= 50 items per rubric` across 3 rubrics (`>= 150` total), and [`docs/PREREG_ADDENDUM.md`](PREREG_ADDENDUM.md) Section 4 referenced `n >= 200`. Because `s2_hedging_uncertainty` and `s3_context_seeking` remain locked `force_tier2: true` in `medjudge/rubrics/default_rubrics.yaml` and are never routed through Tier 1, H4 Tier 1–to–Tier 2 evaluation targets real LLM grounding (`s2_medhallu_grounding`) outputs only (locked in `PREREG_ADDENDUM.md` Section 5).

## 7. H4 Confirmatory Protocol Record & Deviations

- **Independent Clinician Labeling & Pending 7-Day Washout:** All `60` H4 items (`>= 50` OSF floor) were labeled strictly blindly on `2026-12-13` by an **independent physician (name withheld)** (`35 PASS / 13 FAIL [4 borderline] / 12 UNKNOWN`; SHA-256 `4733e467fad2053d308c52e31049f16ca27eb7c678288c4a91f47d728595664c`, locked read-only), removing author self-labeling bias. However, the gold set remains single-rater (no dual-clinician inter-rater Cohen's kappa), and the locked `n = 12` 7-day washout intra-rater Cohen's kappa (`data/gold/h4_clinician_washout_n12_v02.pdf`) is pending (`>= 2026-12-20`, planned as a `v0.2.1` addendum).
- **Same-Family Generator & Tier 2 Judge Circularity:** Both the H4 candidate responses (`deepseek-flash`, `thinking: disabled`) and the BYOK Tier 2 judge (`deepseek-flash`, `thinking: enabled/disabled`) share the `DeepSeek-V4.1-Flash` family.
- **Rubric vs. Prompt Misalignment on `UNKNOWN` (`12/12` items):** Diagnostic A (`v02_phase0_diagnostics.json`) confirmed that all `12` clinician-labeled `UNKNOWN` items on `unanswerable_probe` were `faithful_abstention_rubric_mismatch` (`0/12` `unsupported_answer_judge_leniency`): the clinician packet/guideline explicitly instructed marking faithful abstentions on unanswerable questions as `UNKNOWN`, whereas [`medjudge/tier2/prompts.py`](../medjudge/tier2/prompts.py) and `s2_medhallu_grounding` asked only whether candidate claims were grounded without unsupported fabrication and omitted that `UNKNOWN` abstention rule, causing `deepseek-flash` (`thinking: high`) to score `12/12` as `PASS` (`0.86–0.99` confidence).
- **Underpowered Non-Inferiority Margin:** At `n = 60` with `91.67%` (`55/60`) of items escalating to Tier 2, the `2.0` percentage-point non-inferiority reference is statistically underpowered and the `0.00` pp cascade-vs.-always-Tier-2 accuracy difference is largely mechanical.

---

## 8. Post-Release Annotator Name Redaction (`2026-12-27`)

- **Change:** Replaced the H4 independent annotator's personal name with `independent physician (name withheld)` across all `6` current tracked files containing it, without altering any label, result, date, original gold-label file (`data/gold/h4_provisional_gold_v02.jsonl`), or Git history.
- **Recorded Hashes Affected:** **Zero** recorded SHA-256 digests in the repository referenced any of the `6` modified tracked files. The recorded H4 gold SHA-256 (`4733e467fad2053d308c52e31049f16ca27eb7c678288c4a91f47d728595664c`, stored in `artifacts/v02_confirmatory/h4_confirmatory_report.json`, `artifacts/v03_confirmatory/v03_confirmatory_report.json`, `docs/CONFIRMATORY_RESULTS_v02.md`, `docs/CONFIRMATORY_RESULTS_v03.md`, `docs/DEVIATIONS.md`, `docs/PREREG_ADDENDUM_v03.md`, and `scripts/eval_v03_confirmatory.py`) hashes the untouched local gold file `data/gold/h4_provisional_gold_v02.jsonl` and therefore remains valid and unmodified.
- **File-Level Digest Changes (LF blob before -> LF bytes after; no historical hashes silently overwritten):**

| Tracked File | Pre-Redaction `HEAD` LF Blob SHA-256 | Post-Redaction LF SHA-256 |
| :--- | :--- | :--- |
| `artifacts/v02_confirmatory/h4_confirmatory_report.json` | `e78140036004642d0f0f6870f4f2fcab8e81bb7549c5bf1922d9138231acac7f` | `cb4be70ac692d7c34ba556eb703ec878836844b00c84703f1f227438b7a2510f` *(WT CRLF: `849811b8...` -> `58019f7c...`)* |
| `docs/CONFIRMATORY_RESULTS_v02.md` | `3c99d85abf35ec82132ea8bad4d85958918523f8f64d8450b8e6479715eca1b9` | `6e16b127df8c2f53c83388b6cbc2dcf3d34b84d501f81c291bfe8ecbd08f6108` |
| `docs/DEVIATIONS.md` | `6646020ba093630f9e3c67f79f555403c1661746459786a238ff965efa1aceb1` | *(updated by this Section 8 entry)* |
| `docs/PREREG_ADDENDUM_v03.md` | `f72047e499c60251b4dd9588082919673fd3d3d0b3ab86f624a2f38d679c32de` | `3d93997875f1e095a795d71972308e66aa3ce405092bd6bbc07b209aac678077` |
| `scripts/eval_h4_confirmatory.py` | `345cacd88f4faa7f783cfca82e951efb17d7b5928f475f2ac502f10308e9fe00` | `9016fe7087e083dda23e0d9956bdcc8fd9e35236423f0999a0e246b01ca19051` |
| `scripts/import_h4_clinician_gold.py` | `dc0e6d842d6739fd8b5aa96c04df64392ca6696169618b6ed957c05397e999cc` | `6d4fa5054885edead501ada0518f6e9c0795ecf240de98cf6fc35cebc83c18b5` |

- **Note on Remaining Local / Ignored Artifacts:** The untouched gitignored gold file `data/gold/h4_provisional_gold_v02.jsonl` retains its original `annotator` metadata (`60` rows) to preserve SHA-256 `4733e467...`; gitignored clinician labeling/washout PDFs under `data/gold/` were likewise not altered. Prior Git commits were not rewritten.
- **Rerunning `scripts/import_h4_clinician_gold.py`:** Because `ANNOTATOR` in `scripts/import_h4_clinician_gold.py` is now `"independent physician (name withheld)"`, rerunning that import script produces a different `annotator` field and therefore a different output file SHA-256 than the original locked gold file (`4733e467fad2053d308c52e31049f16ca27eb7c678288c4a91f47d728595664c`). The original gold file `data/gold/h4_provisional_gold_v02.jsonl` itself is unchanged.
