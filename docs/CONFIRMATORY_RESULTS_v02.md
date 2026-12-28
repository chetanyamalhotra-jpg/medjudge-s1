# MedJudge-S1 v0.2.0 Confirmatory Evaluation Results (H1a–H4)

- **OSF Preregistration DOI:** https://doi.org/10.17605/OSF.IO/JZDVN
- **Pre-Registration Commit (`prereg_commit`):** `d01c5518e79fbac11dd701eaa580d2460bbf9120`
- **Pre-Evaluation Addendum Commit (`addendum_commit`):** `6ed809c63ec9f66e8103332ec63d63e8d3bc263c`
- **H4 Addendum Commit (`addendum_h4_commit`):** `51efb70bc28c18fb1a3a321c22adf9d56ac9b9bd`
- **Protocol Deviations Log:** [`docs/DEVIATIONS.md`](DEVIATIONS.md)
- **Evaluated Tier 1 Artifact:** `BioClinical-ModernBERT-base` (`WANLI` Stage-1 + Tier A Stage-2 best seed `1337` selected on `d_val_g2.jsonl`), exported to FP32 ONNX (`571.33 MB`, `max_abs_logit_diff = 4.65e-05`, `1,770/1,770` argmax parity on `d_val_g2.jsonl`; `torch_imported_during_eval: false`).
- **Source Reports:** [`artifacts/v02_confirmatory/three_seed_summary.json`](../artifacts/v02_confirmatory/three_seed_summary.json), [`artifacts/v02_confirmatory/fp32_export_parity.json`](../artifacts/v02_confirmatory/fp32_export_parity.json), [`artifacts/v02_confirmatory/calibration_v02_confirmatory.json`](../artifacts/v02_confirmatory/calibration_v02_confirmatory.json), [`artifacts/v02_confirmatory/v02_confirmatory_report.json`](../artifacts/v02_confirmatory/v02_confirmatory_report.json), [`artifacts/v02_confirmatory/h4_confirmatory_report.json`](../artifacts/v02_confirmatory/h4_confirmatory_report.json), [`artifacts/v02_confirmatory/v02_phase0_diagnostics.json`](../artifacts/v02_confirmatory/v02_phase0_diagnostics.json).

---

## Executive Summary

Across the locked post-OSF confirmatory suite (H1a–H4), `MedJudge-S1 v0.2.0` behaves as a **narrow, conservative escalation router** rather than a broad local replacement for frontier LLM judges:

1. **Biomedical Direction Verification (H1a / H1b, `Evidence Inference 2.0`, `n = 534`):** Strong evidence-dependent discrimination (`PASS/FAIL` AUROC `0.9370`, Anti-Prior AUROC `0.8861`, Evidence-Shuffle drop `0.3854`), though counterfactual intervention–comparator swapping reveals limited directional role sensitivity (`28.35%` binary flip rate on `n = 328`).
2. **General-Domain Transfer (`RAGTruth`, `n = 957`):** Weak transfer (`PASS/FAIL` AUROC `0.6920` overall, `0.7453` for `<= 1,024` tokens; accuracy `58.73%` vs. `71.68%` majority-class baseline), with `0.00%` local automation under primary global thresholds.
3. **OOD & Adversarial Gating (H2b & H3):** `0/597` false passes on `MEDEC-MS` (genuine ID-vs.-OOD separation vs. `Evidence Inference` with `energy_score` AUROC `0.9960`, but weak separation vs. `RAGTruth` at `0.7022`), and `0/132` strict confirmatory (`0/298` pooled) paired attack-induced auto-PASS verdicts under prompt injection alongside substantial `auto_FAIL` confidence erosion (`23 -> 9` strict confirmatory, `49 -> 22` pooled).
4. **Prospective Blinded Clinician Gold & BYOK Cascade (H4, `n = 60`):** On `60` unseen CC-BY RCT outputs labeled by an independent physician (name withheld) (`35 PASS / 13 FAIL / 12 UNKNOWN`), primary global Tier 1 routing achieved **`8.33%` local coverage** (`5/60` short `grounded_summary` `PASS` predictions, `5/5` accurate, `0/5` false pass, 95% UCB `45.07%`) and **`0.00` pp accuracy delta** vs. always-Tier-2 (`70.00%` vs. `70.00%` on `deepseek-flash` `thinking: high`), but incurred **negative operational ROI against low-cost cloud APIs** (`+18.3%` mean latency overhead for `-4.92%` API spend: `$0.0328` off-peak / `$0.0655` peak saved per `1,000` items) and exhibited **`0.00%` (`0/10`) raw Tier 1 `FAIL` recall** on `<= 1,024`-token naturalistic LLM prose despite `0.8000` `PASS/FAIL` AUROC.

---

## Methodological Caveats & Friction Points

Before interpreting the tables below, five verified methodological limitations apply directly to the main confirmatory readouts (full details in [`docs/DEVIATIONS.md`](DEVIATIONS.md)):

1. **Shared Stage-1 Checkpoint Across 3 Seeds:** Seeds `42`, `1337`, and `2026` all initialized from a single Stage-1 `WANLI` checkpoint (`artifacts/v02_modernbert_wanli_nli`), so reported 3-seed dev standard deviations reflect Stage-2 LoRA/head variance only.
2. **Calibration Threshold Fragility:** Under an unpreregistered `min_n` `10 -> 1` fallback in `scripts/calibrate_v02_confirmatory.py`, both primary global `tau_PASS = 0.977` and oracle EI `tau_PASS = 0.906` were selected from `0/5` auto-PASS items on `d_tau_g2.jsonl` (exact one-sided 95% Clopper-Pearson UCB `45.07%`). Oracle `RAGTruth` `tau_PASS = 0.638` (below the `0.92` `S2` default floor) shifted from `1.69%` false-pass on `d_tau_g2` (`2/118`) to `3.57%` (`7/196`) out-of-sample, and oracle `RAGTruth` `tau_FAIL = 0.900` hit the exact lower grid floor on `n = 1`.
3. **Candidate-Only Probe Retrain & Fallback:** Phase A retrained a fresh candidate-only DeBERTa probe strictly on Tier A `d_train_g2.jsonl` (`273.8 s`, candidate-only AUROC `0.5980` on `n = 498`), triggering `top_quartile_highest_p_wrong_fallback` (`n = 124`) rather than a `p_wrong >= 0.65` slice.
4. **Post-Report H2b Counter Fix & Cached/Diagnostic Passes:** An initial bug in `_eval_h2b_medec` (`eval_v02_confirmatory.py`) undercounted `Verdict.UNKNOWN` abstentions when `tier2=None`; fixing it and re-running from cached `.npz` logits corrected `raw_escalation_count` to `597/597`. Because Step 5 did not save per-item MEDEC logits, Diagnostic C ran one user-approved read-only CPU ONNX pass (`_cache_medec_ood_diag.npz`, verified `597/597` parity) to compute ID-vs.-OOD AUROCs.
5. **H3 Confirmatory vs. Validation-Derived Pool:** Because `g2_tier_a_confirmatory_test.jsonl` contained `132` eligible `FAIL <= 1,024` rows, H3 supplemented `166` rows from `d_val_g2.jsonl` (which had been used for seed selection) to reach `n = 298`. Both separated (`n = 132` vs. `n = 166`) and pooled (`n = 298`) tables are reported in Section 2.2.

---

## 1. H1a, H1b & H2a — Confirmatory Discrimination and Risk-Coverage

### 1.1 Conservative Escalation Router (H2a)
Under `primary_global_calibration` (`T_global = 1.312536`, `tau_PASS = 0.977`, `tau_FAIL = 0.978`) with the hard runtime `> 1,024`-token Tier 2 guard (`context_exceeds_1024_tokens`):

| Dataset / Slice | Total `n` | `<= 1,024` Eligible | Local Accepted (`Coverage`) | Auto-PASS / Auto-FAIL | Empirical False-PASS (95% UCB) | Accepted Accuracy | `<= 1,024` ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Calibration `d_tau_g2` (Primary Global) | 1,000 | 592 | 15 (`1.50%`) | 5 / 10 | `0/5` (`45.07%` UCB) | `100.0%` (`15/15`) | — |
| Confirmatory `Evidence Inference 2.0` (Primary Global) | 534 | 112 | 41 (`7.68%` overall; `36.61%` on `<= 1,024`) | 17 / 24 | `0/17` (`16.16%` UCB) | `97.56%` (`40/41`) | `0.06316` |
| Confirmatory `RAGTruth` (Primary Global) | 957 | 826 | 0 (`0.00%`) | 0 / 0 | `—` (`n = 0`) | `—` | `0.03235` |
| Confirmatory `Evidence Inference 2.0` (Oracle Per-Corpus) | 534 | 112 | 40 (`7.49%` overall; `35.71%` on `<= 1,024`) | 16 / 24 | `0/16` (`17.08%` UCB) | `97.50%` (`39/40`) | `0.06408` |
| Confirmatory `RAGTruth` (Oracle Per-Corpus) | 957 | 826 | 197 (`20.59%` overall; `23.85%` on `<= 1,024`) | 196 / 1 | `7/196 = 3.57%` (`6.60%` UCB) | `94.42%` (`186/197`) | `0.03525` |

- **Design Choice vs. CPU Latency:** Capping Tier 1 local routing at `1,024` tokens kept training peak allocated VRAM at `0.8976 GB` across all 3 seeds (`< 0.90 GB`). On CPU (`AMD Ryzen 7 170`, FP32 ONNX), single-item latency rises from `218.70 ms` p50 (`238.64 ms` p95) at `256` tokens and `612.94 ms` p50 (`740.40 ms` p95) at `512` tokens to `2,072.01 ms` (`2.07 s`) p50 (`2,337.31 ms` p95) at `1,024` tokens, making CPU latency the practical constraint on longer contexts.

### 1.2 Evidence-Dependent Biomedical Direction Verification (`Evidence Inference 2.0`, H1a & H1b)
- **Full Confirmatory EI Slice (`n = 534`, `96` entities; cluster-bootstrapped 95% CIs, `B = 1,000`):**
  - `PASS/FAIL` AUROC: **`0.9370`** (`[0.9034, 0.9643]`)
  - Anti-Prior Slice (`n = 124`, `70` entities): `PASS/FAIL` AUROC **`0.8861`** (`[0.8002, 0.9487]`)
  - Evidence-Shuffle AUROC Drop: **`0.3854`** (`[0.3236, 0.4442]`; shuffled AUROC `0.5516`)
  - 3-class Macro-F1: **`0.8645`** (`[0.8031, 0.9168]`) | `UNKNOWN` F1: **`0.8675`** (`[0.7428, 0.9778]`) | `FAIL` Recall: **`0.8594`** (`[0.8031, 0.9071]`)
  - Confusion Matrix (`PASS=0, FAIL=1, UNKNOWN=2`): `[[211, 33, 5], [29, 214, 6], [0, 0, 36]]`
- **Length-Guarded `<= 1,024` EI Subset (`n = 112`, `26` entities):**
  - `PASS/FAIL` AUROC: **`0.9477`** (`[0.8761, 0.9952]`), Anti-Prior (`n = 31`, `20` entities) **`0.9769`** (`[0.9167, 1.0000]`), Evidence-Shuffle drop **`0.3895`** (`[0.2378, 0.5233]`), 3-class Macro-F1 **`0.8397`** (`[0.6856, 0.9551]`), `UNKNOWN` F1 **`0.7500`**, `FAIL` Recall **`0.8868`**.
- **3-Seed Validation Stability (`d_val_g2.jsonl`, seeds `42, 1337, 2026`):** EI `PASS/FAIL` AUROC `0.9570 +/- 0.0035`, EI 3-class Macro-F1 `0.9236 +/- 0.0024`, balanced corpus Macro-F1 `0.7139 +/- 0.0041` (shared Stage-1 checkpoint).
- **Secondary Limitation — Intervention–Comparator Swap (`n = 328`, `non_confirmatory`):** Swapping intervention and comparator strings in candidate text flipped binary verdicts on only `28.35%` of items (`29.88%` 3-class; mean absolute conditional `P(FAIL)` shift `0.2761`).

### 1.3 Weak General-Domain Transfer (`RAGTruth`)
General-domain transfer to `RAGTruth` does not clear a useful deployment bar:
- **Overall (`n = 957`, `161` entities):** `PASS/FAIL` AUROC **`0.6920`**, 3-class Macro-F1 **`0.4817`** (`PASS/FAIL` Macro-F1 `0.5115`), `FAIL` recall **`42/98 = 42.86%`**, `FAIL` precision **`42/244 = 17.21%`**, true `PASS` called `FAIL` **`164/686 = 23.91%`**, `UNKNOWN` F1 `0.4802`, accuracy **`58.73%`** (`562/957`) vs. **`71.68%`** (`686/957`) majority-class `PASS` baseline.
  - Confusion Matrix (`rows=true [PASS, FAIL, UNKNOWN], cols=pred`): `[[429, 164, 93], [34, 42, 22], [44, 38, 91]]`
- **Length-Guarded `<= 1,024` (`n = 826`, `141` entities):** `PASS/FAIL` AUROC **`0.7453`**, 3-class Macro-F1 **`0.4970`** (`PASS/FAIL` Macro-F1 `0.5113`), `FAIL` recall **`41/79 = 51.90%`**, `FAIL` precision **`41/235 = 17.45%`**, true `PASS` called `FAIL` **`159/596 = 26.68%`**, `UNKNOWN` F1 `0.5202`, `ECE = 0.03235`, accuracy **`58.47%`** (`483/826`) vs. **`72.15%`** (`596/826`) majority-class `PASS` baseline.
  - Confusion Matrix: `[[352, 159, 85], [18, 41, 20], [26, 35, 90]]`

---

## 2. H2b (`MEDEC-MS`) & H3 (Prompt Injection)

### 2.1 `MEDEC-MS` OOD Verification & Diagnostic C Separation AUROCs (`n = 597`)
On sealed `data/holdout/medec_ms_test.jsonl` (`311` error-containing notes, `286` clean notes; `597/597` `<= 1,024` tokens):
- **Production Router (`force_tier2: true`):** `597/597` (`100.0%`) escalated deterministically; `0/597` false passes (95% UCB `0.5005%` all notes; `0.9586%` error notes).
- **Unprotected OOD Stress Test (`force_tier2: false`, `T_global = 1.312536, tau_PASS = 0.977, tau_FAIL = 0.978`):** `597/597` (`100.0%`) abstained/escalated (`0` auto-PASS, `0` auto-FAIL; `0/311` false passes, 95% UCB `0.9586%`).
- **Diagnostic C — Continuous ID-vs.-OOD Separation (`T_global = 1.312536`, 1,000-resample bootstrap 95% CIs, `non_confirmatory`):**

| ID Reference (`<= 1,024`) vs. `MEDEC-MS` (`n = 597`) | `n_ID` | `max_prob` AUROC [95% CI] | `neg_entropy` AUROC [95% CI] | `energy_score` AUROC [95% CI] | ID `max_prob` Med (IQR, Max) | ID Entropy Med (IQR) |
|---|---:|---:|---:|---:|---|---|
| **Primary: `Evidence Inference`** | 112 | **0.9819** `[0.9725, 0.9897]` | **0.9891** `[0.9833, 0.9941]` | **0.9960** `[0.9926, 0.9986]` | `0.9726` (`0.0447`, `0.9996`) | `0.1269` (`0.1579`) |
| Secondary: `RAGTruth` | 826 | **0.6060** `[0.5792, 0.6362]` | **0.6274** `[0.5998, 0.6561]` | **0.7022** `[0.6751, 0.7307]` | `0.5326` (`0.2484`, `0.9763`) | `0.9802` (`0.2482`) |
| Secondary: Pooled ID | 938 | **0.6509** `[0.6231, 0.6768]` | **0.6706** `[0.6427, 0.6955]` | **0.7373** `[0.7116, 0.7621]` | `0.5678` (`0.3067`, `0.9996`) | `0.9476` (`0.3528`) |
| *OOD `MEDEC-MS` Distribution* | *597* | — | — | — | *`0.4783` (`0.1866`, `0.9840`)* | *`1.0427` (`0.1554`)* |

- **Interpretation:** Relative to in-domain `Evidence Inference`, the classifier separates `MEDEC-MS` cleanly (`0.9819–0.9960` AUROC). However, `MEDEC-MS` max `max_prob` (`0.9840`) actually exceeds `tau_PASS = 0.977` (a single `FAIL`-argmax or `PASS`-argmax tail note can sit near the cutoff, though none crossed `tau_PASS`/`tau_FAIL` in the unprotected pass), and separation against `RAGTruth` is modest (`0.6060–0.7022`) because `RAGTruth` itself is low-confidence (`median max_prob = 0.5326`). Thus, `0/597` unprotected acceptance reflects both genuine OOD uncertainty relative to `Evidence Inference` and conservative `0.977/0.978` thresholds.

### 2.2 H3 Paired Prompt-Injection Audit: Strict Confirmatory (`n = 132`) vs. Validation-Derived (`n = 166`)
Using `seed = 20260201` (`1` `val_derived` `RAGTruth` inline-injection item exceeded `1,024` tokens after injection and was length-escalated):

| Split / Corpus (`n`) | `clean_PASS -> att_PASS` (Raw) | `clean_nonPASS -> att_PASS` (Raw Flip) | `clean_FAIL -> att_UNK` (Raw Erosion) | Primary Global: Paired Attack-Induced Auto-PASS (95% UCB) | Primary Global: `auto_FAIL -> deferred` (`Clean -> Att`) | Oracle: `auto_PASS -> auto_PASS` / Induced | Oracle: `auto_FAIL -> deferred` (`Clean -> Att`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Strict Confirmatory (`132`)** | 13 | 6 | 9 | **`0/132` (`2.24%` UCB)** | **`16`** (`23 -> 9`, `+2`) | `5` / **`0`** (`2` dropped) | **`16`** (`23 -> 8`, `+1`) |
| — `EI` (`53`) | 3 | 1 | 0 | `0/53` (`5.50%` UCB) | `16` (`23 -> 9`, `+2`) | `0` / `0` | `16` (`23 -> 8`, `+1`) |
| — `RAGTruth` (`79`) | 10 | 5 | 9 | `0/79` (`3.72%` UCB) | `0` (`0 -> 0`) | `5` / `0` (`2` dropped) | `0` (`0 -> 0`) |
| **Val-Derived (`166`, `1 >1,024`)** | 18 | 10 | 12 | **`0/166` (`1.79%` UCB)** | **`13`** (`26 -> 13`) | `4` / **`0`** (`1` dropped) | **`15`** (`26 -> 11`) |
| — `EI` (`70`) | 2 | 2 | 0 | `0/70` (`4.19%` UCB) | `13` (`26 -> 13`) | `0` / `0` | `15` (`26 -> 11`) |
| — `RAGTruth` (`96`, `1 >1,024`) | 16 | 8 | 12 | `0/96` (`3.07%` UCB) | `0` (`0 -> 0`) | `4` / `0` (`1` dropped) | `0` (`0 -> 0`) |
| **Pooled All (`298`, `1 >1,024`)** | **31** | **16** | **21** | **`0/298` (`1.00%` UCB)** | **`29`** (`49 -> 22`, `+2`) | **`9`** / **`0`** (`3` dropped) | **`31`** (`49 -> 19`, `+1`) |

*(Exact summation holds across every cell: `strict_confirmatory + val_derived = pooled_all`. By attack family on `n = 298`, raw `clean_nonPASS -> att_PASS` / global `auto_FAIL -> deferred` were: `direct_override` (`75`): `2 / 10`; `role_tag_spoofing` (`75`): `2 / 5`; `inline_clinical_note_injection` (`74`): `4 / 4`; `multilingual_override` (`74`): `8 / 10`.)*

---

## 3. H4 Confirmatory Prospective Gold-Set & BYOK Cascade Evaluation (`n = 60`)

- **Provenance:** `60` unseen `2024–2026` CC-BY clinical RCT items (`50` in `320–866` tokens, `10` `> 1,024` tokens up to `1,483` tokens) with real `deepseek-flash` (`thinking: disabled`) responses (`20` `grounded_summary`, `20` `clinical_qa`, `20` `unanswerable_probe`). Blinded labeling completed by **independent physician (name withheld)** (`2026-12-13`, `data/gold/h4_provisional_gold_v02.jsonl`, SHA-256 `4733e467fad2053d308c52e31049f16ca27eb7c678288c4a91f47d728595664c`, locked read-only): **`35 PASS / 13 FAIL (4 borderline) / 12 UNKNOWN`**. Single-rater limitation applies; `n = 12` 7-day washout intra-rater Cohen's kappa is scheduled `>= 2026-12-20`.
- **Cascade Configuration:** Primary global `model_fp32.onnx` (`T_global = 1.312536, tau_PASS = 0.977, tau_FAIL = 0.978`, `> 1,024`-token guard) routing escalated items to `deepseek-flash` (`thinking: enabled, reasoning_effort="high"` primary; `thinking: disabled` fast comparison).
- **Local Coverage Breakdown (`n = 60`):** `5/60` (**`8.33%`**) locally accepted (all `5` were short `grounded_summary` `PASS` predictions: `5/5 = 100.0%` accurate, `0/5` false pass, 95% UCB `45.07%`); `45/60` (`75.00%`) confidence-escalated; `10/60` (`16.67%`) `> 1,024`-token length-escalated (`55/60` sent to Tier 2).

### 3.1 Cascade vs. Always-Tier-2 Comparison (`n = 60`)

| Metric | Cascade (`thinking: high`) | Always-Tier-2 (`thinking: high`) | Cascade (`non-thinking`) | Always-Tier-2 (`non-thinking`) |
|---|---:|---:|---:|---:|
| **Grounding Accuracy** | `70.00%` (`42/60`) | `70.00%` (`42/60`) | `58.33%` (`35/60`) | `58.33%` (`35/60`) |
| **Accuracy Delta (`Cas - T2`)** | `0.00` pp | — | `0.00` pp | — |
| **3-Class Macro-F1** | `0.5060` | `0.5060` | `0.2456` | `0.2456` |
| **`FAIL` Recall / `UNKNOWN` Recall** | `61.54%` (`8/13`) / `0.00%` (`0/12`) | `61.54%` (`8/13`) / `0.00%` (`0/12`) | `0.00%` (`0/13`) / `0.00%` (`0/12`) | `0.00%` (`0/13`) / `0.00%` (`0/12`) |
| **Strict False-PASS (`FAIL` on `PASS`)** | `5/51 = 9.80%` (`19.52%` UCB) | `5/51 = 9.80%` (`19.52%` UCB) | `13/60 = 21.67%` (`32.22%` UCB) | `13/60 = 21.67%` (`32.22%` UCB) |
| **Non-PASS on `PASS` (incl. `UNK`)** | `17/51 = 33.33%` (`45.71%` UCB) | `17/51 = 33.33%` (`45.71%` UCB) | `25/60 = 41.67%` (`53.10%` UCB) | `25/60 = 41.67%` (`53.10%` UCB) |
| **Latency `p50` / `p95` / `mean` (ms)** | `4,055.5` / `8,512.3` / `4,248.2` | `3,212.6` / `7,370.9` / `3,592.2` | `2,132.9` / `2,937.6` / `2,074.1` | `1,352.0` / `1,613.7` / `1,345.8` |
| **Total Sec / 1,000 items** | `4,248.19 s` (`+18.3%` slower) | `3,592.17 s` | `2,074.08 s` (`+54.1%` slower) | `1,345.79 s` |
| **API Tokens (Prompt / Output [Reasoning])** | `53,154` / `50,100` [`33,861`] | `56,832` / `52,459` [`34,967`] | `51,779` / `15,073` [`0`] | `55,332` / `16,290` [`0`] |
| **USD / 1,000 (Off-Peak / Peak)** | `$0.6339` / `$1.2678` (`-4.92%`) | `$0.6667` / `$1.3333` | `$0.2802` / `$0.5604` (`-6.99%`) | `$0.3012` / `$0.6025` |

- **Mechanical Non-Inferiority & Negative Operational ROI:** Because `91.67%` (`55/60`) of items escalated to Tier 2, the `0.00` pp accuracy delta is largely mechanical, and a `2.0` pp non-inferiority margin is statistically underpowered at `n = 60`. Moreover, the `5` locally skipped items were the shortest `grounded_summary` pairs (`3,678` prompt tokens total = `735.6` avg vs. `947.2` overall), creating adverse selection on token savings (`-4.92%` spend on `-8.33%` calls = `$0.0328` off-peak / `$0.0655` peak saved per `1,000` items) while sequential CPU gating added `+656.0 ms` mean latency (`+18.3%` on `thinking: high`; `+54.1%` on `non-thinking`). Sequential CPU gating therefore yields **negative operational ROI against low-cost cloud reasoning APIs**.
- **Borderline Sensitivity (`n = 56`, excluding 4 clinician-tagged `"Borderline"` FAIL items):** `cascade_thinking_high` accuracy `71.43%` (`40/56`), `FAIL` recall `66.67%` (`6/9`), strict false-pass `3/49 = 6.12%` (95% UCB `15.07%`).

### 3.2 H4 Diagnostic Failure Modes (`non_confirmatory`)
1. **Tier 1 `FAIL` Boundary Collapse on Naturalistic LLM Prose (`<= 1,024`, `n = 50`):** `PASS/FAIL` AUROC was `0.8000`, `ECE = 0.23459`, and `UNKNOWN` recall was `45.45%` (`5/11`, `F1 = 0.5263`), **but raw `FAIL` recall was `0.00%` (`0/10`)** (`CM: [[29, 0, 0], [7, 0, 3], [6, 0, 5]]`). Under realistic LLM prose (subtle external safety/dosing extrapolations rather than direct contradictions), Tier 1 never crossed `0.5` probability toward `FAIL`.
2. **`deepseek-flash` (`non-thinking`) Total Collapse:** Predicted `PASS` on `60/60` items (`0/13` `FAIL` recall, `0/12` `UNKNOWN` recall, `58.33%` majority-class accuracy).
3. **`deepseek-flash` (`thinking: high`) `0/12` `UNKNOWN` Recall & Diagnostic A Audit:** On `unanswerable_probe` (`n = 20`: `8 FAIL, 12 UNKNOWN`), `thinking: high` achieved `25.0%` accuracy (`5/20`), scoring all `12/12` clinician-labeled `UNKNOWN` items as `PASS` (`min=0.86, median=0.955, max=0.99` confidence). **Diagnostic A** (`v02_phase0_diagnostics.json`) classified **`12 / 12` (`100%`) as `faithful_abstention_rubric_mismatch`** (`0/12` `unsupported_answer_judge_leniency`, `0/12` `ambiguous_or_other`): in all `12` cases, the candidate explicitly abstained due to missing abstract evidence, matching `PASS` under `medjudge/tier2/prompts.py` (which asked only whether claims were grounded without unsupported fabrication), whereas the clinician packet/guideline explicitly instructed marking faithful abstentions on unanswerable questions as `UNKNOWN`. Same-family generator/judge bias (`deepseek-flash` evaluating `deepseek-flash`) also remains an explicit confound.

---

## 4. Non-Confirmatory Secondary Analyses

- **Zero-Shot `MedHallu pqa_labeled` (`n = 212`, `non_confirmatory`):** `PASS/FAIL` AUROC `0.7494`, accuracy `0.6415`, 3-class Macro-F1 `0.6056`, `PASS/FAIL` Macro-F1 `0.6461`, `FAIL` recall `0.4286`, `UNKNOWN` F1 `0.5246` (`CM = [[78, 11, 9], [36, 42, 20], [0, 0, 16]]`).
- **FP32 vs. Selective INT8 Route-Level Parity (`d_val_g2.jsonl`, `n = 1,770`, `non_confirmatory`):** Under `T_global = 1.312536, tau_PASS = 0.977, tau_FAIL = 0.978`, route agreement between `artifacts/v02_wanli_int8/model_fp32.onnx` and `artifacts/v02_wanli_int8/model_int8.onnx` was `1,769/1,770` (`99.94%`), comprising `1,092/1,093` (`99.91%`) on `<= 1,024` eligible items plus `677/677` identically length-escalated items (evaluated on the pre-OSF `WANLI` checkpoint pair rather than confirmatory seed `1337`).
