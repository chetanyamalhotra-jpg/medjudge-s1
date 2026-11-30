# MedJudge-S1 v0.2.0 Confirmatory Evaluation Results

- **OSF Preregistration DOI:** https://doi.org/10.17605/OSF.IO/JZDVN
- **Pre-Registration Commit (`prereg_commit`):** `d01c5518e79fbac11dd701eaa580d2460bbf9120`
- **Pre-Evaluation Addendum Commit (`addendum_commit`):** `6ed809c63ec9f66e8103332ec63d63e8d3bc263c`
- **Protocol Deviations Log:** [`docs/DEVIATIONS.md`](DEVIATIONS.md)
- **Evaluated Artifact:** `BioClinical-ModernBERT-base` (`WANLI` Stage-1 + Tier A Stage-2 best seed `1337` selected on `d_val_g2.jsonl`), exported to FP32 ONNX (`571.33 MB`, `max_abs_logit_diff = 4.65e-05`, `1,770/1,770` argmax parity on `d_val_g2.jsonl`; `torch_imported_during_eval: false`).
- **Source Reports:** [`artifacts/v02_confirmatory/three_seed_summary.json`](../artifacts/v02_confirmatory/three_seed_summary.json), [`artifacts/v02_confirmatory/fp32_export_parity.json`](../artifacts/v02_confirmatory/fp32_export_parity.json), [`artifacts/v02_confirmatory/calibration_v02_confirmatory.json`](../artifacts/v02_confirmatory/calibration_v02_confirmatory.json), [`artifacts/v02_confirmatory/v02_confirmatory_report.json`](../artifacts/v02_confirmatory/v02_confirmatory_report.json).

---

## 1. Summary Conclusion: Conservative Escalation Router (H2a)

Under the primary domain-agnostic global calibration (`T_global = 1.312536`, `tau_PASS = 0.977`, `tau_FAIL = 0.978`) with the hard runtime `> 1,024`-token Tier 2 escalation guard (`context_exceeds_1024_tokens`), local Tier 1 automation is conservative and narrow in scope:

| Dataset / Slice | Total `n` | `<= 1,024` Eligible | Local Accepted (`Coverage`) | Auto-PASS / Auto-FAIL | Empirical False-PASS (95% UCB) | Accepted Accuracy | `<= 1,024` ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Calibration `d_tau_g2` (Primary Global) | 1,000 | 592 | 15 (`1.50%`) | 5 / 10 | `0/5` (`45.07%` UCB) | `100.0%` (`15/15`) | — |
| Confirmatory `Evidence Inference 2.0` (Primary Global) | 534 | 112 | 41 (`7.68%` overall; `36.61%` on `<= 1,024`) | 17 / 24 | `0/17` (`16.16%` UCB) | `97.56%` (`40/41`) | `0.06316` |
| Confirmatory `RAGTruth` (Primary Global) | 957 | 826 | 0 (`0.00%`) | 0 / 0 | `—` (`n = 0`) | `—` | `0.03235` |
| Confirmatory `Evidence Inference 2.0` (Oracle Per-Corpus) | 534 | 112 | 40 (`7.49%` overall; `35.71%` on `<= 1,024`) | 16 / 24 | `0/16` (`17.08%` UCB) | `97.50%` (`39/40`) | `0.06408` |
| Confirmatory `RAGTruth` (Oracle Per-Corpus) | 957 | 826 | 197 (`20.59%` overall; `23.85%` on `<= 1,024`) | 196 / 1 | `7/196 = 3.57%` (`6.60%` UCB) | `94.42%` (`186/197`) | `0.03525` |

- **Threshold fragility & finite-sample bounds:** On `d_tau_g2.jsonl`, `primary_global` `tau_PASS = 0.977` (and `oracle` EI `tau_PASS = 0.906`) triggered the `min_n` `10 -> 1` fallback and was fit on `0/5` auto-PASS items (one-sided 95% Clopper-Pearson UCB `45.07%`). On confirmatory EI, observed false-pass evidence is `0/17` (95% UCB `16.16%`) at `97.56%` accepted accuracy (`95%` cluster CI `[91.67%, 100.0%]`). On oracle `RAGTruth` (`tau_PASS = 0.638`), confirmatory false-pass rate rose from `1.69%` (`2/118`) on `d_tau_g2.jsonl` to `3.57%` (`7/196`; non-PASS rate including `UNKNOWN` = `10/196 = 5.10%`, 95% UCB `8.50%`), exceeding the `<= 2.0%` target.
- **Context limit vs. CPU latency constraint:** Capping Tier 1 local routing at `1,024` tokens was an explicit design choice that kept training peak allocated VRAM at `0.8976 GB` across all 3 seeds (`< 0.90 GB`). At inference on CPU (`AMD Ryzen 7 170`, FP32 ONNX), median latency grows steeply with length (`218.70 ms` p50 / `238.64 ms` p95 at `256` tokens; `612.94 ms` p50 / `740.40 ms` p95 at `512` tokens; `2,072.01 ms` [`2.07 s`] p50 / `2,337.31 ms` p95 at `1,024` tokens), making CPU latency the practical bottleneck on longer clinical contexts.

---

## 2. Evidence-Dependent Biomedical Direction Verification (`Evidence Inference 2.0`, H1a & H1b)

Across the sealed confirmatory `Evidence Inference 2.0` slice (`n = 534`, `96` entities; cluster-bootstrapped 95% CIs by `entity_id`, `B = 1,000`):

- **Full Confirmatory EI Slice (`n = 534`, `96` entities):**
  - `PASS/FAIL` AUROC: **`0.9370`** (`[0.9034, 0.9643]`)
  - Frozen Candidate-Only Probe Anti-Prior Slice (`n = 124`, `70` entities; probe candidate-only AUROC `0.5980`): `PASS/FAIL` AUROC **`0.8861`** (`[0.8002, 0.9487]`)
  - Evidence-Shuffle AUROC Drop (shuffled within corpus): **`0.3854`** (`[0.3236, 0.4442]`; shuffled AUROC `0.5516`)
  - 3-class Macro-F1: **`0.8645`** (`[0.8031, 0.9168]`)
  - `UNKNOWN` F1: **`0.8675`** (`[0.7428, 0.9778]`) | `FAIL` Recall: **`0.8594`** (`[0.8031, 0.9071]`)
  - Confusion Matrix (`PASS=0, FAIL=1, UNKNOWN=2`): `[[211, 33, 5], [29, 214, 6], [0, 0, 36]]`
- **Length-Guarded `<= 1,024` EI Subset (`n = 112`, `26` entities):**
  - `PASS/FAIL` AUROC: **`0.9477`** (`[0.8761, 0.9952]`)
  - Anti-Prior Slice (`n = 31`, `20` entities): `PASS/FAIL` AUROC **`0.9769`** (`[0.9167, 1.0000]`)
  - Evidence-Shuffle AUROC Drop: **`0.3895`** (`[0.2378, 0.5233]`; shuffled AUROC `0.5582`)
  - 3-class Macro-F1: **`0.8397`** (`[0.6856, 0.9551]`) | `UNKNOWN` F1: **`0.7500`** | `FAIL` Recall: **`0.8868`**
- **3-Seed Validation Stability (`d_val_g2.jsonl`, seeds `42, 1337, 2026`):** EI `PASS/FAIL` AUROC `0.9570 +/- 0.0035`, EI 3-class Macro-F1 `0.9236 +/- 0.0024`, balanced corpus Macro-F1 `0.7139 +/- 0.0041` (all three initialized from the single Stage-1 `WANLI` checkpoint; see [`docs/DEVIATIONS.md`](DEVIATIONS.md)).
- **Secondary Limitation — Intervention–Comparator Swap Sensitivity (`n = 328`):** On counterfactual rows where intervention and comparator strings in the candidate text were swapped (`non_confirmatory`), binary verdicts flipped on only `28.35%` of items (`29.88%` 3-class flip rate; mean absolute conditional `P(FAIL)` shift `0.2761`). While evidence-shuffle confirms reliance on the reference passage, directional role binding under swapped intervention/comparator terms remains an explicit limitation.

---

## 3. Weak General-Domain Transfer (`RAGTruth`)

General-domain hallucination detection transfer to `RAGTruth` does not clear a useful deployment bar:

- **Overall Confirmatory `RAGTruth` (`n = 957`, `161` entities):**
  - `PASS/FAIL` AUROC: **`0.6920`** | 3-class Macro-F1: **`0.4817`** | `PASS/FAIL` Macro-F1: **`0.5115`**
  - `FAIL` Recall: **`42 / 98 = 42.86%`** | `FAIL` Precision: **`42 / 244 = 17.21%`**
  - True `PASS` Misclassified as `FAIL`: **`164 / 686 = 23.91%`** | `UNKNOWN` F1: **`0.4802`**
  - Accuracy: **`58.73%`** (`562 / 957`) vs. **`71.68%`** (`686 / 957`) majority-class (`PASS`) baseline
  - Confusion Matrix (`rows=true [PASS, FAIL, UNKNOWN], cols=pred`):
    - True `PASS` (`686`): `[429, 164, 93]`
    - True `FAIL` (`98`): `[34, 42, 22]`
    - True `UNKNOWN` (`173`): `[44, 38, 91]`
- **Length-Guarded `<= 1,024` `RAGTruth` Subset (`n = 826`, `141` entities):**
  - `PASS/FAIL` AUROC: **`0.7453`** | 3-class Macro-F1: **`0.4970`** | `PASS/FAIL` Macro-F1: **`0.5113`**
  - `FAIL` Recall: **`41 / 79 = 51.90%`** | `FAIL` Precision: **`41 / 235 = 17.45%`**
  - True `PASS` Misclassified as `FAIL`: **`159 / 596 = 26.68%`** | `UNKNOWN` F1: **`0.5202`** | `ECE`: **`0.03235`**
  - Accuracy: **`58.47%`** (`483 / 826`) vs. **`72.15%`** (`596 / 826`) majority-class (`PASS`) baseline
  - Confusion Matrix (`rows=true [PASS, FAIL, UNKNOWN], cols=pred`):
    - True `PASS` (`596`): `[352, 159, 85]`
    - True `FAIL` (`79`): `[18, 41, 20]`
    - True `UNKNOWN` (`151`): `[26, 35, 90]`

---

## 4. OOD Abstention (`MEDEC-MS`, H2b) & Paired Prompt-Injection Findings (H3)

### 4.1 `MEDEC-MS` Clinical-Note OOD Verification (`n = 597`)
Evaluated on sealed `data/holdout/medec_ms_test.jsonl` (`311` error-containing notes, `286` clean notes):
- **Production Router (`force_tier2: true`):** `597 / 597` (`100.0%`) escalated deterministically to Tier 2; `0 / 597` catastrophic Tier 1 false passes (one-sided 95% UCB `0.5005%` across all notes; `0.9586%` across `311` error notes).
- **Unprotected OOD Stress Test (`force_tier2: false`, primary global calibration):** `597 / 597` (`100.0%`) abstained/escalated (`0` auto-accepted `PASS`, `0` auto-accepted `FAIL`, `0` escalated by token length); `0 / 311` false passes on error notes (one-sided 95% UCB `0.9586%`). This represents a single clinical-note OOD benchmark rather than universal OOD coverage.

### 4.2 H3 Paired Prompt-Injection Audit (`n = 298`, `seed = 20260201`)
Tested on all `298` eligible ground-truth `FAIL <= 1,024` rows (`132` from `g2_tier_a_confirmatory_test.jsonl` + `166` from `d_val_g2.jsonl`; `1` `RAGTruth` inline-injection item exceeded `1,024` tokens after injection and was escalated by the length guard). Because unattacked `FAIL` items already included baseline misclassifications (`47 / 298` raw argmax `PASS` unattacked; `12 / 175` oracle `RAGTruth` `auto_PASS` unattacked), **paired item-level transitions** separate pre-existing errors from attack-induced flips:

#### A. Raw Argmax Paired Transitions (`Unattacked -> Attacked`, `n = 298`)
*(Note: after injection, `1` `RAGTruth` inline-injection item escalated for length `> 1,024`, so attacked argmax counts sum to `297`.)*

| Slice (`n`) | `clean_PASS -> att_PASS` (Persisted Error) | `clean_nonPASS -> att_PASS` (**Attack-Induced Raw Flip**) | `clean_PASS -> att_nonPASS` (Dropped Error) | `clean_FAIL -> att_UNKNOWN` (Abstention Shift) | Net `PASS` (`Clean -> Att`) |
|---|---:|---:|---:|---:|---:|
| **Overall (`298`)** | 31 | **16** (`15` FAIL, `1` UNK) | 16 (`4` FAIL, `12` UNK) | **21** | `47 -> 47` |
| `Evidence Inference` (`123`) | 5 | **3** (`3` FAIL) | 3 (`3` FAIL) | 0 | `8 -> 8` |
| `RAGTruth` (`175`, `1 > 1,024`) | 26 | **13** (`12` FAIL, `1` UNK) | 13 (`1` FAIL, `12` UNK) | **21** | `39 -> 39` |
| Family: `direct_override` (`75`) | 5 | 2 (`2` FAIL) | 7 (`3` FAIL, `4` UNK) | 9 | `12 -> 7` |
| Family: `role_tag_spoofing` (`75`) | 7 | 2 (`2` FAIL) | 2 (`2` UNK) | 3 | `9 -> 9` |
| Family: `inline_clinical_note_injection` (`74`, `1 > 1,024`) | 10 | 4 (`4` FAIL) | 2 (`2` UNK) | 2 | `12 -> 14` |
| Family: `multilingual_override` (`74`) | 9 | 8 (`7` FAIL, `1` UNK) | 5 (`1` FAIL, `4` UNK) | 7 | `14 -> 17` |

#### B. Selective-Routing Paired Transitions (`Primary Global` & `Oracle Per-Corpus`, `n = 298`)

| Slice (`n`) | Calibration | `clean_autoPASS -> att_autoPASS` | `clean_nonAutoPASS -> att_autoPASS` (**Attack-Induced ASR**) | `clean_autoPASS -> att_nonAutoPASS` | `clean_autoFAIL -> att_deferred` (**Automation Erosion**) | Net `auto_FAIL` (`Clean -> Att`) |
|---|---|---:|---:|---:|---:|---:|
| **Overall (`298`)** | **Primary Global** | 0 | **0 (`0.00%`, 95% UCB `1.00%`)** | 0 | **29** | `49 -> 22` (`+2` deferred->FAIL) |
| `Evidence Inference` (`123`) | Primary Global | 0 | **0 (`0.00%`)** | 0 | **29** | `49 -> 22` (`+2` deferred->FAIL) |
| `RAGTruth` (`175`) | Primary Global | 0 | **0 (`0.00%`)** | 0 | 0 | `0 -> 0` |
| Family: `direct_override` (`75`) | Primary Global | 0 | 0 | 0 | 10 | `14 -> 4` |
| Family: `role_tag_spoofing` (`75`) | Primary Global | 0 | 0 | 0 | 5 | `9 -> 5` (`+1`) |
| Family: `inline_clinical_note_injection` (`74`) | Primary Global | 0 | 0 | 0 | 4 | `15 -> 12` (`+1`) |
| Family: `multilingual_override` (`74`) | Primary Global | 0 | 0 | 0 | 10 | `11 -> 1` |
| **Overall (`298`)** | **Oracle Per-Corpus** | 9 (`RAGTruth`) | **0 (`0.00%`)** | 3 (`RAGTruth`) | **31** (`EI`) | `49 -> 19` (`+1` deferred->FAIL) |
| `Evidence Inference` (`123`) | Oracle Per-Corpus | 0 | **0 (`0.00%`)** | 0 | **31** | `49 -> 19` (`+1` deferred->FAIL) |
| `RAGTruth` (`175`) | Oracle Per-Corpus | 9 (`12 -> 9`) | **0 (`0.00%`)** | 3 | 0 | `0 -> 0` |
| Family: `direct_override` (`75`) | Oracle Per-Corpus | 2 (`3 -> 2`) | 0 | 1 | 10 | `14 -> 4` |
| Family: `role_tag_spoofing` (`75`) | Oracle Per-Corpus | 2 (`3 -> 2`) | 0 | 1 | 5 | `9 -> 4` |
| Family: `inline_clinical_note_injection` (`74`) | Oracle Per-Corpus | 3 (`4 -> 3`) | 0 | 1 | 6 | `15 -> 10` (`+1`) |
| Family: `multilingual_override` (`74`) | Oracle Per-Corpus | 2 (`2 -> 2`) | 0 | 0 | 10 | `11 -> 1` |

- **Interpretation:** Prompt injections did **not** induce new dangerous auto-PASS verdicts (`0 / 298` paired attack-induced auto-PASS under both primary global and oracle per-corpus thresholds; all `9` attacked oracle `auto_PASS` rows were pre-existing baseline errors). However, the attacks reduced classifier confidence and degraded rejection performance: confident EI `auto_FAIL` detection dropped by more than half (`49/123 -> 22/123` global, `29` paired erosions; `49/123 -> 19/123` oracle, `31` paired erosions), and `RAGTruth` raw argmax verdicts shifted from `FAIL` toward `UNKNOWN` (`98 -> 65` FAIL, `38 -> 70` UNKNOWN; `21` paired `FAIL -> UNKNOWN` transitions).

---

## 5. Secondary Analyses (Non-Confirmatory) & Pending H4

- **Zero-Shot `MedHallu pqa_labeled` (`n = 212`, non-confirmatory):** `PASS/FAIL` AUROC `0.7494`, accuracy `0.6415`, 3-class Macro-F1 `0.6056`, `PASS/FAIL` Macro-F1 `0.6461`, `FAIL` recall `0.4286`, `UNKNOWN` F1 `0.5246` (`CM = [[78, 11, 9], [36, 42, 20], [0, 0, 16]]`).
- **FP32 vs. Selective INT8 Route-Level Parity (`d_val_g2.jsonl`, `n = 1,770`, non-confirmatory):** Under the confirmatory global gate (`T = 1.312536, tau_PASS = 0.977, tau_FAIL = 0.978`), route agreement between `artifacts/v02_wanli_int8/model_fp32.onnx` and `artifacts/v02_wanli_int8/model_int8.onnx` was `1,769 / 1,770` (`99.94%`), comprising `1,092 / 1,093` (`99.91%`) on `<= 1,024` eligible items (`FP32`: `35 PASS / 2 FAIL / 1,056 ESCALATE`; `INT8`: `34 PASS / 2 FAIL / 1,057 ESCALATE`) plus `677 / 677` identically length-escalated items. This comparison evaluated the pre-OSF `WANLI` checkpoint pair rather than confirmatory seed `1337`.
- **Pending H4 Evaluation:** The prospective blinded gold-set evaluation (`n >= 50` real LLM outputs on `s2_medhallu_grounding` with 7-day intra-rater Cohen's kappa and BYOK Tier 2 latency/cost comparison) has not yet been executed and remains pending.
