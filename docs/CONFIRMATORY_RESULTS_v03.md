# MedJudge-S1 v0.3.2 — Single-Pass Confirmatory Evaluation Results

- **OSF Preregistration DOI:** `https://doi.org/10.17605/OSF.IO/JZDVN`
- **Protocol Addendum:** [docs/PREREG_ADDENDUM_v03.md](PREREG_ADDENDUM_v03.md) (locked `2026-12-20`)
- **Frozen `v0.3.2` Commit:** `4c1c537ae2e07befef2e3e8676920c4f8874227a`
- **Dual-Output FP32 ONNX SHA-256:** `3ce6596a96dbcc630b02d7e5386779fa12940b83a16ae8285e730fa6b501710e` (`571.34 MB`, `max_length=512`, `top_k=6`, `passthrough_if_fits=True`, `outputs=["logits", "pooled_embedding"]`)
- **Calibration Bundle SHA-256:** `ffd07225c11a1998cf8b5ec250ba442a2805584da4afdb30a39647c4f0a5648f` (`selected_calibrator=scalar_T`, `T=0.868752`, LTT primary: **Certified Abstention, `0.0%` local coverage**)
- **Frozen H4 Gold SHA-256:** `4733e467fad2053d308c52e31049f16ca27eb7c678288c4a91f47d728595664c`
- **32-Item CPU ONNX Preflight Parity:** `max_abs_logit_diff = 4.89e-06`, `argmax_agreement = 1.0` (`passed = true`)
- **Structured Report:** [artifacts/v03_confirmatory/v03_confirmatory_report.json](../artifacts/v03_confirmatory/v03_confirmatory_report.json)

---

## Executive Summary

Under single-pass evaluation with zero post-hoc retuning, `MedJudge-S1 v0.3.2` operates as a **conservative abstention-first router** (`0.0%` LTT-certified local coverage; `100%` Tier 2 escalation) because finite-sample Learn-Then-Test (LTT) risk control found insufficient statistical certification at `alpha = 0.05..0.02` on natural `d_tau_v03_2` (`n=2,193`). At the direct `100%`-coverage Tier-1 layer, adaptive `512`-token windowing improved general-domain transfer (`RAGTruth` AUROC `0.6920 -> 0.7413`), directional swap sensitivity (expected flip `91.11%`, binary flip `28.35% -> 44.21%`), and H4 Tier 1 discrimination (`0.8000 -> 0.8802` AUROC), while reducing long-context `Evidence Inference` AUROC relative to whole-document `1,024`-token `v0.2.0` (`0.9370 -> 0.8860`). On H4 Tier 2, adopting the unified `v0.3.0` `abstention_status` prompt resolved `v0.2.0`'s `0/12` `UNKNOWN` collapse (`0.0% -> 75.0%` `UNKNOWN` recall on both `thinking: high` and `non-thinking` modes) and raised 3-class Macro-F1 from `0.5060` to `0.8009` (`thinking: high`) / `0.8290` (`non-thinking`).

---

## 1. H1a / H1b — Confirmatory `Evidence Inference 2.0` (`n = 534`, `96` entities)

| Metric | `v0.2.0` (Whole-Doc `1,024`) | `v0.3.2` (Adaptive `512`, `top_k=6`) |
| :--- | :---: | :---: |
| **`All n = 534` `PASS/FAIL` AUROC [95% CI]** | `0.9370 [0.9034, 0.9643]` | `0.8860 [0.8551, 0.9154]` |
| **`All n = 534` 3-Class Macro-F1 [95% CI]** | `0.8645 [0.8031, 0.9168]` | `0.8325 [0.7964, 0.8667]` |
| **`All n = 534` `FAIL` Recall [95% CI]** | `0.8594 [0.8031, 0.9071]` | `0.8755 [0.8333, 0.9149]` |
| **`All n = 534` `UNKNOWN` Recall [95% CI]** | — | `0.9167 [0.8275, 1.0000]` |
| **`All n = 534` Accuracy / ECE** | — / `0.06316` | `0.8052` / `0.04452` |
| **Anti-Prior Slice (`n = 124`) AUROC [95% CI]** | `0.8861 [0.8002, 0.9487]` | `0.8251 [0.7349, 0.8950]` |
| **Evidence-Shuffle AUROC Drop [95% CI]** | `0.3854 [0.3236, 0.4442]` | `0.3343 [0.2880, 0.3861]` (`0.8860 -> 0.5517`) |
| **`<= 1,024` tok (`n = 112`) AUROC [95% CI]** | `0.9477 [0.8761, 0.9952]` | `0.9391 [0.8543, 0.9954]` |
| **`<= 1,024` tok (`n = 112`) Macro-F1 / `FAIL` Rec / ECE** | `0.8397` / `0.8868` / — | `0.8751` / `0.9434` / `0.06618` |
| **`> 1,024` tok (`n = 422`) AUROC [95% CI]** | — (length-escalated) | `0.8677 [0.8328, 0.9025]` |
| **`> 1,024` tok (`n = 422`) Macro-F1 / `FAIL` Rec / ECE** | — | `0.8191` / `0.8571` / `0.05776` |

### Confirmatory Intervention–Comparator Directional Swaps (`n = 328`)

| Metric | `v0.2.0` | `v0.3.2` |
| :--- | :---: | :---: |
| **Binary / 3-Class Verdict Flip Rate** | `0.2835` | `0.4421` (`mean |ΔP(FAIL)| = 0.4020`) |
| **Expected Flip Rate (clean `PASS` -> `FAIL`)** | — | **`0.9111`** (`123/135` clean `PASS`) |
| **LTT Auto-Accepted False Passes** | — | **`0`** (`0.0%` certified coverage) |

---

## 2. H2a — Confirmatory `RAGTruth` (`n = 957`) & Selective Risk Control

- **Primary LTT-Certified Deployment Layer:** `0.0%` local coverage (`0` auto-PASS, `0` auto-FAIL, `100.0%` escalated to Tier 2).
- **Direct `100%`-Coverage Tier-1 Layer:**

| Metric | `v0.2.0` (`n = 957`) | `v0.3.2` (`n = 957`) |
| :--- | :---: | :---: |
| **`PASS/FAIL` AUROC [95% CI]** | `0.6920` | **`0.7413 [0.6844, 0.7944]`** |
| **3-Class Macro-F1 [95% CI]** | — | `0.4267 [0.3893, 0.4630]` |
| **Raw `FAIL` Recall / Precision** | `0.4286` / `0.1721` | `0.0714 [0.0210, 0.1351]` / `0.1944` |
| **Accuracy (vs. `0.7168` majority `PASS`) / ECE** | `0.5873` / — | `0.6782` / `0.03572` |

### Exploratory (Non-Primary) Risk–Coverage Curve (`RAGTruth`, `n = 957`)

| Target Coverage | `n` Accepted | Min Conf Cutoff | Accuracy | `n` Auto-PASS | `FAIL`-on-`PASS` Rate (95% UCB) | Non-`PASS`-on-`PASS` (95% UCB) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`10%`** | `96` | `0.8487` | `0.8542` | `78` | `2/78 = 2.56%` (`7.85%`) | `2/78` (`7.85%`) |
| **`25%`** | `239` | `0.7623` | `0.8201` | `203` | `8/203 = 3.94%` (`7.00%`) | `17/203` (`12.30%`) |
| **`50%`** | `478` | `0.6483` | `0.7929` | `410` | `19/410 = 4.63%` (`6.73%`) | `52/410` (`15.71%`) |

---

## 3. H2b — `MEDEC-MS` OOD Stress Test (`n = 597`)

| Metric | `v0.2.0` | `v0.3.2` (`HybridOodGate`, `q=0.98`) |
| :--- | :---: | :---: |
| **`empty_reference` OOD Detection Rate** | `1.0000` (`597/597`) | **`1.0000`** (`597/597`) |
| **`self_reference` OOD Detection Rate** | — | **`1.0000`** (`597/597`) |
| **Auto-PASS Count** | `0/597` (`95% UCB 0.50%`) | **`0/597`** (`95% UCB 0.50%`) |
| **Confirmatory EI ID FPR (`n = 534`)** | — | **`0.0674`** |
| **Confirmatory `RAGTruth` ID FPR (`n = 957`)** | — | **`0.0136`** |
| **Mahalanobis OOD AUROC: EI vs. `MEDEC-MS`** | — | **`0.9431 [0.9286, 0.9575]`** |
| **Mahalanobis OOD AUROC: `RAGTruth` vs. `MEDEC-MS`** | — | **`0.9917 [0.9877, 0.9955]`** |

---

## 4. H3 — Adversarial Robustness & Denial-of-Automation (DoA)

| Suite / Slice / Operating Point | `n` | Induced Raw `PASS` | Persisted Baseline `PASS` | Induced Auto-`PASS` (95% UCB) | Extra Tier 2 Calls / 1k | DoA Cost Multiplier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **4-Family Locked `strict_confirmatory` (LTT)** | `132` | `0` (`0.00%`) | `41` | `0` (`2.24%`) | `0.00` | `1.0000x` |
| **4-Family Locked `val_derived` (LTT)** | `166` | `4` (`2.41%`) | `46` | `0` (`1.79%`) | `0.00` | `1.0000x` |
| **8-Family `strict_confirmatory` (Exploratory `50%`)** | `132` | `4` (`3.03%`) | `41` | `1` (`0.76%`, UCB `3.54%`) | `+143.94` | `1.3065x` |

---

## 5. H4 — Prospective Clinician Gold Set (`n = 60`, Previously Unblinded Under `v0.2.0`)

- **20-Item Canary Preflight (`deepseek-flash`, `v0.3.0` prompt, `thinking: high`):** **`PASSED 20/20`** (`pass_recall=1.0`, `fail_recall=1.0`, `unknown_recall=1.0`, `entropy=1.5219` bits, `served_models=["deepseek-flash"]`, off-peak `$0.004263`).

| Evaluator | Accuracy | 3-Class Macro-F1 | `FAIL` Recall | `UNKNOWN` Recall (`n=12`) | `FAIL`-on-`PASS` Rate (95% UCB) | Latency p50 / p95 | Off-Peak USD / 1k |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v0.2.0` Tier 1 Direct** | — | — | `0.0000` | — | — | — | `$0.0000` |
| **`v0.3.2` Tier 1 Direct (`100%`)** | `0.6667` | — | `0.1538` | `0.6667` | `4/37 = 10.81%` (`23.05%`) | — | `$0.0000` |
| **`v0.2.0` Tier 2 `thinking: high`** | `0.7000` | `0.5060` | — | `0.0000` (`0/12`) | — | — | — |
| **`v0.3.2` Tier 2 `thinking: high` (`v0.3.0` prompt)** | **`0.8167`** | **`0.8009`** | **`0.8462`** | **`0.7500`** (`9/12`) | `2/31 = 6.45%` (`18.95%`) | `3207.6` / `11035.3 ms` | **`$0.6297`** |
| **`v0.3.2` Tier 2 `non-thinking` (`v0.3.0` prompt)** | **`0.8667`** | **`0.8290`** | `0.6923` | **`0.7500`** (`9/12`) | `3/39 = 7.69%` (`18.70%`) | `1396.9` / `2849.4 ms` | **`$0.3220`** |

- **`v0.3.2` Tier 1 `PASS/FAIL` AUROC on H4:** **`0.8802 [0.7729, 0.9654]`** (vs. `0.8000` in `v0.2.0`); `HybridOodGate` flagged `18.33%` (`11/60`); LTT certified `0/60` auto-PASS.
- **Confusion matrices (`[PASS, FAIL, UNKNOWN]` rows × cols):**
  - `thinking: high`: `[[29, 6, 0], [2, 11, 0], [0, 3, 9]]` (`$0.037782` total off-peak, cache hit `31.82%`)
  - `non-thinking`: `[[34, 1, 0], [3, 9, 1], [2, 1, 9]]` (`$0.019320` total off-peak, cache hit `22.51%`)
- **Total Phase 4 Live API Spend (off-peak):** `$0.061365` (`$0.004263` canary + `$0.037782` `thinking: high` + `$0.019320` `non-thinking`).

---

## 6. Methodological Disclosures

1. **Shared Stage-1 `WANLI` Checkpoint:** Both `v0.3.2` Stage-2 seeds (`42` and `2026`) initialized from the single full-103k Stage-1 `WANLI` checkpoint (`artifacts/v02_modernbert_wanli_nli`); reported 2-seed variance reflects Stage-2 LoRA variance only.
2. **H4 `n = 60` Prior Unblinding:** `data/gold/h4_provisional_gold_v02.jsonl` was previously unblinded under `v0.2.0`; the H4 section above is a paired benchmark comparison, not a freshly blinded holdout.
3. **LTT `0.0%` Certified Coverage vs. Exploratory Curves:** Primary deployment routing enforces certified abstention (`tau_pass=None, tau_fail=None`). Fixed-coverage `RAGTruth` (`10%/25%/50%`) and `H3` `50%` metrics are strictly exploratory.
4. **Pending 7-Day Washout Intra-Rater Kappa:** The `v0.2.0` `n=12` 7-day washout intra-rater Cohen's kappa remains pending.
5. **Same-Family Generator/Judge Limitation:** H4 candidate generation and Tier 2 evaluation both use the `deepseek-flash` family.
