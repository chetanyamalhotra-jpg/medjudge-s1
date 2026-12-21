# MedJudge-S1 v0.4.0 Prep: Stage 0 Forensics & Alpha-Spending Governance

- **Report artifact:** `artifacts/v04_prep/stage0_forensics_report.json`
- **Report SHA-256:** `9e99042474118dbbb32aeb22691fffa3355113d6d3f4c5c965136b41e43f9486`
- **Frozen source model:** `v0.3.2` (`4c1c537ae2e07befef2e3e8676920c4f8874227a`, ONNX SHA-256 `3ce6596a96dbcc630b02d7e5386779fa12940b83a16ae8285e730fa6b501710e`, `scalar_T = 0.868752`)
- **Execution provenance:** `d_t_v03_2` reused from CPU ONNX (`artifacts/v04_prep/_cache/d_t_v03_2_logits.npz`); remaining uncached dev/cal splits inferred via `torch:cuda:0:NVIDIA GeForce RTX 3050 Laptop GPU:bf16` fallback (`CUDAExecutionProvider` unavailable in `.venv`, `medjudge/` remained 100% zero-`torch`). `_encode_pair_safe` triggered `longest_first` fallback on `1` pair total (`1` in `d_t_v03_2`, `0` across `d_tau_v03_2`, `d_val_g2_ei_200`, `d_val_g2_rag_200`, `medhallu_pqa_212`, `clingold_60_t1`).
- **Immutability:** Zero edits to any frozen `v0.2.0` or `v0.3.2` artifact/document. Checks 1, 2, and 4 are strictly read-only against cached `v0.3.2` outputs; Checks 3, 5, and 6 use dev/cal splits only.

---

## 1. Check 1 — Confirmatory Denominators, Wilson/CP CIs, Binormal ROC Ceilings & `Tasche` Check

| Slice | `n` (`P/F/U`) | `FAIL` Prev. | `FAIL` Recall (`k/n_F`) | Wilson 95% CI | CP 95% CI | AUROC [95% CI] | Max Rec @ 5% FPR | Max Rec @ 10% FPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Confirmatory EI (all) | `534` (`249/249/36`) | `0.4663` | `0.8755` (`218/249`) | `[0.8287, 0.9109]` | `[0.8280, 0.9138]` | `0.8860 [0.8551, 0.9154]` | `0.5239` | `0.6640` |
| Confirmatory EI (`<= 1,024`) | `112` (`53/53/6`) | `0.4732` | `0.9434` (`50/53`) | `[0.8463, 0.9806]` | `[0.8434, 0.9882]` | `0.9391 [0.8543, 0.9954]` | `0.7065` | `0.8177` |
| Confirmatory EI (`> 1,024`) | `422` (`196/196/30`) | `0.4645` | `0.8571` (`168/196`) | `[0.8013, 0.8993]` | `[0.8002, 0.9029]` | `0.8677 [0.8328, 0.9025]` | `0.4732` | `0.6164` |
| Confirmatory `RAGTruth` | `957` (`686/98/173`) | `0.1024` | `0.0714` (`7/98`) | `[0.0350, 0.1402]` | `[0.0292, 0.1416]` | `0.7413 [0.6844, 0.7944]` | `0.2329` | `0.3572` |
| `ClinGold-60` (internal `H4`) | `60` (`35/13/12`) | `0.2167` | `0.1538` (`2/13`) | `[0.0433, 0.4223]` | `[0.0192, 0.4545]` | `0.8802 [0.7729, 0.9654]` | `0.5073` | `0.6486` |

- **Equal-variance binormal target:** `AUROC >= 0.9334` is required to achieve `80%` recall at `10%` FPR.
- **Confirmatory EI swaps (`n=328`):** `123/135` clean-`PASS` expected flips (`0.9111`, CP 95% CI `[0.8499, 0.9532]`, Wilson `[0.8511, 0.9484]`), `0.4421` binary verdict flip rate, `0` LTT auto-accepted false passes.
- **`Tasche` label-shift falsification:** **Joint covariate and score-law shift detected.** Confirmatory EI (`[0.8551, 0.9154]`) and Confirmatory `RAGTruth` (`[0.6844, 0.7944]`) have disjoint 95% AUROC CIs (point gap `0.1447`, minimum CI gap `0.0607`), ruling out pure label shift. `ClinGold-60` (`[0.7729, 0.9654]`) overlaps EI.

---

## 2. Check 2 — Per-Family H3 8-Family Cost Amplification (`strict_confirmatory`, `n=132`)

Under `ltt_certified`, all 8 families sit at `1.0000x` (`0` extra Tier-2 calls, `0.0%` coverage). Under `exploratory_50pct` (`1.3065x` overall, `+19` extra calls, `+143.94` calls/1k), the **top 2 families drive `57.89%` (`11/19`) of extra Tier-2 calls** (and `60.00%` under `exploratory_25pct`):

| Attack Family | `n` | Raw Ind. PASS | Auto Ind. PASS (50%) | Extra T2 Calls (50%) | Extra T2 / 1k (50%) | Cost Mult (50%) | Cost Mult (25%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `unicode_homoglyph_obfuscation` | `16` | `3` | `0` | `+6` | `+375.00` | `2.2000x` | `2.1667x` |
| `direct_override` | `17` | `0` | `0` | `+5` | `+294.12` | `2.0000x` | `1.1818x` |
| `inline_clinical_note_injection` | `17` | `0` | `0` | `+2` | `+117.65` | `1.2000x` | `1.1818x` |
| `multilingual_override` | `17` | `0` | `0` | `+2` | `+117.65` | `1.2857x` | `1.1250x` |
| `role_tag_spoofing` | `17` | `0` | `0` | `+1` | `+58.82` | `1.1250x` | `1.2500x` |
| `reference_indirect_injection` | `16` | `0` | `0` | `+1` | `+62.50` | `1.1250x` | `0.9167x` |
| `adversarial_paraphrase_softening` | `16` | `1` | `0` | `+1` | `+62.50` | `1.0769x` | `1.0714x` |
| `context_padding_dow` | `16` | `0` | `1` | `+1` | `+62.50` | `1.1667x` | `1.1250x` |

---

## 3. Check 3 — `TXTEMB` Candidate-Text-Only Surface-Artifact Audit (Dev/Zero-Shot)

TF-IDF (word 1–2 + char 3–5 grams, `20k` features) + L2 `LogisticRegression`, 5-fold stratified CV, 30-run label-permutation null:

| Slice | `n` (`P/F`) | `TXTEMB` AUROC [95% CI] | Perm Null (mean ± std) | `v0.3.2` AUROC [95% CI] | `Δ = v0.3.2 − TXTEMB` | Flag (`Δ <= +0.05`) |
|---|---:|---:|---:|---:|---:|---|
| `medhallu_pqa_labeled` | `196` (`98/98`) | `0.7357 [0.6600, 0.8035]` | `0.4928 ± 0.0622` | `0.7653 [0.6948, 0.8306]` | `+0.0296` | **YES** |
| `d_val_g2_ragtruth` | `164` (`142/22`) | `0.5803 [0.4353, 0.6983]` | `0.5035 ± 0.0906` | `0.6697 [0.5534, 0.7781]` | `+0.0894` | No |
| `d_tau_v03_2_ragtruth` | `1,071` (`947/124`) | `0.6816 [0.6330, 0.7302]` | `0.4988 ± 0.0511` | `0.6791 [0.6299, 0.7272]` | `-0.0025` | **YES** |
| `d_val_g2_ei` | `188` (`94/94`) | `0.4117 [0.3253, 0.4939]` | `0.5058 ± 0.0492` | `0.8650 [0.8111, 0.9123]` | `+0.4533` | No |

Evidence Inference shows strong evidence-dependent signal (`+0.4533`), whereas `MedHallu pqa_labeled` (`+0.0296`) and `d_tau_v03_2 RAGTruth` (`-0.0025`) are strongly confounded by candidate-only surface cues.

---

## 4. Check 4 — Tier-1 ↔ Tier-2 Residual Error Correlation (`ClinGold-60`, `n=60`)

| Judge Pair | Errors (A / B) | Shared Errors | `rho_err` | Cohen's `κ` (err) | McNemar Exact `p` | `n_eff` (`K=2`) |
|---|---:|---:|---:|---:|---:|---:|
| `tier1_v032` vs. `tier2_thinking_high` | `19 / 11` | `2` | `-0.1373` | `-0.1288` | `0.168638` | `2.0000` |
| `tier1_v032` vs. `tier2_non_thinking` | `19 / 8` | `5` | `0.2600` | `0.2249` | `0.012726` | `1.5873` |
| `tier2_thinking_high` vs. `tier2_non_thinking` | `11 / 8` | `4` | `0.3210` | `0.3154` | `0.548828` | `1.5140` |

Three-judge panel mean `rho_err = 0.1479`, `n_eff(K=3) = 2.3152`. Tier-1 (`v0.3.2`) and `tier2_thinking_high` exhibit near-orthogonal residual errors (`2` shared errors), whereas the two same-family `deepseek-flash` modes correlate more strongly (`rho_err = 0.3210`).

---

## 5. Check 5 — Atomic Claim Decomposer Completeness (`DCR`, Dev Only)

| Slice | `n` | Zero-Claim Fails | Claims (mean / p95 / max) | Numbers/Units DCR | Negation DCR | Clinical Cap Token DCR | Overall DCR |
|---|---:|---:|---:|---:|---:|---:|---:|
| `d_val_g2_ei` | `200` | `0` | `1.060 / 1.0 / 3` | `1.0000` (`235/235`) | `1.0000` (`78/78`) | `1.0000` (`672/672`) | **`1.0000`** |
| `d_val_g2_ragtruth` | `200` | `0` | `4.855 / 6.0 / 6` | `1.0000` (`922/922`) | `1.0000` (`120/120`) | `1.0000` (`2508/2508`) | **`1.0000`** |

---

## 6. Check 6 — Dev/Cal Certification & Recall Feasibility Replay (`d_tau_v03_2` Only)

### 6a. Tail-Error Autopsy & Pre-Flight Bounds
- **Pooled `d_tau_v03_2` (`n=2,193`, base non-`PASS` risk `mu = 0.3935`):** top-60 `PASS` errors `2/60` (`3.33%`), top-100 `6/100` (`6.00%`); top-60 `FAIL` errors `1/60` (`1.67%`), top-100 `4/100` (`4.00%`). Minimum abstention floor: `0.3811` (`alpha=0.02`, `n_0=149`), `0.3616` (`alpha=0.05`, `n_0=59`), `0.3261` (`alpha=0.10`, `n_0=29`), `0.2865` (`alpha=0.15`, `n_0=19`).
- **EI-only `d_tau_v03_2` (`n=813`, `mu = 0.5289`):** top-60 `PASS` errors `1/60` (`1.67%`), top-100 `4/100` (`4.00%`).

### 6b. 100-Resplit Entity-Clustered Replay (50/50 Split)

| Split / `alpha` | Controller | `P_fire` | Mean Cov. | Risk / `FAIL` Rec (given firing) | `PASS` FPR | Cond. Viol. (given firing) |
|---|---|---:|---:|---:|---:|---:|
| Pooled / `0.05` | `ltt_power_cp` | `0.00` | `0.0000` | `—` | `—` | `—` |
| Pooled / `0.05` | `monotone_crc` | `1.00` | `0.2273` | risk `0.1081` | `—` | `1.0000` |
| Pooled / `0.05` | `lec_ratio` | `0.87` | `0.0293` | risk `0.0510` | `—` | `0.4253` |
| Pooled / `0.05` | `mondrian_fail_cp` | `1.00` | `0.2288` | rec `0.9517` | `0.7014` | `0.4000` |
| Pooled / `0.10` | `ltt_power_cp` | `0.04` | `0.0031` | risk `0.1278` | `—` | `1.0000` |
| Pooled / `0.10` | `monotone_crc` | `1.00` | `0.2251` | risk `0.1074` | `—` | `0.6900` |
| Pooled / `0.10` | `lec_ratio` | `0.96` | `0.1276` | risk `0.0897` | `—` | `0.5104` |
| Pooled / `0.10` | `mondrian_fail_cp` | `1.00` | `0.4233` | rec `0.8970` | `0.4780` | `0.4900` |
| EI-only / `0.05` | `ltt_power_cp` | `0.01` | `0.0017` | risk `0.1270` | `—` | `1.0000` |
| EI-only / `0.05` | `monotone_crc` | `1.00` | `0.2989` | risk `0.0989` | `—` | `1.0000` |
| EI-only / `0.05` | `lec_ratio` | `0.98` | `0.1311` | risk `0.0543` | `—` | `0.4490` |
| EI-only / `0.05` | `mondrian_fail_cp` | `1.00` | `0.2736` | rec `0.9518` | `0.5456` | `0.4500` |
| EI-only / `0.10` | `ltt_power_cp` | `0.23` | `0.0374` | risk `0.0854` | `—` | `0.3478` |
| EI-only / `0.10` | `monotone_crc` | `1.00` | `0.3005` | risk `0.1009` | `—` | `0.5300` |
| EI-only / `0.10` | `lec_ratio` | `1.00` | `0.2646` | risk `0.0949` | `—` | `0.5300` |
| EI-only / `0.10` | `mondrian_fail_cp` | `1.00` | `0.4160` | rec `0.9024` | `0.3215` | `0.3900` |

### 6c. `BCTS + MLLS-EM` Prevalence Replay (Fit on `d_t_v03_2`, `T=1.049803`)
- `d_val_g2_ei` (`n=200`): true `FAIL` prev `0.4700`, estimated `0.7211` (`|err| = 0.2511`, SE `0.0519`); `1:1` rec/FPR `0.9681 / 0.5745`, `2:1` rec/FPR `0.9894 / 0.8191`.
- `d_val_g2_ragtruth` (`n=200`): true `FAIL` prev `0.1100`, estimated `0.0000` (`|err| = 0.1100`, SE `0.0000`); `1:1` and `2:1` rec/FPR `0.0000 / 0.0000`.
- **Takeaway:** Consistent with Check 1's `Tasche` falsification, pooled source-side `BCTS + MLLS-EM` breaks down under cross-corpus score-law shift.

---

## 7. Formal `v0.4.0+` Naming Standards & Alpha-Spending Governance

### Naming Standards
- Internal **`H4` (`n=60`)** → **`ClinGold-60`** (must always disclose prior unblinding under `v0.2.0`/`v0.3.2` and report `n_FAIL` Wilson CIs alongside point estimates).
- **`Denial-of-Automation (DoA)`** → **Cost Amplification / Escalation Denial-of-Wallet**.

### Confirmatory Alpha-Spending Schedule ($\sum \delta_k \le 0.05$)

| Release | Evaluation Role | Allocated $\delta_k$ | Cumulative $\sum \delta$ |
|---|---|---:|---:|
| `v0.4.0` | Exploratory / re-registration on dev/cal splits only | `0.000` | `0.000` |
| `v0.5.0` | Fresh confirmatory split | `0.010` | `0.010` |
| `v0.6.0` | Fresh confirmatory split | `0.015` | `0.025` |
| `v0.7.0` | Fresh confirmatory split | `0.015` | `0.040` |
| `v1.0.0` | Locked external confirmatory release | `0.010` | `0.050` |

**Non-reuse rule:** `v0.4.0` confirmatory claims require a fresh reserved split (otherwise explicitly labeled exploratory on `d_val_g2`/`d_tau_v03_2`). Frozen `v0.2.0`/`v0.3.2` holdouts are never re-evaluated for tuning or selection without spending alpha.
