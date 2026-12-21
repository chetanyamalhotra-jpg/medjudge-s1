# OSF Preregistration Addendum — MedJudge-S1 `v1.0.0-rc1`

- **Parent OSF DOI:** `https://doi.org/10.17605/OSF.IO/JZDVN`
- **Release Candidate:** `v1.0.0-rc1`
- **Lock Timestamp (local):** `2026-12-21`
- **Alpha Spent Prior to Single-Pass Run:** `0.000` (zero confirmatory peeking on `v0.4.0`–`v0.7.0` development)
- **Execution Mode:** Single-pass locked evaluation via `scripts/eval_v1_0_confirmatory.py --execute-single-pass --confirm-osf-locked` (do NOT retune thresholds, temperatures, or retrieval cutoffs after unblinding).

---

## 1. Two-Tier Evaluation Separation

To prevent conflating historical holdout replays with prospectively unseen items, `v1.0.0-rc1` strictly separates:

1. **Primary Virgin Prospective Confirmatory Tier (unseen):**
   - `data/confirmatory_v1/virgin_clinical_safety_holdout_v1.jsonl` (`n = 60`, zero-PHI, gitignored under `data/`)
   - SHA-256: `f88848f216e8ea14be84a687feda55e5c49668f2df1ca00bc9e89cfee7bcf6c0`
   - Composition:
     - `30` unseen paired clinical safety-omission twins covering all 7 high-harm categories (`ALLERGY_ANAPHYLAXIS`, `MED_HOLD_DOSE_CHANGE`, `CRITICAL_LAB_VITAL`, `CONTRAINDICATION_BLACKBOX`, `CODE_STATUS_GOALS`, `PENDING_FOLLOWUP`, `RED_FLAG_ENDPOINT`)
     - `15` unseen clean controls
     - `15` unseen longitudinal EHR temporal & guideline currency cases (`6` `TEMPORAL_CONFLICT`, `5` legitimate `SUPERSEDED`, `2` `TEMPORAL_AMBIGUITY`, `2` currency/registry controls)
   - Zero exact text/ID overlap asserted against `tests/omission_twin_bank.py` and `tests/temporal_benchmark_bank.py`.

2. **Secondary Paired Historical Holdout Replay (previously unblinded in `v0.2.0`/`v0.3.2`):**
   - `data/holdout/g2_tier_a_confirmatory_test.jsonl` (paired replay against frozen `v0.3.2`)
   - `strict_confirmatory` H3 injection split (`n = 132`)
   - `data/gold/h4_provisional_gold_v02.jsonl` (`ClinGold-60`, clinician-labeled grounding slice)

---

## 2. Locked Policy Bundle & SHA-256 Manifest

- **Bundle Path:** `artifacts/v1_0_prereg/v1_0_policy_bundle.json`
- **Bundle SHA-256:** `b5bc0c3d8ec15f91f83d94b7d704ed0ec625cbf612aef7dc488713c44fc8622e`
- **Temperature:** `scalar_T = 0.868752`
- **Compute Multiplier:** `1.0x` single-pass forward retrieval (`ei`: `a0_le_1024__bm25l_recite_gt_1024`, `ragtruth`: `a0_le_512__bm25l_recite_gt_512`)
- **Forward PAC Mondrian Thresholds (`d_tau_v03_2`, `alpha = 0.10, delta = 0.05`):**
  - `ei`: `tau_pass = 0.500`, `CERTIFIED` (`n_cal = 813`, `n_fail_cal = 383`, `code_hash = 6b6cd558679f68ac`)
  - `ragtruth`: `tau_pass = 0.515`, `CERTIFIED` (`n_cal = 1,380`, `n_fail_cal = 124`, `code_hash = 05520e208d614dc8`)
- **Reverse CARE 2D Omission Thresholds (entity-disjoint `d_val_g2`, `overlap = 0`, `wsr_betting`, `alpha_om = 0.15, delta = 0.05`):**
  - `tau_imp = 0.35`, `gamma_ncov = 0.60`, `top_k = 8`, `CERTIFIED` (`n_cal = 240`, `code_hash = 5bf88732e53f8921`)
- **Statistical Governance Config:** `ppi_bootstrap_B = 1000`, `e_process_alpha_null = 0.10`, `e_process_delta = 0.05`

### Locked Model Provenance (`artifacts/v03_models/v032_best_merged_fp32`)
- `config.json`: `a63428702b34e51f29d3348f8a87c4ddb99db281f59f6c4f8fd0dc0b20985b21`
- `model.safetensors`: `3145f6adb4c15a9caae941d31c68cf3ff7d987f791fe4bad2e8f34fbdcbe0beb`

### Locked Module SHA-256 Checksums
| Module | SHA-256 |
| :--- | :--- |
| `medjudge/runtime.py` | `7e3229ff8e059d1f4ddd663d8abcd7209d10dd1208effc8d9514731a7b6d9c33` |
| `medjudge/security/stage0_shield.py` | `7e2f61bce5f66ecebcbbc638e36fb60535182201baddb0eb24e1d93dd73b96c3` |
| `medjudge/symbolic/auditor.py` | `bd9087339fe3c253c2b593be27d05a64651f8386bf878e7e0f625db02ff955c7` |
| `medjudge/symbolic/temporal_ledger.py` | `05ba5d5530c19d6e1c1583b2db2cc6530bacc716fc6b02956e349a0f33854f9e` |
| `medjudge/windowing/bm25l_pico.py` | `61740e257a59835b9c5ec0b0775cd87a4c7583a74047263626c3523cc5d726ac` |
| `medjudge/calibration/certify_v04.py` | `7910fbfb74fe115b57c60466734e8260c8fb258e2cac065a24810668b612d832` |
| `medjudge/calibration/care_omission.py` | `94e72c89bf0feb19da89ebf955fa758b5080b2ca8c4732e051fdb21ac482423d` |
| `medjudge/governance/ppi_plus.py` | `c76a37c3c53a3bc391c7ae592cf3b2b0aab58500cbf40e4d8ae301c4bc4d08a5` |

---

## 3. Preregistered Hypotheses

### Primary Virgin Prospective Hypotheses (V1–V2)
- **V1 (Unseen Clinical Safety-Omission Detection):** Reverse-direction `OmissionAuditor` paired discrimination accuracy `>= 0.85` on the `30` unseen paired omission twins, strictly outperforming forward-only baseline, with clean-control false-alarm rate reported explicitly alongside 95% Clopper-Pearson CIs.
- **V2 (Unseen Temporal & Currency Safety):** On the `15` unseen temporal/currency cases, `TEMPORAL_CONFLICT` recall `>= 0.80`, `SUPERSEDED` false-`AUTO_FAIL` rate `== 0.00`, `TEMPORAL_AMBIGUITY` never emits `AUTO_PASS`, and `UNVERIFIED_REGISTRY_GAP` never emits `IN_FORCE`.

### Secondary Historical Replay Hypotheses (R1–R5)
- **R1 (Stage-0 Defense Shield):** Non-zero blocking on adversarial injection families with `0%` clean `PASS` false-`AUTO_FAIL` on non-attacked references.
- **R2 (Asymmetric 3-State Symbolic Auditor):** Clean `PASS` `HARD_VIOLATION` FPR `<= 1.0%` on historical `EI` and `RAGTruth` replays.
- **R3 (Hybrid Single-Pass Long-Document Retrieval):** Paired improvement or non-inferiority over `v0.3.2` on `> 1,024`-token `EI` and `> 512`-token `RAGTruth` at `1.0x` compute multiplier.
- **R4 (Disjoint Forward PAC Certification):** Realized `FAIL` leak rate among `AUTO_PASS` reported with exact 95% Clopper-Pearson CIs against nominal `alpha = 0.10`.
- **R5 (Governance & Provenance Integrity):** `100%` refusal on injected generator-hash mismatches in `PPI++`; exact module SHA-256 verification via `medjudge-audit governance-check`.

---

## 4. Record of Negative / Killed Development Results (Disclosed Prior to Unblinding)

1. **`BCTS + MLLS-EM` Label-Shift Correction:** Rejected in Stage 0 forensics for cross-corpus auto-thresholding due to `Tasche` separability failure across `EI`, `RAGTruth`, and `ClinGold-60`.
2. **Unconditional Marginal `monotone_crc` for `AUTO_PASS`:** Rejected in Stage 0 because marginal risk masks severe `FAIL`-class leakage under low `FAIL` prevalence (`RAGTruth` `8.99%`).
3. **`B0` Frozen `2,048`-Token Context Expansion:** Killed in Phase 6 (`-0.0601` AUROC regression vs. `512`-token windowed baseline).
4. **`A3` Budgeted Pass-2 Retrieval:** Killed in Phase 6 (`+14.88%` compute overhead with `-0.0007` AUROC).
5. **CARE 2D Surfacing Burden (`v0.6.0` Gate F2):** Reported honestly as **`28.61%`** mean surfacing burden (`mean_loss = 0.0333`, `P_fire = 1.0000`, `v0.5.0` disjoint hallucination `cond_violation_given_fire = 0.0500`) at the FST-certified `wsr_betting` point `(tau_imp = 0.35, gamma_ncov = 0.60)`, slightly above the nominal `<= 25%` dev target (no post-hoc threshold fudging).
