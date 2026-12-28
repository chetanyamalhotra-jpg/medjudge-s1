# Pre-Evaluation Protocol Addendum — MedJudge-S1 v0.3.2

- **OSF Preregistration DOI:** `https://doi.org/10.17605/OSF.IO/JZDVN`
- **Original `v0.2.0` Preregistration Commit:** `d01c5518e79fbac11dd701eaa580d2460bbf9120`
- **Date Locked:** `2026-12-20` (prior to unblinding `v0.3.2` on any confirmatory holdout)
- **Frozen `v0.3.2` Source Commit:** `4c1c537ae2e07befef2e3e8676920c4f8874227a`

---

## 1. Frozen Artifact Checksums (No Retuning After This Point)

| Artifact | Path (gitignored if binary/gold) | SHA-256 |
| :--- | :--- | :--- |
| **Dual-Output FP32 ONNX (`v0.3.2`)** | `artifacts/v03_models/model_v032_fp32.onnx` | `3ce6596a96dbcc630b02d7e5386779fa12940b83a16ae8285e730fa6b501710e` |
| **Calibration Bundle (`v0.3.2`)** | `artifacts/v03_dev/v03_2_calibration_bundle.json` | `ffd07225c11a1998cf8b5ec250ba442a2805584da4afdb30a39647c4f0a5648f` |
| **Frozen H4 Clinician Gold Set (`n=60`)** | `data/gold/h4_provisional_gold_v02.jsonl` | `4733e467fad2053d308c52e31049f16ca27eb7c678288c4a91f47d728595664c` |

- **ONNX Parity Verification (`n=32`, CPU `batch_size=8, intra_op=4, inter_op=1`):** `outputs=["logits", "pooled_embedding"]`, `opset=17`, `max_abs_logit_diff=6.44e-06`, `max_abs_embedding_diff=7.87e-06`, `argmax_agreement=1.0`.

---

## 2. Locked Inference, Calibration & Routing Configuration

- **Adaptive Windowing:** `max_pair_tokens=512`, `top_k=6`, `passthrough_if_fits=True` (`medjudge/windowing/retriever.py`). Pairs fitting within `512` tokens pass through intact without dropping sentences; oversized references decompose candidate claims (`max_claims=6`) and pack top-6 BM25 + clinical-feature sentences within `512` tokens in original document order.
- **Calibration (`selected_calibrator = scalar_T`):** Temperature **`T = 0.868752`** fit strictly on natural `d_t_v03_2` (`n=1,465`).
- **Out-of-Distribution Gate (`HybridOodGate`):** Class-conditional shrunk Mahalanobis distance (`shrinkage=0.25`, 5-fold stratified OOF `quantile=0.98` cutoff fit on `d_t_v03_2` 768-dim penultimate embeddings) + deterministic `empty_reference_ood_guard` + `verbatim_copy_ood_guard` + candidate-coverage overlap guard (`min_jaccard=0.05`).
- **Primary Deployment Thresholds (Learn-Then-Test Conformal Risk Control):** Finite-sample fixed-sequence LTT with label-free power filtering (`effective_min_n = max(min_accepted, min_zero_n)`, `delta_conf=0.05`, `min_accepted=50`) on natural `d_tau_v03_2` (`n=2,193` pooled and `EI`-only) returned **Certified Abstention (`tau_pass = None`, `tau_fail = None`, `0.0%` local coverage)** at `alpha = 0.05, 0.03, 0.02`. No `min_n=1` fallback is permitted for the primary deployment readout.
- **Exploratory Secondary Readout:** Fixed top-confidence coverage slices (`10%`, `25%`, `50%`) are reported explicitly as exploratory (non-primary) risk–coverage curves on `RAGTruth` and `H3` DoA resilience only.

---

## 3. Unified `v0.3.0` Cross-Tier `UNKNOWN` Taxonomy Contract

All `v0.3.2` Tier 2 evaluations use the canonical `v0.3.0` prompt (`TIER2_PROMPT_VERSION = "0.3.0"`) with structured `abstention_status` (`"none" | "faithful_abstention" | "unsupported_speculation"`). Faithful refusals when required evidence is absent from the reference text deterministically normalize to **`verdict = "UNKNOWN"`** rather than `PASS` (resolving the `v0.2.0` Diagnostic A `12/12` rubric-vs.-leniency mismatch).

---

## 4. Mandatory Methodological Disclosures

1. **Shared Stage-1 `WANLI` Checkpoint Across Stage-2 Seeds:** Both `v0.3.2` Stage-2 seeds (`42` and `2026`, LoRA `r=16, alpha=32, lora_dropout=0.10`, `lr=5e-5`, `weight_decay=0.05`, `label_smoothing=0.05`, `2` epochs) initialized from the single full-103k Stage-1 `WANLI` checkpoint (`artifacts/v02_modernbert_wanli_nli`). Reported 2-seed variance (`dev_score = 0.8375 ± 0.0057`) reflects Stage-2 LoRA variance only.
2. **H4 `n=60` Prior Unblinding Disclosure:** `data/gold/h4_provisional_gold_v02.jsonl` (`n=60`, independently blinded labels by an independent physician (name withheld), `2026-12-13`: `35 PASS / 13 FAIL / 12 UNKNOWN`) was previously evaluated under `v0.2.0`. The `v0.3.2` H4 readout is therefore a **paired benchmark comparison on a previously unblinded gold set**, not a freshly blinded holdout. The `v0.2.0` 7-day washout intra-rater Cohen's kappa (`n=12`) remains pending.
3. **Same-Family Generator/Judge Limitation:** H4 candidate responses and Tier 2 judge calls both use the `deepseek-flash` family (`thinking: disabled` for generation; `thinking: enabled (high)` and `thinking: disabled` for evaluation).
4. **Zero Modification of `v0.2.0`:** All frozen `v0.2.0` artifacts (`artifacts/v02_confirmatory/*`, `docs/CONFIRMATORY_RESULTS_v02.md`, `docs/DEVIATIONS.md`, `docs/PREREG_ADDENDUM.md`) remain unchanged and preserved under tag `v0.2.0`.
