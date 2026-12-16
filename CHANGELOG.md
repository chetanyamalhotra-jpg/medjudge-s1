# Changelog

All notable changes to `medjudge-s1` are documented in this file.

## [0.3.2] - Unreleased (Active Development)
- Warm-started windowed Stage-2 from full-103k WANLI checkpoint (`feat(v0.3.2)`).
- Added WANLI replay anti-forgetting training and fixed `HybridOodGate` ID FPR (`feat(v0.3.1)`).
- Added atomic 256-token windowing, vector+LTT calibration, energy/Mahalanobis/Hybrid OOD gates, dual-output ONNX export, and modular `medjudge-audit` suite (`feat(v0.3)`).

## [0.2.0] - Confirmatory Release
- Completed locked post-OSF confirmatory evaluation (H1a–H4) across `Evidence Inference 2.0`, `RAGTruth`, `MEDEC-MS`, prompt-injection robustness, and prospective blinded clinician gold (`docs/CONFIRMATORY_RESULTS_v02.md`).

## [0.1.0] - Initial Release
- Initial 4-tier BYOK medical evaluation harness with Tier 0 deterministic verifiers, Tier 1 INT8 ONNX `BioClinical-ModernBERT-base` classifier, Tier 2 async OpenAI-compatible judge, and `/v1/systemone` FastAPI adapter.
