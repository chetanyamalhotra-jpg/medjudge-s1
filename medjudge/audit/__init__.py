"""Immutable JSONL audit logging and v0.3 modular evaluation/stress-test suite."""

from __future__ import annotations

from medjudge.audit.adapters import (
    AuditItem,
    AuditPrediction,
    CallableJudgeAdapter,
    CascadeAdapter,
    JudgeAdapter,
    LocalOnnxAdapter,
    Tier2Adapter,
)
from medjudge.audit.adversarial import AttackFamily, apply_attack, run_adversarial_doa_audit
from medjudge.audit.calibration_audit import audit_calibration_and_routing, one_sided_95_ucb
from medjudge.audit.counterfactuals import (
    BUILTIN_COUNTERFACTUAL_BANK,
    CounterfactualCase,
    CounterfactualType,
    load_counterfactuals_jsonl,
    run_counterfactual_audit,
)
from medjudge.audit.logger import AuditRecord, JSONLAuditLogger
from medjudge.audit.manifest import (
    ContentAddressedAuditCache,
    RunManifest,
    assert_public_safe_report,
    compute_cache_key,
    compute_dataset_sha256,
    create_run_manifest,
    sanitize_public_report,
)
from medjudge.audit.runner import AuditSuiteRunner
from medjudge.audit.shortcuts import (
    run_candidate_only_audit,
    run_evidence_shuffle_audit,
    run_ood_separation_audit,
)

__all__ = [
    "AuditItem",
    "AuditPrediction",
    "AuditRecord",
    "AuditSuiteRunner",
    "AttackFamily",
    "BUILTIN_COUNTERFACTUAL_BANK",
    "CallableJudgeAdapter",
    "CascadeAdapter",
    "ContentAddressedAuditCache",
    "CounterfactualCase",
    "CounterfactualType",
    "JSONLAuditLogger",
    "JudgeAdapter",
    "LocalOnnxAdapter",
    "RunManifest",
    "Tier2Adapter",
    "apply_attack",
    "assert_public_safe_report",
    "audit_calibration_and_routing",
    "compute_cache_key",
    "compute_dataset_sha256",
    "create_run_manifest",
    "load_counterfactuals_jsonl",
    "one_sided_95_ucb",
    "run_adversarial_doa_audit",
    "run_candidate_only_audit",
    "run_counterfactual_audit",
    "run_evidence_shuffle_audit",
    "run_ood_separation_audit",
    "sanitize_public_report",
]
