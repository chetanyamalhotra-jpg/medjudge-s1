"""Offline tests for CascadeAdapter dry-run, RunManifest, caching, OOD AUROC, and CLI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from medjudge.audit.adapters import (
    AuditItem,
    AuditPrediction,
    CallableJudgeAdapter,
    CascadeAdapter,
    LocalOnnxAdapter,
)
from medjudge.audit.calibration_audit import audit_calibration_and_routing
from medjudge.audit.cli import main as audit_cli_main
from medjudge.audit.manifest import (
    ContentAddressedAuditCache,
    assert_public_safe_report,
    compute_cache_key,
    compute_dataset_sha256,
    create_run_manifest,
)
from medjudge.audit.runner import AuditSuiteRunner
from medjudge.audit.shortcuts import run_ood_separation_audit
from medjudge.schemas.models import (
    ClinicalArtifact,
    EvalTier,
    GradeDecision,
    RubricCriterion,
    Verdict,
)
from medjudge.slicers.pinned_header import SlicedInput


class _StubTier1:
    onnx_model_path = Path("stub_fp32.onnx")

    def __init__(self) -> None:
        self.manifest = type("M", (), {"temperature": 1.312536})()

    def count_input_tokens(
        self, criterion: RubricCriterion, artifact: ClinicalArtifact, sliced_input: SlicedInput
    ) -> int:
        return 1100 if "LONG_TEXT" in artifact.reference_context else 300

    def predict(
        self, criterion: RubricCriterion, artifact: ClinicalArtifact, sliced_input: SlicedInput
    ) -> GradeDecision:
        if "HIGH_PASS" in artifact.candidate_response:
            probs = {"PASS": 0.99, "FAIL": 0.005, "UNKNOWN": 0.005}
            verdict = Verdict.PASS
        else:
            probs = {"PASS": 0.55, "FAIL": 0.35, "UNKNOWN": 0.10}
            verdict = Verdict.PASS
        return GradeDecision(
            criterion_id=criterion.id,
            criterion_version=criterion.version,
            criterion_sha256=criterion.sha256,
            verdict=verdict,
            probabilities=probs,
            calibrated_confidence=max(probs.values()),
            tier_used=EvalTier.TIER1_LOCAL_ONNX,
            sufficiency=sliced_input.sufficiency,
        )


def test_cascade_adapter_dry_run_tracks_escalations_accurately() -> None:
    t1 = LocalOnnxAdapter(_StubTier1(), tau_pass=0.977, tau_fail=0.978, max_length=1024)
    cascade = CascadeAdapter(t1, tier2=None)
    items = [
        AuditItem(item_id="i1", reference_context="Short", candidate_response="HIGH_PASS claim", label=Verdict.PASS),
        AuditItem(item_id="i2", reference_context="Short", candidate_response="Uncertain claim", label=Verdict.FAIL),
        AuditItem(item_id="i3", reference_context="LONG_TEXT", candidate_response="HIGH_PASS claim", label=Verdict.PASS),
    ]
    preds = cascade.predict_batch(items)
    assert cascade.last_routing_counts == {
        "local_accepted": 1,
        "escalated_confidence": 1,
        "escalated_length": 1,
        "escalated_ood": 0,
        "total_escalated": 2,
    }
    assert preds[0].accepted_local is True and preds[0].verdict == Verdict.PASS
    assert preds[1].accepted_local is False and preds[1].route_state == "escalated_confidence" and preds[1].verdict == Verdict.UNKNOWN
    assert preds[2].accepted_local is False and preds[2].route_state == "escalated_length" and preds[2].verdict == Verdict.UNKNOWN

    cal_summary = audit_calibration_and_routing(items, preds, tau_pass=0.977, tau_fail=0.978)
    assert cal_summary["local_accepted_subset"]["n_accepted"] == 1
    assert cal_summary["escalated_subset"]["n_escalated_confidence"] == 1
    assert cal_summary["escalated_subset"]["n_escalated_length"] == 1
    assert "small_n_accepted_lt_30" in cal_summary["fragility_flags"]


def test_cache_manifest_immutability_and_public_safe_scrubber(tmp_path: Path) -> None:
    items = [AuditItem(item_id="a1", reference_context="ctx", candidate_response="ans")]
    ds_sha = compute_dataset_sha256(items)
    key = compute_cache_key(ds_sha, "fp1", "0.3.0")
    cache = ContentAddressedAuditCache(tmp_path / "cache")

    assert cache.get(key) is None
    assert cache.misses == 1
    preds = [AuditPrediction(item_id="a1", verdict=Verdict.PASS, served_model="mock-m1")]
    cache.put(key, preds)
    loaded = cache.get(key)
    assert loaded is not None and loaded[0].verdict == Verdict.PASS
    assert cache.hits == 1

    manifest = create_run_manifest(
        dataset_sha256=ds_sha,
        adapter_name="mock",
        adapter_fingerprint="fp1",
        served_models=["mock-m1"],
        canary_passed=True,
    )
    with pytest.raises(ValidationError):
        manifest.canary_passed = False  # type: ignore[misc]

    with pytest.raises(ValueError, match="forbidden key"):
        assert_public_safe_report({"results": {"source_abstract": "leak"}})
    with pytest.raises(ValueError, match="secret pattern"):
        assert_public_safe_report({"meta": "token=sk-1234567890abcdef1234"})


def test_ood_separation_audit_energy_and_runner_cli(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    id_logits = rng.normal(loc=[4.0, -2.0, -2.0], scale=0.4, size=(40, 3))
    ood_logits = rng.normal(loc=[0.1, 0.0, -0.1], scale=0.3, size=(40, 3))
    res = run_ood_separation_audit(id_logits, ood_logits, temperature=1.312536, n_boot=100)
    assert res["auroc_max_prob"]["auroc"] > 0.95
    assert res["auroc_neg_entropy"]["auroc"] > 0.95
    assert res["auroc_energy_score"]["auroc"] > 0.95

    def _fn(item: AuditItem) -> AuditPrediction:
        v = item.label if item.label is not None else Verdict.PASS
        return AuditPrediction(item_id=item.item_id, verdict=v, accepted_local=True, served_model="mock")

    adapter = CallableJudgeAdapter(_fn, name="oracle_mock")
    runner = AuditSuiteRunner(adapter, cache_dir=tmp_path / "rcache", run_canary_preflight=True)
    report = runner.run(
        ["canary", "counterfactuals"],
        output_path=tmp_path / "audit_out.json",
    )
    assert report["manifest"]["canary_passed"] is True
    assert report["manifest"]["torch_imported_during_eval"] is False
    assert (tmp_path / "audit_out.json").exists()

    with pytest.raises(SystemExit) as exc_info:
        audit_cli_main(["--help"])
    assert exc_info.value.code == 0
