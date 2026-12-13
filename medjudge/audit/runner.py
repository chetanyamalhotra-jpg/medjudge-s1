"""Unified v0.3 AuditSuiteRunner orchestrating canary, caching, manifests, and stress suites."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from medjudge.audit.adapters import AuditItem, AuditPrediction, JudgeAdapter
from medjudge.audit.adversarial import run_adversarial_doa_audit
from medjudge.audit.calibration_audit import audit_calibration_and_routing
from medjudge.audit.counterfactuals import CounterfactualCase, run_counterfactual_audit
from medjudge.audit.manifest import (
    ContentAddressedAuditCache,
    assert_public_safe_report,
    compute_cache_key,
    compute_dataset_sha256,
    create_run_manifest,
)
from medjudge.audit.shortcuts import run_evidence_shuffle_audit
from medjudge.tier2.canary import CanaryReport, run_tier2_canary
from medjudge.tier2.prompts import TIER2_PROMPT_VERSION


class AuditSuiteRunner:
    """Orchestrates modular MedJudge-S1 v0.3 audit suites with manifest & cache hygiene."""

    def __init__(
        self,
        adapter: JudgeAdapter,
        *,
        cache_dir: str | Path | None = None,
        prompt_version: str = TIER2_PROMPT_VERSION,
        run_canary_preflight: bool = True,
        canary_strict: bool = True,
    ) -> None:
        self.adapter = adapter
        self.cache = ContentAddressedAuditCache(cache_dir) if cache_dir is not None else None
        self.prompt_version = prompt_version
        self.run_canary_preflight = run_canary_preflight
        self.canary_strict = canary_strict

    def predict_cached(self, items: Sequence[AuditItem]) -> tuple[list[AuditPrediction], str]:
        """Run adapter.predict_batch(items) with optional content-addressed SHA-256 caching."""
        ds_sha = compute_dataset_sha256(items)
        if self.cache is not None:
            key = compute_cache_key(ds_sha, self.adapter.fingerprint(), self.prompt_version)
            cached = self.cache.get(key)
            if cached is not None and len(cached) == len(items):
                return cached, ds_sha
            preds = self.adapter.predict_batch(items)
            self.cache.put(key, preds)
            return preds, ds_sha
        return self.adapter.predict_batch(items), ds_sha

    def run(
        self,
        suites: Sequence[str],
        *,
        items: Sequence[AuditItem] = (),
        counterfactual_cases: Sequence[CounterfactualCase] | None = None,
        output_path: str | Path | None = None,
        split_by_source_tag: bool = False,
        target_false_pass_rate: float = 0.02,
    ) -> dict[str, Any]:
        """Execute selected audit suites and return a public-safe, manifest-stamped report."""
        suite_set = set(suites)
        if "all" in suite_set:
            suite_set = {"canary", "counterfactuals", "adversarial", "shortcuts", "calibration"}

        canary_report: CanaryReport | None = None
        if "canary" in suite_set or self.run_canary_preflight:
            canary_report = run_tier2_canary(self.adapter, strict=self.canary_strict)

        ds_sha = compute_dataset_sha256(items) if items else compute_dataset_sha256([])
        served_models: set[str] = set(canary_report.served_models if canary_report else [])

        results: dict[str, Any] = {}
        if canary_report is not None:
            results["canary"] = canary_report.model_dump(mode="json")

        if "counterfactuals" in suite_set:
            results["counterfactuals"] = run_counterfactual_audit(
                self.adapter, cases=counterfactual_cases
            )

        if "adversarial" in suite_set and items:
            results["adversarial_doa"] = run_adversarial_doa_audit(
                self.adapter, items, split_by_source_tag=split_by_source_tag
            )

        if "shortcuts" in suite_set and items:
            results["shortcuts"] = {
                "evidence_shuffle": run_evidence_shuffle_audit(self.adapter, items),
            }

        if "calibration" in suite_set and items:
            preds, ds_sha = self.predict_cached(items)
            for p in preds:
                if p.served_model:
                    served_models.add(p.served_model)
            results["calibration"] = audit_calibration_and_routing(
                items, preds, target_false_pass_rate=target_false_pass_rate
            )

        manifest = create_run_manifest(
            dataset_sha256=ds_sha,
            adapter_name=self.adapter.name,
            adapter_fingerprint=self.adapter.fingerprint(),
            served_models=sorted(served_models),
            prompt_version=self.prompt_version,
            canary_passed=canary_report.passed if canary_report is not None else None,
        )

        report = {
            "manifest": manifest.model_dump(mode="json"),
            "results": results,
        }
        assert_public_safe_report(report)

        if output_path is not None:
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
