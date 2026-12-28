"""Regression tests for single-softmax scaling, v0.3.2 full Tier-2 escalation, and blocked policies."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from medjudge.audit import cli as audit_cli
from medjudge.audit.adapters import AuditItem, AuditPrediction, CascadeAdapter
from medjudge.schemas.models import Verdict
from medjudge.tier1 import runtime as tier1_runtime
from medjudge.tier1.calibration import apply_temperature, softmax


def test_apply_temperature_returns_sharp_single_softmax_probabilities() -> None:
    logits = np.array([[10.0, -5.0, -5.0], [-4.0, 9.0, -5.0]], dtype=np.float64)
    probs = apply_temperature(logits, 0.868752)
    assert np.allclose(probs.sum(axis=-1), 1.0, atol=1e-12)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    # Double softmax caps max prob at ~0.576117; single softmax must stay sharp.
    assert probs[0, 0] > 0.9999
    assert probs[1, 1] > 0.9999
    double_probs = softmax(probs)
    assert double_probs[0, 0] < 0.58


def test_cli_default_policy_and_no_v02_cutoffs() -> None:
    parser = audit_cli.build_parser()
    ev_args = parser.parse_args(["evaluate", "--reference", "r", "--candidate", "c"])
    assert ev_args.policy == "v0.3.2"
    assert ev_args.policy_bundle is None
    assert ev_args.temperature == pytest.approx(0.868752)
    assert ev_args.tau_pass is None
    assert ev_args.tau_fail is None
    for cmd in ("canary", "counterfactuals", "adversarial", "shortcuts", "calibration", "all"):
        args = parser.parse_args([cmd])
        assert args.policy == "v0.3.2"
        assert args.temperature == pytest.approx(0.868752)
        assert args.tau_pass is None
        assert args.tau_fail is None

    cli_source = Path("medjudge/audit/cli.py").read_text(encoding="utf-8")
    for v02_val in ("1.312536", "0.977", "0.978"):
        assert v02_val not in cli_source, f"v0.2.0 value {v02_val} must not appear in CLI"


def test_cli_evaluate_v032_single_softmax_and_escalates_even_with_tau_and_dry_run(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: Any,
) -> None:
    class _FakeTier1ONNXClassifier:
        def __init__(self, **_kwargs: Any) -> None:
            self.tokenizer = None

        def predict_logits(self, _ref: str, _cand: str) -> np.ndarray:
            return np.array([10.0, -5.0, -5.0], dtype=np.float64)

    monkeypatch.setattr(tier1_runtime, "Tier1ONNXClassifier", _FakeTier1ONNXClassifier)

    rc = audit_cli.main(
        [
            "evaluate",
            "--onnx-model",
            str(tmp_path / "fake.onnx"),
            "--tau-pass",
            "0.50",
            "--tau-fail",
            "0.50",
            "--dry-run",
            "--reference",
            "Intervention lowered LDL from 140 to 90 mg/dL compared with placebo.",
            "--candidate",
            "Intervention lowered LDL compared with placebo.",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert "disabled under policy 'v0.3.2'" in captured.err
    payload = json.loads(captured.out)
    assert payload["policy_version"] == "v0.3.2"
    assert payload["verdict"] == "UNKNOWN"
    assert payload["routed_verdict"] == "ESCALATE"
    assert payload["escalated"] is True
    assert payload["accepted_local"] is False
    assert payload["escalation_reason"] == "v0.3.2_certified_abstention_0pct"
    assert payload["tier1_diagnostic"]["p_pass"] > 0.9999


def test_cli_evaluate_v032_sends_to_tier2_even_with_tau_flags(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: Any,
) -> None:
    class _FakeTier1ONNXClassifier:
        def __init__(self, **_kwargs: Any) -> None:
            self.tokenizer = None

        def predict_logits(self, _ref: str, _cand: str) -> np.ndarray:
            return np.array([10.0, -5.0, -5.0], dtype=np.float64)

    t2_seen: list[AuditItem] = []

    class _FakeTier2:
        def predict_batch(self, items: list[AuditItem]) -> list[AuditPrediction]:
            t2_seen.extend(items)
            return [
                AuditPrediction(
                    item_id=it.item_id,
                    verdict=Verdict.FAIL,
                    served_model="mock-tier2",
                )
                for it in items
            ]

    monkeypatch.setattr(tier1_runtime, "Tier1ONNXClassifier", _FakeTier1ONNXClassifier)
    monkeypatch.setattr(audit_cli, "_build_tier2_adapter", lambda _args: _FakeTier2())

    rc = audit_cli.main(
        [
            "evaluate",
            "--onnx-model",
            str(tmp_path / "fake.onnx"),
            "--tau-pass",
            "0.10",
            "--tau-fail",
            "0.10",
            "--reference",
            "Ref.",
            "--candidate",
            "Cand.",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert "disabled under policy 'v0.3.2'" in captured.err
    assert len(t2_seen) == 1
    payload = json.loads(captured.out)
    assert payload["verdict"] == "FAIL"
    assert payload["tier_used"] == "tier2"
    assert payload["escalated"] is True
    assert payload["accepted_local"] is False
    assert payload["served_model"] == "mock-tier2"
    assert payload["tier1_diagnostic"]["p_pass"] > 0.9999


@pytest.mark.parametrize("windowed", [False, True])
def test_cli_build_adapter_v032_escalates_every_item_even_with_tau_or_dry_run(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    windowed: bool,
    capsys: Any,
) -> None:
    class _StubTok:
        def count_tokens(self, text: str, text_pair: str | None = None) -> int:
            return len(text.split()) + (len(text_pair.split()) if text_pair else 0) + 3

    class _FakeTier1ONNXClassifier:
        def __init__(self, **_kwargs: Any) -> None:
            self.tokenizer = _StubTok()
            self.manifest = type("M", (), {"temperature": 0.868752})()
            self.onnx_model_path = tmp_path / "fake.onnx"

        def predict_logits(self, _ref: str, _cand: str) -> np.ndarray:
            return np.array([10.0, -5.0, -5.0], dtype=np.float64)

        def predict(self, _criterion: Any, _art: Any, _sliced: Any) -> Any:
            return type(
                "Dec",
                (),
                {
                    "verdict": Verdict.PASS,
                    "probabilities": {"PASS": 0.9999, "FAIL": 0.00005, "UNKNOWN": 0.00005},
                    "abstention_status": "none",
                    "latency_ms": 1.0,
                },
            )()

        def predict_logits_batch(
            self, pairs: list[tuple[str, str]], max_length: int = 256
        ) -> np.ndarray:
            return np.tile(np.array([[10.0, -5.0, -5.0]], dtype=np.float64), (len(pairs), 1))

    items = [
        AuditItem(
            item_id="i1",
            reference_context="Aspirin reduced risk versus placebo.",
            candidate_response="Aspirin reduced risk.",
        ),
        AuditItem(
            item_id="i2",
            reference_context="Drug A increased mortality versus control.",
            candidate_response="Drug A increased mortality.",
        ),
    ]
    monkeypatch.setattr(tier1_runtime, "Tier1ONNXClassifier", _FakeTier1ONNXClassifier)

    # Dry-run with aggressive --tau flags: 0 local accepts, all UNKNOWN/ESCALATE.
    parser = audit_cli.build_parser()
    argv_dry = [
        "canary",
        "--onnx-model",
        str(tmp_path / "fake.onnx"),
        "--tau-pass",
        "0.01",
        "--tau-fail",
        "0.01",
        "--dry-run",
    ]
    if windowed:
        argv_dry.append("--windowed")
    args_dry = parser.parse_args(argv_dry)
    adapter_dry = audit_cli._build_adapter(args_dry)
    assert isinstance(adapter_dry, CascadeAdapter)
    assert "disabled under policy 'v0.3.2'" in capsys.readouterr().err
    preds_dry = adapter_dry.predict_batch(items)
    assert adapter_dry.last_routing_counts["local_accepted"] == 0
    assert adapter_dry.last_routing_counts["total_escalated"] == 2
    assert all(p.verdict == Verdict.UNKNOWN for p in preds_dry)
    assert all(p.routed_verdict == "ESCALATE" for p in preds_dry)
    assert all(not p.accepted_local for p in preds_dry)

    # With Tier 2 configured and aggressive --tau flags: every item hits Tier 2.
    t2_seen: list[str] = []

    class _FakeTier2:
        name = "mock_t2"

        def fingerprint(self) -> str:
            return "mockt2"

        def predict_batch(self, batch: list[AuditItem]) -> list[AuditPrediction]:
            t2_seen.extend(it.item_id for it in batch)
            return [
                AuditPrediction(item_id=it.item_id, verdict=Verdict.FAIL, served_model="mock_t2")
                for it in batch
            ]

    monkeypatch.setattr(audit_cli, "_build_tier2_adapter", lambda _args: _FakeTier2())
    args_live = parser.parse_args(
        [
            "adversarial",
            "--onnx-model",
            str(tmp_path / "fake.onnx"),
            "--tau-pass",
            "0.01",
            "--tau-fail",
            "0.01",
            "--provider",
            "openai",
        ]
        + (["--windowed"] if windowed else [])
    )
    adapter_live = audit_cli._build_adapter(args_live)
    preds_live = adapter_live.predict_batch(items)
    assert t2_seen == ["i1", "i2"]
    assert all(p.verdict == Verdict.FAIL for p in preds_live)
    assert all(not p.accepted_local for p in preds_live)


@pytest.mark.parametrize("policy", ["v0.4.0", "v0.5.0", "v0.6.0", "v0.7.0", "v1.0.0-rc1"])
def test_cli_blocks_v04_to_v10_policies(policy: str, capsys: Any) -> None:
    rc_ev = audit_cli.main(
        [
            "evaluate",
            "--policy",
            policy,
            "--reference",
            "Administer drug 50 mcg.",
            "--candidate",
            "Give drug 50 mg.",
        ]
    )
    assert rc_ev == 2
    err_ev = capsys.readouterr().err
    assert "invalid, pending rerun" in err_ev.lower()
    assert policy in err_ev

    rc_can = audit_cli.main(["canary", "--policy", policy])
    assert rc_can == 2
    err_can = capsys.readouterr().err
    assert "invalid, pending rerun" in err_can.lower()
    assert policy in err_can


def test_no_double_softmax_in_medjudge_package() -> None:
    pattern = re.compile(r"softmax\s*\(\s*apply_temperature\s*\(")
    offenders: list[str] = []
    for py_file in Path("medjudge").rglob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        if pattern.search(text):
            offenders.append(str(py_file))
    assert offenders == [], f"Double-softmax call found in medjudge/: {offenders}"
