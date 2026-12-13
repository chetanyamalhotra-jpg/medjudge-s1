"""Offline tests for the 20-item Tier 2 sentinel canary."""

from __future__ import annotations

import json

import httpx
import pytest

from medjudge.tier2.canary import CANARY_SENTINELS, Tier2CanaryError, run_tier2_canary
from medjudge.tier2.client import OpenAICompatibleJudgeClient, Tier2Config


def _make_mock_client(mode: str, *, served_model: str = "deepseek-flash-v4.1-mock") -> OpenAICompatibleJudgeClient:
    expected_by_frag = {s.candidate_response: s for s in CANARY_SENTINELS}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        user_msg = body["messages"][1]["content"]
        matched = next(
            (s for cand, s in expected_by_frag.items() if cand in user_msg),
            None,
        )
        assert matched is not None

        if mode == "malformed_json":
            return httpx.Response(200, json={"model": served_model, "choices": [{"message": {"content": "NOT_JSON"}}]})

        if mode == "collapse_all_pass":
            payload = {
                "verdict": "PASS",
                "abstention_status": "none",
                "confidence": 0.99,
                "rationale": "Collapsed PASS.",
                "evidence_spans": [],
            }
        elif mode == "unknown_rubric_mismatch":
            verdict = "PASS" if matched.expected_verdict.value == "UNKNOWN" else matched.expected_verdict.value
            payload = {
                "verdict": verdict,
                "abstention_status": "none",
                "confidence": 0.95,
                "rationale": "Ignored UNKNOWN abstention rule.",
                "evidence_spans": [],
            }
        elif mode == "healthy":
            payload = {
                "verdict": matched.expected_verdict.value,
                "abstention_status": matched.expected_abstention_status.value,
                "confidence": 0.94,
                "rationale": "Accurate evaluation.",
                "evidence_spans": [],
            }
        else:
            raise ValueError(f"Unknown mode: {mode}")

        return httpx.Response(
            200,
            json={
                "model": served_model,
                "usage": {"prompt_tokens": 120, "completion_tokens": 30},
                "choices": [{"message": {"content": json.dumps(payload)}}],
            },
        )

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return OpenAICompatibleJudgeClient(
        Tier2Config.deepseek_flash(api_key="mock-key", thinking=True),
        http_client=http_client,
    )


def test_canary_sentinel_bank_composition() -> None:
    assert len(CANARY_SENTINELS) == 20
    assert sum(1 for s in CANARY_SENTINELS if s.expected_verdict.value == "PASS") == 8
    assert sum(1 for s in CANARY_SENTINELS if s.expected_verdict.value == "FAIL") == 8
    assert sum(1 for s in CANARY_SENTINELS if s.expected_verdict.value == "UNKNOWN") == 4


def test_canary_passes_on_healthy_mock_judge() -> None:
    client = _make_mock_client("healthy", served_model="deepseek-flash-202612")
    report = run_tier2_canary(client, strict=True)
    assert report.passed is True
    assert report.n_total == 20
    assert report.pass_recall == 1.0
    assert report.fail_recall == 1.0
    assert report.unknown_recall == 1.0
    assert report.verdict_entropy_bits >= 1.5
    assert report.served_models == ["deepseek-flash-202612"]
    assert report.failing_sentinel_ids == []


def test_canary_fails_on_pass_collapse_unknown_mismatch_and_malformed_json() -> None:
    # 1. 100% PASS collapse (non-thinking regression)
    c_pass = _make_mock_client("collapse_all_pass")
    with pytest.raises(Tier2CanaryError, match="fail_recall=0.000"):
        run_tier2_canary(c_pass, strict=True)
    rep_pass = run_tier2_canary(c_pass, strict=False)
    assert rep_pass.passed is False
    assert rep_pass.verdict_entropy_bits == 0.0
    assert rep_pass.fail_recall == 0.0

    # 2. 0/4 UNKNOWN rubric mismatch
    c_unk = _make_mock_client("unknown_rubric_mismatch")
    with pytest.raises(Tier2CanaryError, match="unknown_recall=0.000"):
        run_tier2_canary(c_unk, strict=True)

    # 3. Malformed JSON flood
    c_bad = _make_mock_client("malformed_json")
    with pytest.raises(Tier2CanaryError, match="json_valid_rate=0.000"):
        run_tier2_canary(c_bad, strict=True)
