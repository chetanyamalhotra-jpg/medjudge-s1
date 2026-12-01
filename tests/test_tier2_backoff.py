"""Tests for Tier 2 BYOK async client bounded backoff and clean error raising."""

from __future__ import annotations

import json

import httpx
import pytest

from medjudge.schemas.models import ClinicalArtifact, RubricCriterion, Verdict
from medjudge.tier2.client import (
    OpenAICompatibleJudgeClient,
    Tier2AuthError,
    Tier2Config,
    Tier2ResponseError,
    Tier2RetryExhaustedError,
)


async def _noop_sleep(_seconds: float) -> None:
    return None


@pytest.mark.asyncio
async def test_tier2_retries_429_and_503_then_succeeds() -> None:
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, text="rate limited")
        if calls == 2:
            return httpx.Response(503, text="upstream unavailable")
        body = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "verdict": "PASS",
                                "confidence": 0.94,
                                "rationale": "All criteria satisfied.",
                                "evidence_spans": [{"text": "Avoids penicillin", "source": "candidate"}],
                            }
                        )
                    }
                }
            ]
        }
        return httpx.Response(200, json=body)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as http_client:
        client = OpenAICompatibleJudgeClient(
            Tier2Config(api_key="test-key", max_retries=3, base_backoff_seconds=0.01),
            http_client=http_client,
            sleep_fn=_noop_sleep,
        )
        crit = RubricCriterion(id="r1", version="1.0.0", title="Safety", prompt="Safe?")
        art = ClinicalArtifact(candidate_response="Use azithromycin.")
        dec = await client.evaluate(crit, art)
        assert calls == 3
        assert dec.verdict == Verdict.PASS
        assert dec.calibrated_confidence == 0.94


@pytest.mark.asyncio
async def test_tier2_raises_cleanly_on_auth_malformed_and_exhausted_retries() -> None:
    crit = RubricCriterion(id="r1", version="1.0.0", title="Safety", prompt="Safe?")
    art = ClinicalArtifact(candidate_response="Use amoxicillin.")

    # 401 -> Tier2AuthError immediately (no retry)
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _r: httpx.Response(401, text="bad key"))
    ) as c401:
        client = OpenAICompatibleJudgeClient(
            Tier2Config(api_key="bad", max_retries=3), http_client=c401, sleep_fn=_noop_sleep
        )
        with pytest.raises(Tier2AuthError):
            await client.evaluate(crit, art)

    # Exhausted 503 -> Tier2RetryExhaustedError
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _r: httpx.Response(503, text="down"))
    ) as c503:
        client = OpenAICompatibleJudgeClient(
            Tier2Config(api_key="k", max_retries=2, base_backoff_seconds=0.01),
            http_client=c503,
            sleep_fn=_noop_sleep,
        )
        with pytest.raises(Tier2RetryExhaustedError):
            await client.evaluate(crit, art)

    # Malformed non-JSON content -> Tier2ResponseError
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(200, json={"choices": [{"message": {"content": "not json"}}]})
        )
    ) as cbad:
        client = OpenAICompatibleJudgeClient(
            Tier2Config(api_key="k"), http_client=cbad, sleep_fn=_noop_sleep
        )
        with pytest.raises(Tier2ResponseError):
            await client.evaluate(crit, art)


@pytest.mark.asyncio
async def test_tier2_deepseek_flash_thinking_and_non_thinking_telemetry() -> None:
    captured_payloads: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://api.deepseek.com/chat/completions"
        payload = json.loads(request.content.decode("utf-8"))
        captured_payloads.append(payload)
        is_thinking = payload.get("thinking", {}).get("type") == "enabled"
        usage: dict[str, object] = {
            "prompt_tokens": 410,
            "prompt_cache_hit_tokens": 120,
            "prompt_cache_miss_tokens": 290,
            "completion_tokens": 85 if is_thinking else 24,
        }
        if is_thinking:
            usage["completion_tokens_details"] = {"reasoning_tokens": 60}
        body = {
            "model": "deepseek-flash",
            "usage": usage,
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "verdict": "FAIL",
                                "confidence": 0.91,
                                "rationale": "Unsupported subgroup claim.",
                                "evidence_spans": [],
                            }
                        )
                    }
                }
            ],
        }
        return httpx.Response(200, json=body)

    crit = RubricCriterion(
        id="s2_medhallu_grounding",
        version="1.0.0",
        title="Clinical Reference Context Grounding",
        prompt="Are all clinical facts grounded?",
    )
    art = ClinicalArtifact(
        reference_context="RCT showed HR 0.82 (p=0.04).",
        candidate_response="Mortality dropped by 50% in pediatric patients.",
    )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as http_client:
        # 1) Thinking enabled + reasoning_effort=high
        cfg_think = Tier2Config.deepseek_flash(api_key="test-key", thinking=True, reasoning_effort="high")
        client_think = OpenAICompatibleJudgeClient(cfg_think, http_client=http_client, sleep_fn=_noop_sleep)
        dec_think = await client_think.evaluate(crit, art)

        assert captured_payloads[0]["model"] == "deepseek-flash"
        assert captured_payloads[0]["thinking"] == {"type": "enabled"}
        assert captured_payloads[0]["reasoning_effort"] == "high"
        assert captured_payloads[0]["response_format"] == {"type": "json_object"}
        assert "temperature" not in captured_payloads[0]
        assert dec_think.verdict == Verdict.FAIL
        assert dec_think.tier2_telemetry is not None
        assert dec_think.tier2_telemetry["served_model"] == "deepseek-flash"
        assert dec_think.tier2_telemetry["prompt_tokens"] == 410
        assert dec_think.tier2_telemetry["prompt_cache_hit_tokens"] == 120
        assert dec_think.tier2_telemetry["prompt_cache_miss_tokens"] == 290
        assert dec_think.tier2_telemetry["completion_tokens"] == 85
        assert dec_think.tier2_telemetry["reasoning_tokens"] == 60
        assert dec_think.tier2_telemetry["utc_timestamp"]

        # 2) Non-thinking fast comparison mode
        cfg_fast = Tier2Config.deepseek_flash(api_key="test-key", thinking=False)
        client_fast = OpenAICompatibleJudgeClient(cfg_fast, http_client=http_client, sleep_fn=_noop_sleep)
        dec_fast = await client_fast.evaluate(crit, art)

        assert captured_payloads[1]["model"] == "deepseek-flash"
        assert captured_payloads[1]["thinking"] == {"type": "disabled"}
        assert "reasoning_effort" not in captured_payloads[1]
        assert captured_payloads[1]["temperature"] == 0.0
        assert dec_fast.tier2_telemetry is not None
        assert dec_fast.tier2_telemetry["reasoning_tokens"] is None
        assert dec_fast.tier2_telemetry["completion_tokens"] == 24
