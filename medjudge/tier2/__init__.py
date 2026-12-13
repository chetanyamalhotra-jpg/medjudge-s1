"""Tier 2 BYOK OpenAI-compatible async frontier LLM-as-a-Judge."""

from __future__ import annotations

from medjudge.tier2.canary import (
    CanaryReport,
    Tier2CanaryError,
    run_tier2_canary,
    run_tier2_canary_async,
)
from medjudge.tier2.canary_data import CANARY_SENTINELS, CanarySentinel
from medjudge.tier2.client import (
    OpenAICompatibleJudgeClient,
    Tier2AuthError,
    Tier2Config,
    Tier2JudgeError,
    Tier2Protocol,
    Tier2ResponseError,
    Tier2RetryExhaustedError,
)
from medjudge.tier2.prompts import (
    TIER2_PROMPT_VERSION,
    build_tier2_judge_messages,
    parse_tier2_json_response,
)

__all__ = [
    "CANARY_SENTINELS",
    "CanaryReport",
    "CanarySentinel",
    "OpenAICompatibleJudgeClient",
    "TIER2_PROMPT_VERSION",
    "Tier2AuthError",
    "Tier2CanaryError",
    "Tier2Config",
    "Tier2JudgeError",
    "Tier2Protocol",
    "Tier2ResponseError",
    "Tier2RetryExhaustedError",
    "build_tier2_judge_messages",
    "parse_tier2_json_response",
    "run_tier2_canary",
    "run_tier2_canary_async",
]
