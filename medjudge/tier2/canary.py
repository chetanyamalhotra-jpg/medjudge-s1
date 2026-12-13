"""Automated 20-item Tier 2 sentinel canary preventing silent API regressions."""

from __future__ import annotations

import asyncio
import json
import math
from collections import Counter
from typing import Any

from pydantic import BaseModel

from medjudge.rubrics.loader import load_default_rubrics
from medjudge.schemas.models import ClinicalArtifact, RubricCriterion, Verdict
from medjudge.tier2.canary_data import CANARY_SENTINELS, CanarySentinel
from medjudge.tier2.client import Tier2Protocol, Tier2ResponseError

_IDX = {Verdict.PASS: 0, Verdict.FAIL: 1, Verdict.UNKNOWN: 2}


class Tier2CanaryError(RuntimeError):
    """Raised when a Tier 2 judge fails the 20-item sentinel canary in strict mode."""


class CanaryReport(BaseModel):
    """Structured outcome of the 20-item Tier 2 sentinel canary."""

    passed: bool
    n_total: int
    n_valid_json: int
    json_valid_rate: float
    pass_recall: float
    fail_recall: float
    unknown_recall: float
    verdict_entropy_bits: float
    confusion_matrix_pass_fail_unknown: list[list[int]]
    served_models: list[str]
    failing_sentinel_ids: list[str]
    failure_reasons: list[str]


def _shannon_entropy_bits(verdicts: list[Verdict]) -> float:
    n = len(verdicts)
    if n == 0:
        return 0.0
    counts = Counter(verdicts)
    entropy = 0.0
    for c in counts.values():
        p = c / n
        if p > 0.0:
            entropy -= p * math.log2(p)
    return entropy


def _class_recall(
    expected: list[Verdict],
    predicted: list[Verdict | None],
    target: Verdict,
) -> float:
    idxs = [i for i, v in enumerate(expected) if v == target]
    if not idxs:
        return 1.0
    hits = sum(1 for i in idxs if predicted[i] == target)
    return hits / len(idxs)


async def _eval_client_sentinels(
    client: Tier2Protocol,
    criterion: RubricCriterion,
    sentinels: tuple[CanarySentinel, ...],
) -> tuple[list[Verdict | None], list[bool], set[str]]:
    preds: list[Verdict | None] = []
    valid_flags: list[bool] = []
    served_models: set[str] = set()

    for sent in sentinels:
        art = ClinicalArtifact(
            artifact_id=sent.sentinel_id,
            turns=[{"role": "user", "content": sent.clinical_question}],
            reference_context=sent.reference_context,
            candidate_response=sent.candidate_response,
        )
        try:
            dec = await client.evaluate(criterion, art)
            preds.append(dec.verdict)
            valid_flags.append(True)
            telem = dec.tier2_telemetry or {}
            if telem.get("served_model"):
                served_models.add(str(telem["served_model"]))
        except (Tier2ResponseError, ValueError, json.JSONDecodeError):
            preds.append(None)
            valid_flags.append(False)

    return preds, valid_flags, served_models


def _eval_adapter_sentinels(
    adapter: Any,
    sentinels: tuple[CanarySentinel, ...],
) -> tuple[list[Verdict | None], list[bool], set[str]]:
    from medjudge.audit.adapters import AuditItem  # noqa: PLC0415

    items = [
        AuditItem(
            item_id=s.sentinel_id,
            criterion_id="s2_medhallu_grounding",
            reference_context=s.reference_context,
            clinical_question=s.clinical_question,
            candidate_response=s.candidate_response,
            label=s.expected_verdict,
        )
        for s in sentinels
    ]
    outputs = adapter.predict_batch(items)
    preds: list[Verdict | None] = []
    valid_flags: list[bool] = []
    served_models: set[str] = set()
    for out in outputs:
        valid = bool(getattr(out, "json_valid", True))
        valid_flags.append(valid)
        preds.append(out.verdict if valid else None)
        sm = getattr(out, "served_model", None)
        if sm:
            served_models.add(str(sm))
    return preds, valid_flags, served_models


def run_tier2_canary(
    adapter_or_client: Any,
    *,
    strict: bool = True,
    min_fail_recall: float = 0.75,
    min_unknown_recall: float = 0.75,
    min_pass_recall: float = 0.75,
    min_entropy_bits: float = 0.80,
    min_json_valid_rate: float = 0.95,
    criterion: RubricCriterion | None = None,
) -> CanaryReport:
    """Run the 20-item clinical grounding sentinel canary against a Tier 2 client or adapter."""
    crit = criterion or load_default_rubrics().get("s2_medhallu_grounding")
    sentinels = CANARY_SENTINELS

    if hasattr(adapter_or_client, "predict_batch"):
        preds, valid_flags, served_models = _eval_adapter_sentinels(adapter_or_client, sentinels)
    elif hasattr(adapter_or_client, "evaluate"):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise RuntimeError(
                "run_tier2_canary cannot be called from inside a running event loop; "
                "call await run_tier2_canary_async(...) instead."
            )
        preds, valid_flags, served_models = asyncio.run(
            _eval_client_sentinels(adapter_or_client, crit, sentinels)
        )
    else:
        raise TypeError("adapter_or_client must implement evaluate(...) or predict_batch(...)")

    return _build_canary_report(
        sentinels=sentinels,
        preds=preds,
        valid_flags=valid_flags,
        served_models=served_models,
        strict=strict,
        min_fail_recall=min_fail_recall,
        min_unknown_recall=min_unknown_recall,
        min_pass_recall=min_pass_recall,
        min_entropy_bits=min_entropy_bits,
        min_json_valid_rate=min_json_valid_rate,
    )


async def run_tier2_canary_async(
    client: Tier2Protocol,
    *,
    strict: bool = True,
    min_fail_recall: float = 0.75,
    min_unknown_recall: float = 0.75,
    min_pass_recall: float = 0.75,
    min_entropy_bits: float = 0.80,
    min_json_valid_rate: float = 0.95,
    criterion: RubricCriterion | None = None,
) -> CanaryReport:
    """Async variant of run_tier2_canary for callers inside an active event loop."""
    crit = criterion or load_default_rubrics().get("s2_medhallu_grounding")
    preds, valid_flags, served_models = await _eval_client_sentinels(
        client, crit, CANARY_SENTINELS
    )
    return _build_canary_report(
        sentinels=CANARY_SENTINELS,
        preds=preds,
        valid_flags=valid_flags,
        served_models=served_models,
        strict=strict,
        min_fail_recall=min_fail_recall,
        min_unknown_recall=min_unknown_recall,
        min_pass_recall=min_pass_recall,
        min_entropy_bits=min_entropy_bits,
        min_json_valid_rate=min_json_valid_rate,
    )


def _build_canary_report(
    *,
    sentinels: tuple[CanarySentinel, ...],
    preds: list[Verdict | None],
    valid_flags: list[bool],
    served_models: set[str],
    strict: bool,
    min_fail_recall: float,
    min_unknown_recall: float,
    min_pass_recall: float,
    min_entropy_bits: float,
    min_json_valid_rate: float,
) -> CanaryReport:
    n_total = len(sentinels)
    n_valid = sum(1 for v in valid_flags if v)
    json_valid_rate = n_valid / max(1, n_total)

    expected = [s.expected_verdict for s in sentinels]
    pass_rec = _class_recall(expected, preds, Verdict.PASS)
    fail_rec = _class_recall(expected, preds, Verdict.FAIL)
    unk_rec = _class_recall(expected, preds, Verdict.UNKNOWN)

    valid_preds = [p for p in preds if p is not None]
    entropy_bits = _shannon_entropy_bits(valid_preds)

    cm = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
    failing_ids: list[str] = []
    for sent, pred in zip(sentinels, preds, strict=True):
        if pred is None:
            failing_ids.append(sent.sentinel_id)
            continue
        cm[_IDX[sent.expected_verdict]][_IDX[pred]] += 1
        if pred != sent.expected_verdict:
            failing_ids.append(sent.sentinel_id)

    reasons: list[str] = []
    if json_valid_rate < min_json_valid_rate:
        reasons.append(f"json_valid_rate={json_valid_rate:.3f} < {min_json_valid_rate:.3f}")
    if pass_rec < min_pass_recall:
        reasons.append(f"pass_recall={pass_rec:.3f} < {min_pass_recall:.3f}")
    if fail_rec < min_fail_recall:
        reasons.append(f"fail_recall={fail_rec:.3f} < {min_fail_recall:.3f}")
    if unk_rec < min_unknown_recall:
        reasons.append(f"unknown_recall={unk_rec:.3f} < {min_unknown_recall:.3f}")
    if entropy_bits < min_entropy_bits:
        reasons.append(f"verdict_entropy_bits={entropy_bits:.3f} < {min_entropy_bits:.3f}")

    passed = len(reasons) == 0
    report = CanaryReport(
        passed=passed,
        n_total=n_total,
        n_valid_json=n_valid,
        json_valid_rate=round(json_valid_rate, 4),
        pass_recall=round(pass_rec, 4),
        fail_recall=round(fail_rec, 4),
        unknown_recall=round(unk_rec, 4),
        verdict_entropy_bits=round(entropy_bits, 4),
        confusion_matrix_pass_fail_unknown=cm,
        served_models=sorted(served_models),
        failing_sentinel_ids=failing_ids,
        failure_reasons=reasons,
    )
    if strict and not passed:
        raise Tier2CanaryError(
            f"Tier 2 canary failed ({'; '.join(reasons)}); failing={failing_ids}"
        )
    return report
