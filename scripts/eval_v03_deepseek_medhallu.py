"""Step 3: Live DeepSeek v0.3.0 prompt benchmark on non-confirmatory MedHallu pqa_labeled (n=212)."""

from __future__ import annotations

import asyncio
import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np

from medjudge.audit.calibration_audit import one_sided_95_ucb
from medjudge.audit.manifest import assert_public_safe_report
from medjudge.rubrics.loader import load_default_rubrics
from medjudge.schemas.models import ClinicalArtifact, Verdict
from medjudge.tier2.canary import run_tier2_canary_async
from medjudge.tier2.client import OpenAICompatibleJudgeClient, Tier2Config, Tier2ResponseError
from medjudge.tier2.prompts import TIER2_PROMPT_VERSION

D_VAL_V1_PATH = Path("data/processed/d_val.jsonl")
CACHE_DIR = Path("artifacts/v03_dev/_deepseek_dev_cache")
OUT_PATH = Path("artifacts/v03_dev/deepseek_v03_medhallu_dev.json")

_V1_MH_RE = re.compile(
    r"\[REFERENCE_CONTEXT\]\s*Question:\s*(.*?)\nKnowledge:\s*(.*?)\n\n\[CANDIDATE_RESPONSE\]\n(.*)\Z",
    flags=re.DOTALL,
)
_IDX = {Verdict.PASS: 0, Verdict.FAIL: 1, Verdict.UNKNOWN: 2}


def _load_medhallu_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with D_VAL_V1_PATH.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            obj = json.loads(line)
            meta = obj.get("metadata") or {}
            if obj.get("dataset_name") != "medhallu" or meta.get("config") != "pqa_labeled":
                continue
            m = _V1_MH_RE.search(str(obj["text"]))
            if not m:
                continue
            rows.append(
                {
                    "record_id": str(obj["record_id"]),
                    "question": m.group(1).strip(),
                    "knowledge": m.group(2).strip(),
                    "candidate": m.group(3).strip(),
                    "label": Verdict(str(obj["label"]).upper()),
                }
            )
    return rows


async def _eval_mode(
    mode_name: str,
    cfg: Tier2Config,
    rows: list[dict[str, Any]],
    *,
    concurrency: int = 6,
) -> dict[str, Any]:
    cache_path = CACHE_DIR / f"{mode_name}_medhallu_n{len(rows)}.jsonl"
    cached: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                cached[str(rec["record_id"])] = rec

    missing = [r for r in rows if r["record_id"] not in cached]
    if missing:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        client = OpenAICompatibleJudgeClient(cfg)
        criterion = load_default_rubrics().get("s2_medhallu_grounding")
        sem = asyncio.Semaphore(concurrency)

        async def _one(row: dict[str, Any]) -> dict[str, Any]:
            art = ClinicalArtifact(
                artifact_id=row["record_id"],
                turns=[{"role": "user", "content": row["question"]}],
                reference_context=row["knowledge"],
                candidate_response=row["candidate"],
            )
            async with sem:
                try:
                    dec = await client.evaluate(criterion, art)
                    telem = dec.tier2_telemetry or {}
                    return {
                        "record_id": row["record_id"],
                        "label": row["label"].value,
                        "pred": dec.verdict.value,
                        "abstention_status": dec.abstention_status.value,
                        "json_valid": True,
                        "served_model": telem.get("served_model"),
                        "latency_ms": float(telem.get("latency_ms") or dec.latency_ms or 0.0),
                        "prompt_tokens": int(telem.get("prompt_tokens") or 0),
                        "prompt_cache_hit_tokens": int(telem.get("prompt_cache_hit_tokens") or 0),
                        "prompt_cache_miss_tokens": int(telem.get("prompt_cache_miss_tokens") or 0),
                        "completion_tokens": int(telem.get("completion_tokens") or 0),
                        "reasoning_tokens": int(telem.get("reasoning_tokens") or 0),
                    }
                except (Tier2ResponseError, ValueError, json.JSONDecodeError):
                    return {
                        "record_id": row["record_id"],
                        "label": row["label"].value,
                        "pred": "UNKNOWN",
                        "abstention_status": "none",
                        "json_valid": False,
                        "served_model": cfg.model,
                        "latency_ms": 0.0,
                        "prompt_tokens": 0,
                        "prompt_cache_hit_tokens": 0,
                        "prompt_cache_miss_tokens": 0,
                        "completion_tokens": 0,
                        "reasoning_tokens": 0,
                    }

        new_recs = await asyncio.gather(*(_one(r) for r in missing))
        with cache_path.open("a", encoding="utf-8") as fh:
            for rec in new_recs:
                cached[str(rec["record_id"])] = rec
                fh.write(json.dumps(rec) + "\n")

    ordered = [cached[r["record_id"]] for r in rows]
    cm = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
    for rec in ordered:
        cm[_IDX[Verdict(rec["label"])]][_IDX[Verdict(rec["pred"])]] += 1

    n = len(ordered)
    n_pass_true = sum(cm[0])
    n_fail_true = sum(cm[1])
    n_unk_true = sum(cm[2])
    maj_baseline = max(n_pass_true, n_fail_true, n_unk_true) / max(1, n)
    acc = (cm[0][0] + cm[1][1] + cm[2][2]) / max(1, n)

    n_pred_pass = cm[0][0] + cm[1][0] + cm[2][0]
    fp_fail_in_pass = cm[1][0]
    fp_nonpass_in_pass = cm[1][0] + cm[2][0]
    fail_pred_tot = cm[0][1] + cm[1][1] + cm[2][1]
    fail_rec = cm[1][1] / max(1, n_fail_true)
    fail_prec = cm[1][1] / max(1, fail_pred_tot) if fail_pred_tot else 0.0

    lats = [float(r["latency_ms"]) for r in ordered if r["latency_ms"] > 0]
    p_tok = sum(int(r["prompt_tokens"]) for r in ordered)
    h_tok = sum(int(r["prompt_cache_hit_tokens"]) for r in ordered)
    m_tok = sum(int(r["prompt_cache_miss_tokens"]) for r in ordered)
    c_tok = sum(int(r["completion_tokens"]) for r in ordered)
    r_tok = sum(int(r["reasoning_tokens"]) for r in ordered)
    off_usd = (m_tok * 0.15 + h_tok * 0.003 + c_tok * 0.60) / 1_000_000.0
    peak_usd = (m_tok * 0.30 + h_tok * 0.006 + c_tok * 1.20) / 1_000_000.0

    return {
        "mode": mode_name,
        "served_models": sorted({str(r["served_model"]) for r in ordered if r.get("served_model")}),
        "n_total": n,
        "json_valid_rate": round(sum(1 for r in ordered if r["json_valid"]) / max(1, n), 4),
        "confusion_matrix_pass_fail_unknown": cm,
        "accuracy": round(acc, 4),
        "majority_baseline": round(maj_baseline, 4),
        "fail_recall": round(fail_rec, 4),
        "fail_precision": round(fail_prec, 4),
        "unknown_pred_rate": round((cm[0][2] + cm[1][2] + cm[2][2]) / max(1, n), 4),
        "n_predicted_pass": n_pred_pass,
        "false_pass_fail_only": {
            "count": fp_fail_in_pass,
            "rate": round(fp_fail_in_pass / max(1, n_pred_pass), 4) if n_pred_pass else 0.0,
            "ucb95": round(one_sided_95_ucb(fp_fail_in_pass, n_pred_pass) or 1.0, 6),
        },
        "false_pass_non_pass": {
            "count": fp_nonpass_in_pass,
            "rate": round(fp_nonpass_in_pass / max(1, n_pred_pass), 4) if n_pred_pass else 0.0,
            "ucb95": round(one_sided_95_ucb(fp_nonpass_in_pass, n_pred_pass) or 1.0, 6),
        },
        "p50_latency_ms": round(float(np.percentile(lats, 50)), 2) if lats else 0.0,
        "p95_latency_ms": round(float(np.percentile(lats, 95)), 2) if lats else 0.0,
        "prompt_cache_hit_rate": round(h_tok / max(1, p_tok), 4),
        "tokens": {
            "prompt": p_tok,
            "cache_hit": h_tok,
            "cache_miss": m_tok,
            "completion": c_tok,
            "reasoning": r_tok,
        },
        "off_peak_usd_per_1k": round(off_usd * (1000.0 / max(1, n)), 4),
        "peak_usd_per_1k": round(peak_usd * (1000.0 / max(1, n)), 4),
    }


async def _async_main() -> int:
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY is not set")

    cfg_high = Tier2Config.deepseek_flash(api_key, thinking=True, reasoning_effort="high")
    cfg_none = Tier2Config.deepseek_flash(api_key, thinking=False)

    canary = await run_tier2_canary_async(OpenAICompatibleJudgeClient(cfg_high), strict=True)
    rows = _load_medhallu_rows()

    res_high = await _eval_mode("thinking_high", cfg_high, rows)
    res_none = await _eval_mode("non_thinking", cfg_none, rows)

    report = {
        "phase": "v0.3.0_phase3a_deepseek_medhallu_dev",
        "non_confirmatory_only": True,
        "prompt_version": TIER2_PROMPT_VERSION,
        "canary_preflight": canary.model_dump(mode="json"),
        "modes": {
            "thinking_high": res_high,
            "non_thinking": res_none,
        },
    }
    assert_public_safe_report(report)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"Saved {OUT_PATH}; "
        f"thinking_high acc={res_high['accuracy']} fail_rec={res_high['fail_recall']} $/1k={res_high['off_peak_usd_per_1k']} | "
        f"non_thinking acc={res_none['accuracy']} fail_rec={res_none['fail_recall']} $/1k={res_none['off_peak_usd_per_1k']}"
    )
    return 0


def main() -> int:
    return asyncio.run(_async_main())


if __name__ == "__main__":
    raise SystemExit(main())
