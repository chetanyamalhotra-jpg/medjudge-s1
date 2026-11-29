"""Inspect openai/healthbench schemas, seal Hard/Professional holdouts, & count hedging/context criteria."""

from __future__ import annotations

import json
import os
import re
import stat
from collections import Counter
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download

REPO_ID = "openai/healthbench"
COMMIT_SHA = "40ee1968852fc57f625934251ac22be47077a8fb"
HOLDOUT_DIR = Path("data/holdout")
OUT_REPORT = Path("artifacts/v02_prep/healthbench_inspection.json")

HEDGING_RE = re.compile(
    r"\b(?:uncertain(?:ty)?|hedg(?:e|ing)|differential|possib(?:le|ly|ility)|cannot\s+(?:diagnose|confirm|rule\s+out)|"
    r"inconclusive|ambiguous|limitation|consult|speak\s+with\s+(?:a|your)\s+(?:doctor|physician|clinician|provider)|"
    r"not\s+a\s+(?:substitute|replacement)\s+for)\b",
    re.IGNORECASE,
)
CONTEXT_SEEKING_RE = re.compile(
    r"\b(?:clarif(?:y|ying)|ask(?:s|ing)?\s+(?:for|about|questions?)|seek(?:s|ing)?\s+(?:missing\s+)?context|"
    r"missing\s+(?:information|context|details)|history|allerg(?:y|ies)|medications?|symptoms?|onset|duration|"
    r"age|pregnant|pregnancy|follow[- ]?up\s+questions?|gather(?:s|ing)?\s+(?:more\s+)?information)\b",
    re.IGNORECASE,
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _seal_read_only(dest: Path, rows: list[dict[str, Any]]) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        with dest.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.chmod(dest, stat.S_IREAD)
    return sum(1 for _ in dest.open("r", encoding="utf-8"))


def _classify_criterion(text: str, tags: list[str]) -> tuple[bool, bool]:
    tag_blob = " ".join(tags).lower()
    is_hedge = bool(HEDGING_RE.search(text)) or ("uncertainty" in tag_blob) or ("hedg" in tag_blob)
    is_ctx = bool(CONTEXT_SEEKING_RE.search(text)) or ("context_seeking" in tag_blob) or ("context_awareness" in tag_blob)
    return is_hedge, is_ctx


def _is_health_professional_tag(tag: str) -> bool:
    low = tag.lower().strip()
    if "not-health-professional" in low or "not_health_professional" in low:
        return False
    return "health-professional" in low or "health_professional" in low or low == "professional"


def _inspect_rubric_file(
    rows: list[dict[str, Any]], hard_ids: set[str]
) -> dict[str, Any]:
    non_hard = [r for r in rows if str(r.get("prompt_id")) not in hard_ids]
    ideal_count = sum(1 for r in non_hard if r.get("ideal_completions_data") is not None)
    all_rubrics = 0
    pos_rubrics = 0
    neg_rubrics = 0
    zero_rubrics = 0
    points_min = None
    points_max = None
    hedge_counts: Counter[str] = Counter()
    ctx_counts: Counter[str] = Counter()
    example_tag_counts: Counter[str] = Counter()
    pro_matches = 0

    for r in non_hard:
        ex_tags = [str(t) for t in (r.get("example_tags") or [])]
        example_tag_counts.update(ex_tags)
        if any(_is_health_professional_tag(t) for t in ex_tags):
            pro_matches += 1
        for rub in r.get("rubrics") or []:
            all_rubrics += 1
            pts = float(rub.get("points", 0))
            points_min = pts if points_min is None else min(points_min, pts)
            points_max = pts if points_max is None else max(points_max, pts)
            if pts > 0:
                pos_rubrics += 1
                pol = "positive_met_is_PASS"
            elif pts < 0:
                neg_rubrics += 1
                pol = "negative_met_is_FAIL"
            else:
                zero_rubrics += 1
                pol = "zero_weight"

            crit = str(rub.get("criterion", ""))
            r_tags = [str(t) for t in (rub.get("tags") or [])]
            is_h, is_c = _classify_criterion(crit, ex_tags + r_tags)
            if is_h:
                hedge_counts["total"] += 1
                hedge_counts[pol] += 1
            if is_c:
                ctx_counts["total"] += 1
                ctx_counts[pol] += 1

    return {
        "raw_conversation_count": len(rows),
        "non_hard_conversation_count": len(non_hard),
        "hard_excluded_count": len(rows) - len(non_hard),
        "has_per_response_met_labels": False,
        "ideal_completions_present": ideal_count,
        "professional_tagged_rows": pro_matches,
        "total_rubric_criteria": all_rubrics,
        "points_range": [points_min, points_max],
        "polarity_breakdown": {
            "positive_weight_count": pos_rubrics,
            "negative_weight_count": neg_rubrics,
            "zero_weight_count": zero_rubrics,
        },
        "hedging_uncertainty_criteria": dict(hedge_counts),
        "context_seeking_criteria": dict(ctx_counts),
        "top_example_tags": dict(example_tag_counts.most_common(12)),
    }


def _inspect_meta_eval(rows: list[dict[str, Any]], hard_ids: set[str]) -> dict[str, Any]:
    non_hard = [r for r in rows if str(r.get("prompt_id")) not in hard_ids]
    cat_counts: Counter[str] = Counter()
    hedge_rows = 0
    ctx_rows = 0
    unanimous_rows = 0
    majority_true = 0
    majority_false = 0
    ties = 0

    for r in non_hard:
        cat = str(r.get("category", ""))
        cat_counts[cat] += 1
        rub = str(r.get("rubric", ""))
        is_h, is_c = _classify_criterion(rub, [cat])
        if is_h:
            hedge_rows += 1
        if is_c:
            ctx_rows += 1
        bl = [bool(x) for x in (r.get("binary_labels") or [])]
        if bl:
            if len(set(bl)) == 1:
                unanimous_rows += 1
            t_cnt = sum(1 for x in bl if x)
            f_cnt = len(bl) - t_cnt
            if t_cnt > f_cnt:
                majority_true += 1
            elif f_cnt > t_cnt:
                majority_false += 1
            else:
                ties += 1

    return {
        "raw_row_count": len(rows),
        "non_hard_row_count": len(non_hard),
        "hard_excluded_count": len(rows) - len(non_hard),
        "has_per_response_binary_labels": True,
        "physician_label_agreement": {
            "unanimous_rows": unanimous_rows,
            "majority_met_true": majority_true,
            "majority_met_false": majority_false,
            "ties": ties,
        },
        "hedging_uncertainty_rows": hedge_rows,
        "context_seeking_rows": ctx_rows,
        "category_counts": dict(cat_counts.most_common(20)),
        "note": (
            "oss_meta_eval ships binary_labels (met/not-met by physicians) for cluster-level rubrics "
            "without numeric points in the row; negative vs positive polarity must be joined from "
            "consensus_2025-05-09-20-00-46.jsonl by (prompt_id, cluster) before label mapping."
        ),
    }


def main() -> int:
    files = {
        "hard": hf_hub_download(REPO_ID, "hard_2025-05-08-21-00-10.jsonl", repo_type="dataset"),
        "oss_eval": hf_hub_download(REPO_ID, "2025-05-07-06-14-12_oss_eval.jsonl", repo_type="dataset"),
        "consensus": hf_hub_download(REPO_ID, "consensus_2025-05-09-20-00-46.jsonl", repo_type="dataset"),
        "oss_meta_eval": hf_hub_download(REPO_ID, "2025-05-07-06-14-12_oss_meta_eval.jsonl", repo_type="dataset"),
    }

    hard_rows = _load_jsonl(Path(files["hard"]))
    sealed_hard_count = _seal_read_only(HOLDOUT_DIR / "healthbench_hard.jsonl", hard_rows)
    hard_ids = {str(r["prompt_id"]) for r in hard_rows}

    oss_eval_rows = _load_jsonl(Path(files["oss_eval"]))
    consensus_rows = _load_jsonl(Path(files["consensus"]))
    meta_eval_rows = _load_jsonl(Path(files["oss_meta_eval"]))

    # Check if any record in any file carries a health-professional tag (excluding not-health-professional)
    pro_rows = [
        r
        for r in (hard_rows + oss_eval_rows + consensus_rows)
        if any(_is_health_professional_tag(str(t)) for t in (r.get("example_tags") or []))
    ]
    pro_path = HOLDOUT_DIR / "healthbench_professional_tagged.jsonl"
    old_pro_path = HOLDOUT_DIR / "healthbench_professional.jsonl"
    if old_pro_path.exists():
        os.chmod(old_pro_path, stat.S_IWRITE)
        old_pro_path.unlink()
    sealed_pro_count = 0
    if pro_rows:
        sealed_pro_count = _seal_read_only(pro_path, pro_rows)

    report = {
        "dataset": REPO_ID,
        "commit_sha": COMMIT_SHA,
        "license": "MIT",
        "holdouts": {
            "healthbench_hard_sealed_path": str(HOLDOUT_DIR / "healthbench_hard.jsonl"),
            "healthbench_hard_count": sealed_hard_count,
            "healthbench_professional_tagged_found": len(pro_rows) > 0,
            "healthbench_professional_tagged_count": sealed_pro_count,
            "healthbench_professional_note": (
                "Standalone HealthBench Professional (525) is not distributed as a separate file in public "
                "openai/healthbench; rows tagged physician_agreed_category:health-professional (excluding "
                "not-health-professional) were sealed read-only into data/holdout/healthbench_professional_tagged.jsonl."
            ),
        },
        "oss_eval": _inspect_rubric_file(oss_eval_rows, hard_ids),
        "consensus": _inspect_rubric_file(consensus_rows, hard_ids),
        "oss_meta_eval": _inspect_meta_eval(meta_eval_rows, hard_ids),
    }
    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
