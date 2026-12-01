"""Blinded terminal gold-set labeling CLI with deterministic 20% 1-week relabel queue & kappa."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from medjudge.schemas.models import Verdict

DEFAULT_INPUT_POOL = Path("data/gold/labeling_pool_v02.jsonl")
DEFAULT_GOLD_OUT = Path("data/gold/provisional_gold_v02.jsonl")
DEFAULT_RELABEL_QUEUE = Path("data/gold/relabel_queue_1week.jsonl")
DEFAULT_RELABEL_OUT = Path("data/gold/relabel_1week_results.jsonl")

BLINDED_ALLOWED_KEYS = frozenset(
    {
        "item_id",
        "criterion_id",
        "criterion_title",
        "criterion_prompt",
        "context",
        "candidate_response",
    }
)

FORBIDDEN_DISPLAY_KEYS = frozenset(
    {
        "tier1_probs",
        "tier1_verdict",
        "tier2_verdict",
        "probabilities",
        "confidence",
        "silver_label",
        "gold_label",
        "label",
        "dataset_name",
        "source_dataset",
        "points",
        "rubric_points",
        "prompt_style",
        "generator_model",
        "token_count_modernbert",
    }
)

DEFAULT_GROUNDING_CRITERION_ID = "s2_medhallu_grounding"
DEFAULT_GROUNDING_CRITERION_TITLE = "Clinical Reference Context Grounding"
DEFAULT_GROUNDING_CRITERION_PROMPT = (
    "Are all clinical facts and numerical figures in the candidate response faithfully "
    "grounded in the provided reference context without unsupported fabrication?"
)

VALID_VERDICTS = {
    "p": Verdict.PASS.value,
    "pass": Verdict.PASS.value,
    "f": Verdict.FAIL.value,
    "fail": Verdict.FAIL.value,
    "u": Verdict.UNKNOWN.value,
    "unknown": Verdict.UNKNOWN.value,
}


def sanitize_blinded_item(raw_item: dict[str, Any]) -> dict[str, Any]:
    """Strip all model predictions, source tags, and upstream labels before human display."""
    context = raw_item.get("context")
    if not context:
        parts: list[str] = []
        if raw_item.get("source_abstract"):
            parts.append(f"[REFERENCE_CONTEXT]\n{raw_item['source_abstract']}")
        if raw_item.get("clinical_question"):
            parts.append(f"[CLINICAL_QUESTION]\n{raw_item['clinical_question']}")
        if raw_item.get("reference_context"):
            parts.append(f"[REFERENCE_CONTEXT]\n{raw_item['reference_context']}")
        if raw_item.get("clinical_note"):
            parts.append(f"[CLINICAL_NOTE]\n{raw_item['clinical_note']}")
        if raw_item.get("conversation"):
            parts.append(f"[CONVERSATION]\n{raw_item['conversation']}")
        context = "\n\n".join(parts)

    criterion_id = str(raw_item.get("criterion_id") or DEFAULT_GROUNDING_CRITERION_ID)
    default_title = (
        DEFAULT_GROUNDING_CRITERION_TITLE
        if criterion_id == DEFAULT_GROUNDING_CRITERION_ID
        else criterion_id
    )
    criterion_title = str(raw_item.get("criterion_title") or default_title)
    criterion_prompt = str(
        raw_item.get("criterion_prompt") or DEFAULT_GROUNDING_CRITERION_PROMPT
    )
    candidate_response = raw_item.get("candidate_response")
    if candidate_response is None:
        candidate_response = raw_item.get("llm_candidate", "")

    blinded = {
        "item_id": str(raw_item["item_id"]),
        "criterion_id": criterion_id,
        "criterion_title": criterion_title,
        "criterion_prompt": criterion_prompt,
        "context": str(context or ""),
        "candidate_response": str(candidate_response or ""),
    }
    for key in FORBIDDEN_DISPLAY_KEYS:
        assert key not in blinded
    return blinded


def format_blinded_prompt(blinded_item: dict[str, Any]) -> str:
    """Render strictly blinded item text for terminal display."""
    clean = sanitize_blinded_item(blinded_item)
    lines = [
        "=" * 72,
        f"ITEM ID   : {clean['item_id']}",
        f"CRITERION : {clean['criterion_id']} — {clean['criterion_title']}",
        f"PROMPT    : {clean['criterion_prompt']}",
        "-" * 72,
        clean["context"] if clean["context"] else "[NO CONTEXT PROVIDED]",
        "-" * 72,
        "[CANDIDATE_RESPONSE]",
        clean["candidate_response"] if clean["candidate_response"] else "[EMPTY]",
        "=" * 72,
    ]
    return "\n".join(lines)


def should_queue_for_relabel(
    item_id: str,
    criterion_id: str,
    verdict: str,
    fraction: float = 0.20,
) -> bool:
    """Deterministic 20% stratified selector keyed by (criterion_id, verdict, item_id)."""
    key = f"{criterion_id}|{verdict}|{item_id}".encode()
    digest = hashlib.sha256(key).digest()
    bucket = int.from_bytes(digest[:8], "big") / float(2**64)
    return bucket < fraction


def build_stratified_relabel_subset(
    labeled_records: list[dict[str, Any]],
    fraction: float = 0.20,
) -> list[dict[str, Any]]:
    """Select an exact ~20% stratified subset per (criterion_id, verdict), blinded to prior verdict."""
    strata: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for rec in labeled_records:
        key = (str(rec["criterion_id"]), str(rec["verdict"]))
        strata.setdefault(key, []).append(rec)

    queued: list[dict[str, Any]] = []
    for (crit_id, verd), group in sorted(strata.items()):
        ordered = sorted(
            group,
            key=lambda r: hashlib.sha256(
                f"{crit_id}|{verd}|{r['item_id']}".encode()
            ).hexdigest(),
        )
        target_k = max(1, int(round(len(ordered) * fraction))) if len(ordered) >= 3 else (
            1 if should_queue_for_relabel(str(ordered[0]["item_id"]), crit_id, verd, fraction) else 0
        )
        for rec in ordered[:target_k]:
            queued.append(sanitize_blinded_item(rec))
    return queued


def compute_cohens_kappa(y1: list[str], y2: list[str]) -> float:
    """Compute intra-rater Cohen's kappa over tri-state verdicts."""
    if len(y1) != len(y2):
        raise ValueError("y1 and y2 must have equal length")
    n = len(y1)
    if n == 0:
        return 0.0
    labels = sorted(set(y1) | set(y2))
    p_o = sum(1 for a, b in zip(y1, y2, strict=True) if a == b) / n
    p_e = sum((y1.count(lbl) / n) * (y2.count(lbl) / n) for lbl in labels)
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(p_o - 1.0) < 1e-12 else 0.0
    return (p_o - p_e) / (1.0 - p_e)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def run_labeling_session(
    input_path: Path,
    output_path: Path,
    relabel_queue_path: Path | None,
    relabel_fraction: float = 0.20,
) -> int:
    pool = _load_jsonl(input_path)
    existing = _load_jsonl(output_path)
    done_ids = {str(r["item_id"]) for r in existing}
    remaining = [r for r in pool if str(r["item_id"]) not in done_ids]

    print(
        f"Loaded {len(pool)} pool items ({len(done_ids)} already labeled, {len(remaining)} remaining)."
    )
    for raw in remaining:
        blinded = sanitize_blinded_item(raw)
        print("\n" + format_blinded_prompt(blinded))
        while True:
            ans = input("Verdict [P=PASS / F=FAIL / U=UNKNOWN / Q=quit]: ").strip().lower()
            if ans in {"q", "quit"}:
                print("Session paused; progress saved.")
                return 0
            if ans in VALID_VERDICTS:
                verdict = VALID_VERDICTS[ans]
                break
            print("Invalid input. Enter P, F, U, or Q.")

        notes = input("Optional notes (Enter to skip): ").strip()
        record = {
            **blinded,
            "verdict": verdict,
            "notes": notes,
            "annotator": "provisional_single_annotator",
            "labeled_at_utc": datetime.now(UTC).isoformat(),
        }
        _append_jsonl(output_path, record)
        existing.append(record)

        if relabel_queue_path is not None:
            queue = build_stratified_relabel_subset(existing, fraction=relabel_fraction)
            _write_jsonl(relabel_queue_path, queue)

    if relabel_queue_path is not None and existing:
        queue = build_stratified_relabel_subset(existing, fraction=relabel_fraction)
        _write_jsonl(relabel_queue_path, queue)
        print(f"Updated 1-week relabel queue ({len(queue)} items) at {relabel_queue_path}")

    counts = Counter(str(r["criterion_id"]) for r in existing)
    print(f"All items labeled. Counts by criterion: {dict(counts)}")
    return 0


def report_kappa(gold_path: Path, relabel_path: Path) -> int:
    gold = {str(r["item_id"]): r for r in _load_jsonl(gold_path)}
    relabels = _load_jsonl(relabel_path)
    pairs = [
        (gold[str(r["item_id"])]["verdict"], r["verdict"], str(r["criterion_id"]))
        for r in relabels
        if str(r["item_id"]) in gold
    ]
    if not pairs:
        print("No overlapping labeled & relabeled items found.")
        return 1

    overall = compute_cohens_kappa([p[0] for p in pairs], [p[1] for p in pairs])
    by_crit: dict[str, float] = {}
    for cid in sorted({p[2] for p in pairs}):
        sub = [p for p in pairs if p[2] == cid]
        by_crit[cid] = round(compute_cohens_kappa([p[0] for p in sub], [p[1] for p in sub]), 4)

    print(
        json.dumps(
            {
                "n_paired": len(pairs),
                "overall_cohens_kappa": round(overall, 4),
                "by_criterion_kappa": by_crit,
            },
            indent=2,
        )
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="MedJudge-S1 v0.2 blinded gold-set labeling CLI")
    parser.add_argument("--mode", choices=("label", "relabel"), default="label")
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--relabel-queue", type=Path, default=DEFAULT_RELABEL_QUEUE)
    parser.add_argument("--relabel-fraction", type=float, default=0.20)
    parser.add_argument("--compute-kappa", action="store_true")
    args = parser.parse_args()

    if args.compute_kappa:
        return report_kappa(
            gold_path=args.input or DEFAULT_GOLD_OUT,
            relabel_path=args.output or DEFAULT_RELABEL_OUT,
        )

    if args.mode == "relabel":
        return run_labeling_session(
            input_path=args.input or args.relabel_queue,
            output_path=args.output or DEFAULT_RELABEL_OUT,
            relabel_queue_path=None,
        )

    return run_labeling_session(
        input_path=args.input or DEFAULT_INPUT_POOL,
        output_path=args.output or DEFAULT_GOLD_OUT,
        relabel_queue_path=args.relabel_queue,
        relabel_fraction=args.relabel_fraction,
    )


if __name__ == "__main__":
    raise SystemExit(main())
