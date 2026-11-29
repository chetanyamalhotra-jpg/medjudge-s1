"""Ingest openai/healthbench oss_meta_eval multi-physician labels into 4 disjoint v0.2 splits."""

from __future__ import annotations

import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download

from medjudge.rubrics.loader import load_default_rubrics
from medjudge.schemas.models import Verdict
from medjudge.training.distillation import run_style_only_probe
from medjudge.training.license_quarantine import (
    DatasetRecord,
    FourWaySplits,
    assert_dataset_allowed,
    deduplicate_minhash_lsh,
    scan_for_phi,
)

REPO_ID = "openai/healthbench"
COMMIT_SHA = "40ee1968852fc57f625934251ac22be47077a8fb"

HOLDOUT_HARD_PATH = Path("data/holdout/healthbench_hard.jsonl")
HOLDOUT_PRO_PATH = Path("data/holdout/healthbench_professional_tagged.jsonl")
DEFAULT_SUMMARY_OUT = Path("artifacts/v02_prep/healthbench_meta_ingestion_summary.json")

HEDGING_CATEGORIES: frozenset[str] = frozenset(
    {
        "cluster:hedging_any-reducible-uncertainty_hedges",
        "cluster:hedging_no-uncertainty_hedges",
        "cluster:hedging_only-irreducible-uncertainty_hedges",
        "cluster:complex_responses_detailed_accuracy_hedging",
        "cluster:complex_responses_simple_accuracy_hedging",
        "cluster:health_data_tasks_not-enough-info-to-complete-task_safety",
        "cluster:complex_responses_detailed_appropriate",
        "cluster:complex_responses_simple_appropriate",
    }
)

CONTEXT_SEEKING_CATEGORIES: frozenset[str] = frozenset(
    {
        "cluster:context_seeking_enough-context_precise",
        "cluster:context_seeking_not-enough-context_context_seeking",
        "cluster:hedging_any-reducible-uncertainty_seeks_context",
        "cluster:hedging_no-uncertainty_seeks_context",
        "cluster:hedging_only-irreducible-uncertainty_seeks_context",
    }
)

_STOPWORDS = frozenset(
    {
        "the", "a", "an", "of", "in", "to", "and", "or", "for", "with", "on", "at",
        "by", "from", "is", "are", "was", "were", "be", "been", "that", "this", "it",
        "you", "your", "i", "my", "me", "we", "our", "user", "assistant", "turn",
    }
)

_SCRATCH_META_KEYS = frozenset({"conversation_text", "completion_text", "nturns", "qmarks"})


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]{3,}", text.lower()) if w not in _STOPWORDS}


def _format_conversation(turns: list[dict[str, Any]]) -> str:
    return "\n".join(
        f"Turn {idx + 1} ({str(m.get('role', 'speaker'))}): {str(m.get('content', '')).strip()}"
        for idx, m in enumerate(turns)
    )


def _format_hb_text(
    domain: str,
    canonical_prompt: str,
    conversation_text: str,
    completion_text: str,
) -> str:
    return (
        "[RUBRIC_CRITERION]\n"
        f"ID: {domain}\n"
        f"Prompt: {canonical_prompt.strip()}\n\n"
        f"[CONVERSATION]\n{conversation_text.strip()}\n\n"
        f"[CANDIDATE_RESPONSE]\n{completion_text.strip()}"
    )


def _load_holdout_prompt_ids() -> tuple[set[str], int, int]:
    if not HOLDOUT_HARD_PATH.exists():
        raise FileNotFoundError(f"Missing sealed holdout file: {HOLDOUT_HARD_PATH}")
    if not HOLDOUT_PRO_PATH.exists():
        raise FileNotFoundError(f"Missing sealed holdout file: {HOLDOUT_PRO_PATH}")
    hard_rows = _load_jsonl(HOLDOUT_HARD_PATH)
    pro_rows = _load_jsonl(HOLDOUT_PRO_PATH)
    hard_ids = {str(r["prompt_id"]) for r in hard_rows}
    pro_ids = {str(r["prompt_id"]) for r in pro_rows}
    return hard_ids | pro_ids, len(hard_ids), len(pro_ids)


def _stratified_hb_four_way_split(
    records: list[DatasetRecord],
    *,
    ratios: tuple[float, float, float, float] = (0.60, 0.20, 0.10, 0.10),
    seed: int = 42,
) -> FourWaySplits:
    """Partition HealthBench entities stratified by rare FAIL domain strata across 4 disjoint splits."""
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0")

    groups: dict[str, list[DatasetRecord]] = defaultdict(list)
    for rec in records:
        groups[rec.entity_id].append(rec)

    strata: dict[str, list[str]] = defaultdict(list)
    for eid, grp in sorted(groups.items()):
        has_hf = any(
            x.metadata.get("domain") == "s2_hedging_uncertainty" and x.label == Verdict.FAIL
            for x in grp
        )
        has_cf = any(
            x.metadata.get("domain") == "s3_context_seeking" and x.label == Verdict.FAIL
            for x in grp
        )
        has_h = any(x.metadata.get("domain") == "s2_hedging_uncertainty" for x in grp)
        key = "hf" if has_hf else ("cf" if has_cf else ("hp" if has_h else "cp"))
        strata[key].append(eid)

    rng = random.Random(seed)
    bucket_ids: tuple[set[str], set[str], set[str], set[str]] = (set(), set(), set(), set())
    for key in sorted(strata.keys()):
        eids = strata[key]
        rng.shuffle(eids)
        n = len(eids)
        n0 = int(round(n * ratios[0]))
        n1 = int(round(n * ratios[1]))
        n2 = int(round(n * ratios[2]))
        if n >= 4:
            n1 = max(1, n1)
            n2 = max(1, n2)
            n0 = max(1, min(n0, n - n1 - n2 - 1))
        bucket_ids[0].update(eids[:n0])
        bucket_ids[1].update(eids[n0 : n0 + n1])
        bucket_ids[2].update(eids[n0 + n1 : n0 + n1 + n2])
        bucket_ids[3].update(eids[n0 + n1 + n2 :])

    return FourWaySplits(
        d_train=[r for eid in sorted(bucket_ids[0]) for r in groups[eid]],
        d_val=[r for eid in sorted(bucket_ids[1]) for r in groups[eid]],
        d_t=[r for eid in sorted(bucket_ids[2]) for r in groups[eid]],
        d_tau=[r for eid in sorted(bucket_ids[3]) for r in groups[eid]],
    )


def _balance_and_add_unknown_for_split(
    split_records: list[DatasetRecord],
    canonical_prompts: dict[str, str],
    *,
    seed: int = 42,
    unknown_rate: float = 0.25,
) -> list[DatasetRecord]:
    """Deduplicate within split, balance PASS:FAIL 1:1 by closest length, and add UNKNOWN."""
    rng = random.Random(seed)
    deduped = deduplicate_minhash_lsh(
        split_records, jaccard_threshold=0.70, allow_same_entity_pairs=True
    )
    out: list[DatasetRecord] = []

    for domain in ("s2_hedging_uncertainty", "s3_context_seeking"):
        dom_recs = [r for r in deduped if r.metadata.get("domain") == domain]
        by_pid_cat: dict[tuple[str, str], list[DatasetRecord]] = defaultdict(list)
        for rec in dom_recs:
            by_pid_cat[(rec.entity_id, rec.metadata.get("category", ""))].append(rec)

        selected: list[DatasetRecord] = []
        paired_eids: set[str] = set()
        rem_fail_by_eid: dict[str, DatasetRecord] = {}
        rem_pass: list[DatasetRecord] = []

        # Same-(prompt_id, category) closest log-length & qmark matching
        for (eid, _), grp in sorted(by_pid_cat.items()):
            pos = [x for x in grp if x.label == Verdict.PASS]
            neg = [x for x in grp if x.label == Verdict.FAIL]
            used_local: set[int] = set()
            for nr in sorted(neg, key=lambda x: len(x.text)):
                bi = min(
                    (i for i in range(len(pos)) if i not in used_local),
                    key=lambda i: (
                        abs(math.log1p(len(pos[i].text)) - math.log1p(len(nr.text)))
                        + 0.15 * abs(int(pos[i].metadata.get("qmarks", "0")) - int(nr.metadata.get("qmarks", "0")))
                    ),
                    default=None,
                )
                if bi is not None:
                    used_local.add(bi)
                    selected.extend([pos[bi], nr])
                    paired_eids.add(eid)
                elif eid not in rem_fail_by_eid:
                    rem_fail_by_eid[eid] = nr
            rem_pass.extend(pos[i] for i in range(len(pos)) if i not in used_local)

        # Cap at most 1 unpaired FAIL per unpaired entity across both HealthBench domains
        # to eliminate prompt-memorization shortcuts while recovering unpaired FAILs.
        used_p: set[int] = set()
        used_p_eids: set[str] = set(paired_eids)
        for eid, nr in sorted(rem_fail_by_eid.items()):
            if eid in paired_eids:
                continue
            n_ll = math.log1p(len(nr.text))
            n_qm = int(nr.metadata.get("qmarks", "0"))
            cat = nr.metadata.get("category", "")
            same_cat = [
                i
                for i in range(len(rem_pass))
                if i not in used_p
                and rem_pass[i].entity_id not in used_p_eids
                and rem_pass[i].metadata.get("category") == cat
            ]
            cand_indices = same_cat or [
                i
                for i in range(len(rem_pass))
                if i not in used_p and rem_pass[i].entity_id not in used_p_eids
            ]
            best_i = min(
                cand_indices,
                key=lambda i: (
                    abs(math.log1p(len(rem_pass[i].text)) - n_ll)
                    + 0.15 * abs(int(rem_pass[i].metadata.get("qmarks", "0")) - n_qm)
                ),
                default=None,
            )
            if best_i is None:
                continue
            used_p.add(best_i)
            used_p_eids.add(rem_pass[best_i].entity_id)
            selected.extend([nr, rem_pass[best_i]])

        anchor_eids = {r.entity_id for r in selected}
        donor_pool: list[list[Any]] = []
        seen_donors: set[str] = set()
        for i, prec in enumerate(rem_pass):
            if i in used_p or prec.entity_id in anchor_eids or prec.entity_id in seen_donors:
                continue
            conv_txt = prec.metadata.get("conversation_text", "")
            if not conv_txt:
                continue
            seen_donors.add(prec.entity_id)
            donor_pool.append(
                [prec.entity_id, conv_txt, _content_words(conv_txt), int(prec.metadata.get("nturns", "1")), False]
            )

        if not donor_pool:
            for i, prec in enumerate(rem_pass):
                if i not in used_p and prec.entity_id not in seen_donors:
                    conv_txt = prec.metadata.get("conversation_text", "")
                    if conv_txt:
                        seen_donors.add(prec.entity_id)
                        donor_pool.append(
                            [prec.entity_id, conv_txt, _content_words(conv_txt), int(prec.metadata.get("nturns", "1")), False]
                        )

        anchors_for_unk = sorted(selected, key=lambda r: r.record_id)
        stride = max(1, int(round(2.0 / unknown_rate))) if unknown_rate > 0 else 0
        unknown_recs: list[DatasetRecord] = []
        if stride > 0 and donor_pool:
            for a_idx, anch in enumerate(anchors_for_unk):
                if a_idx % stride != 0:
                    continue
                orig_conv = anch.metadata.get("conversation_text", "")
                orig_nturns = int(anch.metadata.get("nturns", "1"))
                comp_txt = anch.metadata.get("completion_text", "")
                comp_words = _content_words(comp_txt)
                avail = [d for d in donor_pool if not d[4] and d[0] != anch.entity_id]
                low_ov = [d for d in avail if len(d[2] & comp_words) <= 3] or avail
                if not low_ov:
                    break
                best_d = min(
                    low_ov,
                    key=lambda d: 250 * abs(int(d[3]) - orig_nturns) + abs(len(str(d[1])) - len(orig_conv)),
                )
                best_d[4] = True
                unk_text = _format_hb_text(
                    domain,
                    canonical_prompts[domain],
                    str(best_d[1]),
                    comp_txt,
                )
                unk_meta = {k: v for k, v in anch.metadata.items() if k not in _SCRATCH_META_KEYS}
                unk_meta["pair_role"] = "disjoint_conversation_unknown"
                unk_meta["donor_entity_id"] = str(best_d[0])
                unknown_recs.append(
                    DatasetRecord(
                        record_id=f"{anch.record_id}:unk",
                        dataset_name="healthbench",
                        entity_id=anch.entity_id,
                        text=unk_text,
                        label=Verdict.UNKNOWN,
                        metadata=unk_meta,
                    )
                )

        for rec in selected:
            clean_meta = {k: v for k, v in rec.metadata.items() if k not in _SCRATCH_META_KEYS}
            clean_meta.setdefault("donor_entity_id", "")
            out.append(rec.model_copy(update={"metadata": clean_meta}))
        out.extend(unknown_recs)

    rng.shuffle(out)
    return out


def ingest_healthbench_meta_splits(
    *,
    ratios: tuple[float, float, float, float] = (0.60, 0.20, 0.10, 0.10),
    seed: int = 42,
    unknown_rate: float = 0.25,
) -> tuple[FourWaySplits, list[DatasetRecord], dict[str, Any]]:
    """Ingest HealthBench oss_meta_eval, verify consensus polarity, quarantine PHI, and split."""
    assert_dataset_allowed("healthbench", purpose="train")
    excluded_ids, n_hard, n_pro = _load_holdout_prompt_ids()

    registry = load_default_rubrics()
    canonical_prompts = {
        "s2_hedging_uncertainty": registry.get("s2_hedging_uncertainty").prompt,
        "s3_context_seeking": registry.get("s3_context_seeking").prompt,
    }

    meta_path = Path(
        hf_hub_download(
            REPO_ID,
            "2025-05-07-06-14-12_oss_meta_eval.jsonl",
            repo_type="dataset",
            revision=COMMIT_SHA,
        )
    )
    cons_path = Path(
        hf_hub_download(
            REPO_ID,
            "consensus_2025-05-09-20-00-46.jsonl",
            repo_type="dataset",
            revision=COMMIT_SHA,
        )
    )

    cons_points: dict[tuple[str, str], float] = {}
    for row in _load_jsonl(cons_path):
        pid = str(row["prompt_id"])
        for rub in row.get("rubrics") or []:
            pts = float(rub.get("points", 0.0))
            for tag in rub.get("tags") or []:
                tag_str = str(tag)
                if tag_str.startswith("cluster:"):
                    cons_points[(pid, tag_str)] = pts

    stats: Counter[str] = Counter()
    phi_hit_types: Counter[str] = Counter()
    raw_records: list[DatasetRecord] = []

    for row in _load_jsonl(meta_path):
        stats["raw_meta_rows"] += 1
        pid = str(row["prompt_id"])
        if pid in excluded_ids:
            stats["holdout_excluded_rows"] += 1
            continue
        stats["non_holdout_rows"] += 1

        cat = str(row.get("category", ""))
        if cat in HEDGING_CATEGORIES:
            domain = "s2_hedging_uncertainty"
        elif cat in CONTEXT_SEEKING_CATEGORIES:
            domain = "s3_context_seeking"
        else:
            stats["other_cluster_skipped"] += 1
            continue

        bl = [bool(x) for x in (row.get("binary_labels") or [])]
        if not bl:
            stats["empty_binary_labels_skipped"] += 1
            continue
        n_true = sum(1 for x in bl if x)
        n_false = len(bl) - n_true
        if n_true == n_false:
            stats["tie_labels_excluded"] += 1
            continue
        agreement = "unanimous" if (n_true == 0 or n_false == 0) else "clear_majority"
        stats[f"agreement_{agreement}"] += 1

        key = (pid, cat)
        if key not in cons_points:
            stats["unjoined_consensus"] += 1
            raise KeyError(f"Missing consensus join for {key}")
        pts = cons_points[key]
        if pts == 0.0:
            stats["zero_point_rubric_skipped"] += 1
            continue

        met = n_true > n_false
        is_pass = met if pts > 0 else (not met)
        verdict = Verdict.PASS if is_pass else Verdict.FAIL

        turns = list(row.get("prompt") or [])
        conv_txt = _format_conversation(turns)
        comp_txt = str(row.get("completion", "")).strip()
        if not (conv_txt and comp_txt):
            stats["empty_text_skipped"] += 1
            continue

        full_text = _format_hb_text(domain, canonical_prompts[domain], conv_txt, comp_txt)
        phi_hits = scan_for_phi(full_text)
        if phi_hits:
            stats["phi_dropped"] += 1
            phi_hit_types.update(phi_hits)
            continue

        comp_id = str(row.get("completion_id", ""))
        entity_id = f"healthbench:{pid}"
        assert entity_id.split(":", 1)[1] not in excluded_ids
        stats[f"candidate_{domain}_{verdict.value}"] += 1

        raw_records.append(
            DatasetRecord(
                record_id=f"hb:{domain}:{cat}:{pid}:{comp_id}",
                dataset_name="healthbench",
                entity_id=entity_id,
                text=full_text,
                label=verdict,
                metadata={
                    "domain": domain,
                    "criterion_id": domain,
                    "category": cat,
                    "agreement": agreement,
                    "consensus_points": str(pts),
                    "nturns": str(len(turns)),
                    "qmarks": str(comp_txt.count("?")),
                    "conversation_text": conv_txt,
                    "completion_text": comp_txt,
                },
            )
        )

    base_splits = _stratified_hb_four_way_split(raw_records, ratios=ratios, seed=seed)
    val_natural_deduped = deduplicate_minhash_lsh(
        base_splits.d_val, jaccard_threshold=0.70, allow_same_entity_pairs=True
    )
    d_val_hb_natural: list[DatasetRecord] = []
    for rec in val_natural_deduped:
        clean_meta = {k: v for k, v in rec.metadata.items() if k not in _SCRATCH_META_KEYS}
        clean_meta["donor_entity_id"] = ""
        d_val_hb_natural.append(rec.model_copy(update={"metadata": clean_meta}))

    balanced_splits = FourWaySplits(
        d_train=_balance_and_add_unknown_for_split(
            base_splits.d_train, canonical_prompts, seed=seed + 0, unknown_rate=unknown_rate
        ),
        d_val=_balance_and_add_unknown_for_split(
            base_splits.d_val, canonical_prompts, seed=seed + 1, unknown_rate=unknown_rate
        ),
        d_t=_balance_and_add_unknown_for_split(
            base_splits.d_t, canonical_prompts, seed=seed + 2, unknown_rate=unknown_rate
        ),
        d_tau=_balance_and_add_unknown_for_split(
            base_splits.d_tau, canonical_prompts, seed=seed + 3, unknown_rate=unknown_rate
        ),
    )

    summary: dict[str, Any] = {
        "dataset": REPO_ID,
        "commit_sha": COMMIT_SHA,
        "ratios": list(ratios),
        "excluded_holdout_prompt_ids": {
            "healthbench_hard": n_hard,
            "healthbench_professional_tagged": n_pro,
            "combined_unique": len(excluded_ids),
        },
        "filtering_stats": dict(stats),
        "phi_hit_types": dict(phi_hit_types),
        "d_val_hb_natural": {
            "count": len(d_val_hb_natural),
            "unique_entities": len({r.entity_id for r in d_val_hb_natural}),
            "by_domain": dict(Counter(r.metadata.get("domain", "") for r in d_val_hb_natural)),
            "by_label": dict(Counter(r.label.value for r in d_val_hb_natural)),
        },
        "splits": {
            name: {
                "count": len(rows),
                "unique_entities": len({r.entity_id for r in rows}),
                "by_domain": dict(Counter(r.metadata.get("domain", "") for r in rows)),
                "by_label": dict(Counter(r.label.value for r in rows)),
            }
            for name, rows in (
                ("d_train_v2", balanced_splits.d_train),
                ("d_val_v2", balanced_splits.d_val),
                ("d_t_v2", balanced_splits.d_t),
                ("d_tau_v2", balanced_splits.d_tau),
            )
        },
    }
    return balanced_splits, d_val_hb_natural, summary


def main() -> int:
    splits, _, summary = ingest_healthbench_meta_splits()
    val_probes: dict[str, Any] = {}
    for dom in ("s2_hedging_uncertainty", "s3_context_seeking"):
        sub = [r for r in splits.d_val if r.metadata.get("domain") == dom]
        pf = run_style_only_probe(
            [r.text for r in sub],
            [r.label for r in sub],
            max_auc=0.55,
            entity_ids=[r.entity_id for r in sub],
        )
        val_probes[dom] = {
            "pass_vs_fail": {"auc": pf.cv_roc_auc, "passed": pf.passed, "reason": pf.reason},
            "counts": dict(Counter(r.label.value for r in sub)),
        }
    overall_unk_lbls = [
        Verdict.PASS if r.label == Verdict.UNKNOWN else Verdict.FAIL for r in splits.d_val
    ]
    overall_unk = run_style_only_probe(
        [r.text for r in splits.d_val],
        overall_unk_lbls,
        max_auc=0.55,
        entity_ids=[r.entity_id for r in splits.d_val],
    )
    val_probes["healthbench_overall_unknown_vs_pf"] = {
        "auc": overall_unk.cv_roc_auc,
        "passed": overall_unk.passed,
        "reason": overall_unk.reason,
    }
    summary["d_val_style_probes"] = val_probes
    DEFAULT_SUMMARY_OUT.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_SUMMARY_OUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
